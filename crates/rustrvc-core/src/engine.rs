//! The conversion engine: ONNX Runtime sessions (through yojin) for HuBERT, RMVPE and
//! one voice, and `Pipeline.pipeline` (`infer/vc/pipeline.py`) on top of them. The CLI
//! and the app drive the same [`Engine`].

use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use ort::value::TensorRef;
use serde::{Deserialize, Serialize};
use yojin::{
    guard::MemoryGuard,
    runtime::{Backend, Model, Runtime, SessionConfig},
    safety::{Ledger, Policy, Safety},
};

use crate::{
    audio::FEATURE_RATE,
    catalog::{self, BaseManifest, Version, VoiceManifest},
    dsp,
    f0::{self, Pitch},
    index::IvfFlat,
    mel::{MelConfig, MelSpectrogram},
    noise::{self, Stream},
    resample,
    segment::{self, Segmenting, WINDOW},
};

/// Pitch extractors. RMVPE is the WebUI's default; PM and FCPE come later (PLAN.md).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum F0Method {
    #[default]
    Rmvpe,
}

impl std::str::FromStr for F0Method {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "rmvpe" => Ok(F0Method::Rmvpe),
            "pm" | "fcpe" | "harvest" | "crepe" => bail!("pitch method {s:?} is not in RustRVC yet; use rmvpe"),
            _ => bail!("unknown pitch method {s:?}; use rmvpe"),
        }
    }
}

/// One conversion's settings, as `infer/cli.py` and the WebUI name them.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Options {
    /// Pitch shift in semitones (`f0_up_key`).
    pub pitch: f64,
    pub f0_method: F0Method,
    /// Share of retrieved features (0 = index off).
    pub index_rate: f32,
    /// How much of the unretrieved features unvoiced frames keep (0.5 = off).
    pub protect: f32,
    /// 1 = the output keeps its own loudness envelope; 0 = it takes the input's.
    pub rms_mix_rate: f32,
    /// Output rate; 0 (or below 16 kHz) keeps the voice's rate.
    pub resample_rate: u32,
    /// `None`: the voice's default speaker.
    pub speaker: Option<i64>,
    pub segmenting: Segmenting,
    /// Seed of the synthesiser's noise; the same seed gives the same output.
    pub seed: u64,
}

impl Default for Options {
    /// `infer/cli.py`'s defaults.
    fn default() -> Self {
        Self {
            pitch: 0.0,
            f0_method: F0Method::Rmvpe,
            index_rate: 0.75,
            protect: 0.33,
            rms_mix_rate: 1.0,
            resample_rate: 0,
            speaker: None,
            segmenting: Segmenting::default(),
            seed: 0,
        }
    }
}

impl Options {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.pitch.is_finite() && self.pitch.abs() <= 48.0, "pitch shift {} is out of range (±48 semitones)", self.pitch);
        ensure!((0.0..=1.0).contains(&self.index_rate), "index rate {} is out of range (0 to 1)", self.index_rate);
        ensure!((0.0..=0.5).contains(&self.protect), "protect {} is out of range (0 to 0.5)", self.protect);
        ensure!((0.0..=1.0).contains(&self.rms_mix_rate), "RMS mix rate {} is out of range (0 to 1)", self.rms_mix_rate);
        let s = &self.segmenting;
        ensure!(s.center > s.query && s.max >= s.center && s.pad > 0, "inconsistent segmenting {s:?}");
        Ok(())
    }
}

/// Where the sessions run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct EngineConfig {
    pub backend: Backend,
    pub adapter: u32,
    /// 0 = every logical core.
    pub cpu_threads: usize,
    /// GPU backends: a VRAM limit in bytes below the OS budget (Windows); `None` = the default headroom.
    pub vram_cap: Option<u64>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self { backend: Backend::Cpu, adapter: 0, cpu_threads: 0, vram_cap: None }
    }
}

/// Progress of one conversion.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "stage", rename_all = "camelCase")]
pub enum Progress {
    Pitch,
    /// `done` of `total` pieces converted.
    Piece {
        done: usize,
        total: usize,
    },
}

/// Seconds spent per stage (`times` in `vc_single`).
#[derive(Debug, Clone, Copy, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Timings {
    pub features: f64,
    pub pitch: f64,
    pub synthesis: f64,
}

/// A conversion's result: mono at `sample_rate`.
#[derive(Debug, Clone)]
pub struct Output {
    pub audio: Vec<f32>,
    pub sample_rate: u32,
    pub index_used: Option<PathBuf>,
    pub timings: Timings,
}

struct Loaded {
    voice: VoiceManifest,
    hubert: Model,
    rmvpe: Option<Model>,
    synth: Model,
    index: Option<(PathBuf, IvfFlat)>,
}

/// Sessions for one voice at a time, reused across conversions.
pub struct Engine {
    runtime: Arc<Runtime>,
    models: PathBuf,
    base: BaseManifest,
    cfg: EngineConfig,
    session: SessionConfig,
    loaded: Option<Loaded>,
    mel: MelSpectrogram,
}

impl Engine {
    /// `runtime`: the process's ONNX Runtime (one per process; [`open_runtime`]).
    pub fn new(runtime: Arc<Runtime>, models: &Path, cfg: EngineConfig) -> Result<Self> {
        let base = BaseManifest::read(&models.join("base"))?;
        let mut session = SessionConfig::new(cfg.backend);
        session.adapter = cfg.adapter;
        if cfg.cpu_threads > 0 {
            session.cpu_threads = cfg.cpu_threads;
        }
        if cfg.backend != Backend::Cpu {
            session.optimized_cache = Some(catalog::ort_cache_dir(models));
            // Voices are the user's own exports, never proven elsewhere: a graph's first GPU
            // run records its proof; a lost device still locks GPU work until cleared.
            session.safety = Some(Safety { policy: Policy::Prove, ..Safety::new(Ledger::new(catalog::ledger_path(models))) });
        }
        Ok(Self { runtime, models: models.to_path_buf(), base, cfg, session, loaded: None, mel: MelSpectrogram::new(MelConfig::RMVPE) })
    }

    pub fn models_dir(&self) -> &Path {
        &self.models
    }

    pub fn config(&self) -> &EngineConfig {
        &self.cfg
    }

    pub fn voice(&self) -> Option<&VoiceManifest> {
        self.loaded.as_ref().map(|l| &l.voice)
    }

    /// A memory guard for one job on this engine's backend.
    pub fn guard(&self) -> Result<MemoryGuard> {
        if self.cfg.backend == Backend::Cpu {
            ensure!(self.cfg.vram_cap.is_none(), "a VRAM limit applies to GPU backends only");
            return MemoryGuard::start(None);
        }
        #[cfg(windows)]
        {
            let gpu = yojin::gpu::Gpu::open(self.cfg.adapter)?;
            let limit = gpu.limit(self.cfg.vram_cap)?;
            MemoryGuard::start(Some((self.cfg.adapter, limit)))
        }
        #[cfg(not(windows))]
        {
            ensure!(self.cfg.vram_cap.is_none(), "VRAM limits need DXGI and are Windows-only for now");
            MemoryGuard::start(None)
        }
    }

    /// Loads `voice` (and the base networks it needs); a no-op when it is loaded.
    /// `index`: an index file to use instead of the voice's own.
    pub fn load(&mut self, voice: &VoiceManifest, index: Option<&Path>, guard: &MemoryGuard) -> Result<()> {
        let index = index.map(Path::to_path_buf).or_else(|| voice.index_path());
        if let Some(l) = &mut self.loaded
            && l.voice.dir == voice.dir
            && l.voice.onnx == voice.onnx
        {
            if l.index.as_ref().map(|(p, _)| p) != index.as_ref() {
                l.index = load_index(index.as_deref(), voice)?;
            }
            return Ok(());
        }
        self.loaded = None;
        let mut graphs = vec![(self.base.hubert(voice.version), self.session.clone()), (voice.onnx_path(), self.session.clone())];
        if voice.f0 {
            graphs.push((self.base.rmvpe(), self.session.clone()));
        }
        for (path, _) in &graphs {
            ensure!(path.is_file(), "{} is missing; re-run the converter", path.display());
        }
        let threads = (yojin::runtime::default_cpu_threads() / 2).max(1);
        let mut sessions = self.runtime.sessions(&graphs, threads, &|| guard.check())?.into_iter();
        let hubert = sessions.next().expect("hubert");
        let synth = sessions.next().expect("voice");
        let rmvpe = sessions.next();
        let index = load_index(index.as_deref(), voice)?;
        self.loaded = Some(Loaded { voice: voice.clone(), hubert, rmvpe, synth, index });
        Ok(())
    }

    /// Unloads the voice's sessions (frees their memory).
    pub fn unload(&mut self) {
        self.loaded = None;
    }

    /// `Pipeline.pipeline` on `audio` (16 kHz mono, as [`crate::audio::load_input`] gives).
    pub fn convert(&mut self, audio: &[f32], opts: &Options, guard: &MemoryGuard, progress: &mut dyn FnMut(Progress)) -> Result<Output> {
        opts.validate()?;
        let Self { loaded, mel, .. } = self;
        let l = loaded.as_mut().context("no voice is loaded")?;
        let voice = &l.voice;
        let speaker = opts.speaker.unwrap_or_else(|| voice.default_speaker());
        voice.check_speaker(speaker)?;
        let seg = opts.segmenting;
        let sr = FEATURE_RATE as usize;
        let (t_pad, t_pad_tgt) = (sr * seg.pad as usize, voice.sample_rate as usize * seg.pad as usize);
        let mut timings = Timings::default();

        let filtered = dsp::highpass_filtfilt(audio)?;
        let cuts = segment::cut_points(&filtered, &seg);
        let padded = dsp::pad_reflect(&filtered, t_pad, t_pad);
        let padded32: Vec<f32> = padded.iter().map(|&v| v as f32).collect();
        let p_len = padded.len() / WINDOW;

        let pitch = if voice.f0 {
            progress(Progress::Pitch);
            let t = Instant::now();
            let rmvpe = l.rmvpe.as_mut().context("RMVPE is not loaded")?;
            let mut p = rmvpe_pitch(rmvpe, mel, &padded32, opts.pitch, guard)?;
            p.coarse.truncate(p_len);
            p.hz.truncate(p_len);
            timings.pitch += t.elapsed().as_secs_f64();
            Some(p)
        } else {
            None
        };

        let index = if opts.index_rate != 0.0 { l.index.as_ref() } else { None };
        let pieces = segment::pieces(&cuts, padded.len(), t_pad);
        let mut out = Vec::with_capacity(audio.len() * voice.sample_rate as usize / sr + voice.hop);
        for (k, piece) in pieces.iter().enumerate() {
            guard.check()?;
            progress(Progress::Piece { done: k, total: pieces.len() });
            let piece_pitch = pitch.as_ref().map(|p| {
                let end = piece.frame_end.unwrap_or(p.coarse.len()).min(p.coarse.len());
                let start = piece.frame_start.min(end);
                Pitch { coarse: p.coarse[start..end].to_vec(), hz: p.hz[start..end].to_vec() }
            });
            let ctx = PieceContext { voice, speaker, index, opts, piece: k as u64, guard };
            let (audio_out, t_feat, t_syn) = vc_piece(&mut l.hubert, &mut l.synth, &ctx, &padded32[piece.start..piece.end], piece_pitch)?;
            timings.features += t_feat.as_secs_f64();
            timings.synthesis += t_syn.as_secs_f64();
            out.extend_from_slice(segment::trim_output(&audio_out, t_pad_tgt));
        }
        progress(Progress::Piece { done: pieces.len(), total: pieces.len() });

        if opts.rms_mix_rate != 1.0 {
            let input: Vec<f32> = filtered.iter().map(|&v| v as f32).collect();
            dsp::change_rms(&input, FEATURE_RATE, &mut out, voice.sample_rate, opts.rms_mix_rate);
        }
        let mut rate = voice.sample_rate;
        if opts.resample_rate >= 16_000 && opts.resample_rate != voice.sample_rate {
            out = resample::resampy(&out, voice.sample_rate, opts.resample_rate, resample::Kaiser::Best);
            rate = opts.resample_rate;
        }
        // Scaled to a 0.99 peak when it would clip (the int16 conversion's `audio_max`).
        crate::audio::normalize_peak(&mut out, 0.99);
        Ok(Output { audio: out, sample_rate: rate, index_used: index.map(|(p, _)| p.clone()), timings })
    }
}

fn load_index(path: Option<&Path>, voice: &VoiceManifest) -> Result<Option<(PathBuf, IvfFlat)>> {
    let Some(path) = path else { return Ok(None) };
    let idx = IvfFlat::read(path)?;
    ensure!(
        idx.dim == voice.feature_dim,
        "{} holds {}-d features but {} uses {}-d ({:?}) features",
        path.display(),
        idx.dim,
        voice.name,
        voice.feature_dim,
        voice.version
    );
    Ok(Some((path.to_path_buf(), idx)))
}

/// `Pipeline.get_f0` with RMVPE: log-mel, the network on frames padded to a multiple of
/// 32 (zeros), decode at threshold 0.03, then the curve's post-processing.
fn rmvpe_pitch(rmvpe: &mut Model, mel: &MelSpectrogram, audio: &[f32], semitones: f64, guard: &MemoryGuard) -> Result<Pitch> {
    let cfg = *mel.config();
    let frames = cfg.frames(audio.len());
    let padded_frames = f0::rmvpe_padded_frames(frames);
    let m = mel.compute(audio);
    let mut input = vec![0.0f32; cfg.n_mels * padded_frames];
    for b in 0..cfg.n_mels {
        input[b * padded_frames..b * padded_frames + frames].copy_from_slice(&m[b * frames..(b + 1) * frames]);
    }
    let tensor = TensorRef::from_array_view(([1usize, cfg.n_mels, padded_frames], input.as_slice()))?;
    let outputs = rmvpe.run(ort::inputs!["mel" => tensor], guard.run_options()).map_err(|e| guard.explain(e)).context("RMVPE")?;
    let (shape, hidden) = outputs["hidden"].try_extract_tensor::<f32>().context("RMVPE output")?;
    ensure!(
        shape.len() == 3 && shape[1] as usize == padded_frames && shape[2] as usize == f0::RMVPE_BINS,
        "RMVPE returned {shape:?}, expected [1, {padded_frames}, {}]",
        f0::RMVPE_BINS
    );
    let decoded = f0::rmvpe_decode(&hidden[..frames * f0::RMVPE_BINS], f0::RMVPE_THRESHOLD);
    Ok(f0::post_process(&decoded, semitones))
}

struct PieceContext<'a> {
    voice: &'a VoiceManifest,
    speaker: i64,
    index: Option<&'a (PathBuf, IvfFlat)>,
    opts: &'a Options,
    piece: u64,
    guard: &'a MemoryGuard,
}

/// HuBERT features of 16 kHz `audio`: `[frames][dim]` row-major.
fn hubert_features(hubert: &mut Model, audio: &[f32], dim: usize, guard: &MemoryGuard) -> Result<(Vec<f32>, usize)> {
    let tensor = TensorRef::from_array_view(([1usize, audio.len()], audio))?;
    let outputs = hubert.run(ort::inputs!["source" => tensor], guard.run_options()).map_err(|e| guard.explain(e)).context("HuBERT")?;
    let (shape, feats) = outputs["features"].try_extract_tensor::<f32>().context("HuBERT output")?;
    ensure!(shape.len() == 3 && shape[2] as usize == dim, "HuBERT returned {shape:?}, expected [1, frames, {dim}]");
    Ok((feats.to_vec(), shape[1] as usize))
}

/// `F.interpolate(feats, scale_factor=2)` (nearest) along frames.
fn repeat_frames(feats: &[f32], dim: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(feats.len() * 2);
    for frame in feats.chunks_exact(dim) {
        out.extend_from_slice(frame);
        out.extend_from_slice(frame);
    }
    out
}

/// `Pipeline.vc` for one piece: returns its output (untrimmed) and the time in
/// features (HuBERT + retrieval) and synthesis.
fn vc_piece(
    hubert: &mut Model,
    synth: &mut Model,
    ctx: &PieceContext,
    audio: &[f32],
    pitch: Option<Pitch>,
) -> Result<(Vec<f32>, Duration, Duration)> {
    let voice = ctx.voice;
    let dim = voice.feature_dim;
    let t0 = Instant::now();
    let (mut feats, frames) = hubert_features(hubert, audio, dim, ctx.guard)?;
    let protect = ctx.opts.protect < 0.5 && pitch.is_some();
    let feats0 = protect.then(|| feats.clone());
    if let Some((_, index)) = ctx.index {
        index.retrieve(&mut feats, ctx.opts.index_rate)?;
    }
    let mut feats = repeat_frames(&feats, dim);
    let feats0 = feats0.map(|f| repeat_frames(&f, dim));
    let t1 = Instant::now();

    let p_len = (audio.len() / WINDOW).min(2 * frames);
    ensure!(p_len > 0, "a piece of {} samples is too short to convert", audio.len());
    feats.truncate(p_len * dim);
    let pitch = pitch.map(|mut p| {
        p.coarse.truncate(p_len);
        p.hz.truncate(p_len);
        p
    });
    if let (Some(p), Some(f0)) = (&pitch, &feats0) {
        ensure!(p.hz.len() == p_len, "pitch has {} frames, features {p_len}", p.hz.len());
        // pitchff: 1 where voiced, `protect` where unvoiced.
        for (t, &hz) in p.hz.iter().enumerate() {
            let w = if hz > 0.0 { 1.0 } else { ctx.opts.protect };
            for (v, &v0) in feats[t * dim..(t + 1) * dim].iter_mut().zip(&f0[t * dim..(t + 1) * dim]) {
                *v = *v * w + v0 * (1.0 - w);
            }
        }
    }

    let inter = voice.inter_channels;
    let z_noise = noise::gaussian(ctx.opts.seed, ctx.piece, Stream::Prior, inter * p_len);
    let phone = TensorRef::from_array_view(([1usize, p_len, dim], feats.as_slice()))?;
    let lengths = [p_len as i64];
    let lengths = TensorRef::from_array_view(([1usize], &lengths[..]))?;
    let sid = [ctx.speaker];
    let sid = TensorRef::from_array_view(([1usize], &sid[..]))?;
    let z = TensorRef::from_array_view(([1usize, inter, p_len], z_noise.as_slice()))?;
    let run = ctx.guard.run_options();
    let audio_out = match &pitch {
        Some(p) => {
            let sine_noise = noise::gaussian(ctx.opts.seed, ctx.piece, Stream::Source, p_len * voice.hop);
            let coarse = TensorRef::from_array_view(([1usize, p_len], p.coarse.as_slice()))?;
            let hz = TensorRef::from_array_view(([1usize, p_len], p.hz.as_slice()))?;
            let sine = TensorRef::from_array_view(([1usize, p_len * voice.hop, 1], sine_noise.as_slice()))?;
            let outputs = synth
                .run(
                    ort::inputs![
                        "phone" => phone, "phone_lengths" => lengths, "pitch" => coarse, "pitchf" => hz,
                        "sid" => sid, "z_noise" => z, "sine_noise" => sine
                    ],
                    run,
                )
                .map_err(|e| ctx.guard.explain(e))
                .context("synthesiser")?;
            outputs["audio"].try_extract_tensor::<f32>().context("synthesiser output")?.1.to_vec()
        }
        None => {
            let outputs = synth
                .run(ort::inputs!["phone" => phone, "phone_lengths" => lengths, "sid" => sid, "z_noise" => z], run)
                .map_err(|e| ctx.guard.explain(e))
                .context("synthesiser")?;
            outputs["audio"].try_extract_tensor::<f32>().context("synthesiser output")?.1.to_vec()
        }
    };
    ensure!(audio_out.len() == p_len * voice.hop, "the synthesiser returned {} samples, expected {}", audio_out.len(), p_len * voice.hop);
    Ok((audio_out, t1 - t0, t1.elapsed()))
}

/// The ONNX Runtime libraries' folder: `RUSTRVC_RUNTIME_DIR`, else next to the executable.
pub fn runtime_dir() -> Result<PathBuf> {
    match std::env::var_os("RUSTRVC_RUNTIME_DIR") {
        Some(d) => Ok(PathBuf::from(d)),
        None => catalog::exe_dir(),
    }
}

/// Loads ONNX Runtime from [`runtime_dir`]. ONNX Runtime allows one environment per
/// process: open it once and share it between engines.
pub fn open_runtime() -> Result<Arc<Runtime>> {
    Ok(Arc::new(Runtime::new(&runtime_dir()?)?))
}

/// The version of a voice as a label (`v1` / `v2`).
pub fn version_label(v: Version) -> &'static str {
    match v {
        Version::V1 => "v1",
        Version::V2 => "v2",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_repeat_twice() {
        assert_eq!(repeat_frames(&[1.0, 2.0, 3.0, 4.0], 2), vec![1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0]);
    }

    #[test]
    fn options_are_checked() {
        assert!(Options::default().validate().is_ok());
        assert!(Options { index_rate: 1.5, ..Default::default() }.validate().is_err());
        assert!(Options { protect: 0.6, ..Default::default() }.validate().is_err());
        assert!("pm".parse::<F0Method>().is_err());
        assert_eq!("RMVPE".parse::<F0Method>().unwrap(), F0Method::Rmvpe);
    }
}
