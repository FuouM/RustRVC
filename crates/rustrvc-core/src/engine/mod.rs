//! The conversion engine: ONNX Runtime sessions (through yojin) for HuBERT, RMVPE and
//! one voice, and `Pipeline.pipeline` (`infer/vc/pipeline.py`) on top of them. The CLI
//! and the app drive the same [`Engine`].

mod extract;
mod nets;
mod options;

use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use yojin::{
    guard::MemoryGuard,
    runtime::{Backend, Model, Runtime, SessionConfig},
    safety::{Ledger, Policy, Safety},
};

pub use self::extract::Extractor;
use self::nets::SynthInputs;
pub use self::options::{EngineConfig, F0Method, Options, Output, Progress, Timings};
use crate::{
    audio::FEATURE_RATE,
    catalog::{self, BaseManifest, VoiceManifest},
    dsp,
    f0::Pitch,
    index::IvfFlat,
    mel::{MelConfig, MelSpectrogram},
    noise::{self, Stream},
    resample,
    segment::{self, WINDOW},
};

/// A faiss index and the file it came from.
struct LoadedIndex {
    path: PathBuf,
    index: IvfFlat,
}

struct Loaded {
    voice: VoiceManifest,
    hubert: Model,
    rmvpe: Option<Model>,
    synth: Model,
    index: Option<LoadedIndex>,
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
        let session = session_config(models, &cfg);
        Ok(Self { runtime, models: models.to_path_buf(), base, cfg, session, loaded: None, mel: MelSpectrogram::new(MelConfig::RMVPE) })
    }

    pub fn models_dir(&self) -> &Path {
        &self.models
    }

    pub fn config(&self) -> &EngineConfig {
        &self.cfg
    }

    /// A memory guard for one job on this engine's backend.
    pub fn guard(&self) -> Result<MemoryGuard> {
        start_guard(&self.cfg)
    }

    /// Loads `voice` (and the base networks it needs); a no-op when it is loaded.
    /// `index`: an index file to use instead of the voice's own.
    pub fn load(&mut self, voice: &VoiceManifest, index: Option<&Path>, guard: &MemoryGuard) -> Result<()> {
        let index = index.map(Path::to_path_buf).or_else(|| voice.index_path());
        if let Some(l) = &mut self.loaded
            && l.voice.dir == voice.dir
            && l.voice.onnx == voice.onnx
        {
            if l.index.as_ref().map(|i| &i.path) != index.as_ref() {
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
        let padded32 = to_f32(&padded);
        let p_len = padded.len() / WINDOW;

        let pitch = if voice.f0 {
            progress(Progress::Pitch);
            let t = Instant::now();
            let rmvpe = l.rmvpe.as_mut().context("RMVPE is not loaded")?;
            let mut p = nets::rmvpe_pitch(rmvpe, mel, &padded32, opts.pitch, guard)?;
            p.truncate(p_len);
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
            let piece_pitch = pitch.as_ref().map(|p| p.frames(piece.frame_start, piece.frame_end));
            let ctx = PieceContext { voice, speaker, index: index.map(|i| &i.index), opts, piece: k as u64, guard };
            let converted = vc_piece(&mut l.hubert, &mut l.synth, &ctx, &padded32[piece.start..piece.end], piece_pitch)?;
            timings.features += converted.features.as_secs_f64();
            timings.synthesis += converted.synthesis.as_secs_f64();
            out.extend_from_slice(segment::trim_output(&converted.audio, t_pad_tgt));
        }
        progress(Progress::Piece { done: pieces.len(), total: pieces.len() });

        if opts.rms_mix_rate != 1.0 {
            dsp::change_rms(&to_f32(&filtered), FEATURE_RATE, &mut out, voice.sample_rate, opts.rms_mix_rate);
        }
        let mut rate = voice.sample_rate;
        if let Some(to) = opts.resample_to(voice.sample_rate) {
            out = resample::resampy(&out, voice.sample_rate, to, resample::Kaiser::Best);
            rate = to;
        }
        // Scaled to a 0.99 peak when it would clip (the int16 conversion's `audio_max`).
        crate::audio::normalize_peak(&mut out, 0.99);
        Ok(Output { audio: out, sample_rate: rate, index_used: index.map(|i| i.path.clone()), timings })
    }
}

/// ONNX Runtime session settings for `cfg` with models under `models`.
fn session_config(models: &Path, cfg: &EngineConfig) -> SessionConfig {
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
    session
}

/// A memory guard for one job on `cfg`'s backend.
fn start_guard(cfg: &EngineConfig) -> Result<MemoryGuard> {
    if cfg.backend == Backend::Cpu {
        ensure!(cfg.vram_cap.is_none(), "a VRAM limit applies to GPU backends only");
        return MemoryGuard::start(None);
    }
    #[cfg(windows)]
    {
        let gpu = yojin::gpu::Gpu::open(cfg.adapter)?;
        let limit = gpu.limit(cfg.vram_cap)?;
        MemoryGuard::start(Some((cfg.adapter, limit)))
    }
    #[cfg(not(windows))]
    {
        ensure!(cfg.vram_cap.is_none(), "VRAM limits need DXGI and are Windows-only for now");
        MemoryGuard::start(None)
    }
}

fn to_f32(x: &[f64]) -> Vec<f32> {
    x.iter().map(|&v| v as f32).collect()
}

fn load_index(path: Option<&Path>, voice: &VoiceManifest) -> Result<Option<LoadedIndex>> {
    let Some(path) = path else { return Ok(None) };
    let index = IvfFlat::read(path)?;
    ensure!(
        index.dim == voice.feature_dim,
        "{} holds {}-d features but {} uses {}-d ({:?}) features",
        path.display(),
        index.dim,
        voice.name,
        voice.feature_dim,
        voice.version
    );
    Ok(Some(LoadedIndex { path: path.to_path_buf(), index }))
}

/// What every piece of one conversion shares.
struct PieceContext<'a> {
    voice: &'a VoiceManifest,
    speaker: i64,
    index: Option<&'a IvfFlat>,
    opts: &'a Options,
    /// The piece's number, which keys its noise.
    piece: u64,
    guard: &'a MemoryGuard,
}

/// One piece's output (untrimmed) and the time it took.
struct PieceOutput {
    audio: Vec<f32>,
    /// HuBERT and retrieval.
    features: Duration,
    synthesis: Duration,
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

/// `Pipeline.vc` for one piece of 16 kHz `audio`.
fn vc_piece(hubert: &mut Model, synth: &mut Model, ctx: &PieceContext, audio: &[f32], pitch: Option<Pitch>) -> Result<PieceOutput> {
    let voice = ctx.voice;
    let dim = voice.feature_dim;
    let t0 = Instant::now();
    let (mut feats, frames) = nets::hubert_features(hubert, audio, dim, ctx.guard)?;
    let protect = ctx.opts.protect < 0.5 && pitch.is_some();
    let feats0 = protect.then(|| feats.clone());
    if let Some(index) = ctx.index {
        index.retrieve(&mut feats, ctx.opts.index_rate)?;
    }
    let mut feats = repeat_frames(&feats, dim);
    let feats0 = feats0.map(|f| repeat_frames(&f, dim));
    let t1 = Instant::now();

    let p_len = (audio.len() / WINDOW).min(2 * frames);
    ensure!(p_len > 0, "a piece of {} samples is too short to convert", audio.len());
    feats.truncate(p_len * dim);
    let pitch = pitch.map(|mut p| {
        p.truncate(p_len);
        p
    });
    if let (Some(p), Some(f0)) = (&pitch, &feats0) {
        ensure!(p.hz.len() == p_len, "pitch has {} frames, features {p_len}", p.hz.len());
        // pitchff: 1 where voiced, `protect` where unvoiced.
        for ((frame, frame0), &hz) in feats.chunks_exact_mut(dim).zip(f0.chunks_exact(dim)).zip(&p.hz) {
            let w = if hz > 0.0 { 1.0 } else { ctx.opts.protect };
            for (v, &v0) in frame.iter_mut().zip(frame0) {
                *v = *v * w + v0 * (1.0 - w);
            }
        }
    }

    let z_noise = noise::gaussian(ctx.opts.seed, ctx.piece, Stream::Prior, voice.inter_channels * p_len);
    let sine_noise = pitch.as_ref().map(|_| noise::gaussian(ctx.opts.seed, ctx.piece, Stream::Source, p_len * voice.hop));
    let inputs = SynthInputs {
        phone: &feats,
        dim,
        frames: p_len,
        speaker: ctx.speaker,
        z_noise: &z_noise,
        inter_channels: voice.inter_channels,
        pitch: pitch.as_ref().zip(sine_noise.as_deref()),
    };
    let audio = nets::synthesise(synth, &inputs, voice.hop, ctx.guard)?;
    Ok(PieceOutput { audio, features: t1 - t0, synthesis: t1.elapsed() })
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_repeat_twice() {
        assert_eq!(repeat_frames(&[1.0, 2.0, 3.0, 4.0], 2), vec![1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0]);
    }
}
