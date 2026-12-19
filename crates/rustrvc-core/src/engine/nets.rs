//! One run of each network: the tensors that go in, the checks on what comes out.
//! Names of inputs and outputs are the ones `converter/convert.py` exports.

use anyhow::{Context, Result, ensure};
use ort::value::TensorRef;
use yojin::{guard::MemoryGuard, runtime::Model};

use crate::{
    f0::{self, Pitch},
    mel::MelSpectrogram,
};

/// `Pipeline.get_f0` with RMVPE: [`rmvpe_curve`], then the curve's post-processing.
pub(super) fn rmvpe_pitch(rmvpe: &mut Model, mel: &MelSpectrogram, audio: &[f32], semitones: f64, guard: &MemoryGuard) -> Result<Pitch> {
    Ok(f0::post_process(&rmvpe_curve(rmvpe, mel, audio, guard)?, semitones))
}

/// `RMVPE.infer_from_audio(audio, thred=0.03)`: the decoded curve in Hz, 0 where unvoiced.
pub(super) fn rmvpe_curve(rmvpe: &mut Model, mel: &MelSpectrogram, audio: &[f32], guard: &MemoryGuard) -> Result<Vec<f32>> {
    let cfg = *mel.config();
    let frames = cfg.frames(audio.len());
    let padded_frames = f0::rmvpe_padded_frames(frames);
    let m = mel.compute(audio);
    let mut input = vec![0.0f32; cfg.n_mels * padded_frames];
    for (dst, src) in input.chunks_exact_mut(padded_frames).zip(m.chunks_exact(frames)) {
        dst[..frames].copy_from_slice(src);
    }
    let tensor = TensorRef::from_array_view(([1usize, cfg.n_mels, padded_frames], input.as_slice()))?;
    let outputs = rmvpe.run(ort::inputs!["mel" => tensor], guard.run_options()).map_err(|e| guard.explain(e)).context("RMVPE")?;
    let (shape, hidden) = outputs["hidden"].try_extract_tensor::<f32>().context("RMVPE output")?;
    ensure!(
        shape.len() == 3 && shape[1] as usize == padded_frames && shape[2] as usize == f0::RMVPE_BINS,
        "RMVPE returned {shape:?}, expected [1, {padded_frames}, {}]",
        f0::RMVPE_BINS
    );
    Ok(f0::rmvpe_decode(&hidden[..frames * f0::RMVPE_BINS], f0::RMVPE_THRESHOLD))
}

/// HuBERT features of 16 kHz `audio`: `[frames][dim]` row-major, and the frame count.
pub(super) fn hubert_features(hubert: &mut Model, audio: &[f32], dim: usize, guard: &MemoryGuard) -> Result<(Vec<f32>, usize)> {
    let tensor = TensorRef::from_array_view(([1usize, audio.len()], audio))?;
    let outputs = hubert.run(ort::inputs!["source" => tensor], guard.run_options()).map_err(|e| guard.explain(e)).context("HuBERT")?;
    let (shape, feats) = outputs["features"].try_extract_tensor::<f32>().context("HuBERT output")?;
    ensure!(shape.len() == 3 && shape[2] as usize == dim, "HuBERT returned {shape:?}, expected [1, frames, {dim}]");
    Ok((feats.to_vec(), shape[1] as usize))
}

/// The synthesiser's inputs for one piece of `frames` feature frames.
pub(super) struct SynthInputs<'a> {
    /// `[frames][dim]` row-major.
    pub phone: &'a [f32],
    pub dim: usize,
    pub frames: usize,
    pub speaker: i64,
    /// The flow prior's noise, `[inter_channels][frames]`.
    pub z_noise: &'a [f32],
    pub inter_channels: usize,
    /// Voices that follow pitch: the curves and the NSF source's noise (`frames * hop`).
    pub pitch: Option<(&'a Pitch, &'a [f32])>,
}

/// `net_g.infer` for one piece: `frames * hop` samples.
pub(super) fn synthesise(synth: &mut Model, x: &SynthInputs, hop: usize, guard: &MemoryGuard) -> Result<Vec<f32>> {
    let frames = x.frames;
    let phone = TensorRef::from_array_view(([1usize, frames, x.dim], x.phone))?;
    let lengths = [frames as i64];
    let lengths = TensorRef::from_array_view(([1usize], &lengths[..]))?;
    let sid = [x.speaker];
    let sid = TensorRef::from_array_view(([1usize], &sid[..]))?;
    let z = TensorRef::from_array_view(([1usize, x.inter_channels, frames], x.z_noise))?;
    let run = guard.run_options();
    let outputs = match x.pitch {
        Some((p, sine_noise)) => {
            let coarse = TensorRef::from_array_view(([1usize, frames], p.coarse.as_slice()))?;
            let hz = TensorRef::from_array_view(([1usize, frames], p.hz.as_slice()))?;
            let sine = TensorRef::from_array_view(([1usize, frames * hop, 1], sine_noise))?;
            synth.run(
                ort::inputs![
                    "phone" => phone, "phone_lengths" => lengths, "pitch" => coarse, "pitchf" => hz,
                    "sid" => sid, "z_noise" => z, "sine_noise" => sine
                ],
                run,
            )
        }
        None => synth.run(ort::inputs!["phone" => phone, "phone_lengths" => lengths, "sid" => sid, "z_noise" => z], run),
    }
    .map_err(|e| guard.explain(e))
    .context("synthesiser")?;
    let audio = outputs["audio"].try_extract_tensor::<f32>().context("synthesiser output")?.1.to_vec();
    ensure!(audio.len() == frames * hop, "the synthesiser returned {} samples, expected {}", audio.len(), frames * hop);
    Ok(audio)
}
