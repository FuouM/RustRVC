//! `train/dataset/extract_f0.py` (RMVPE) and `train/dataset/extract_hubert_feature.py`
//! over an experiment's 16 kHz clips. Files that already exist are kept, as the scripts
//! skip them.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use rustrvc_core::{audio, engine::Extractor};

use crate::{
    experiment::{Experiment, clip_name, wav_files},
    npy,
};

/// Counts of one extraction pass.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Counts {
    pub done: usize,
    /// Already extracted, or (pitch) no voiced frame at all.
    pub skipped: usize,
    pub failed: usize,
}

/// A 16 kHz training clip as the scripts read it (`load_audio` / `sf.read`, mono).
pub fn read_clip(path: &Path) -> Result<Vec<f32>> {
    let decoded = audio::decode(path)?;
    ensure!(decoded.sample_rate == audio::FEATURE_RATE, "{} is {} Hz, not 16 kHz", path.display(), decoded.sample_rate);
    Ok(decoded.mono())
}

/// Pitch for every clip: `2a_f0/<clip>.wav.npy` (coarse, int64) and
/// `2b-f0nsf/<clip>.wav.npy` (Hz, f32). `report` gets each clip's name and outcome.
pub fn pitch(exp: &Experiment, ex: &mut Extractor, report: &mut dyn FnMut(&str, &Result<bool>)) -> Result<Counts> {
    let (coarse_dir, hz_dir) = (exp.f0_coarse(), exp.f0_hz());
    std::fs::create_dir_all(&coarse_dir)?;
    std::fs::create_dir_all(&hz_dir)?;
    let guard = ex.guard()?;
    let mut counts = Counts::default();
    for wav in wav_files(&exp.wavs16k())? {
        let file = wav.file_name().context("clip name")?.to_string_lossy().into_owned();
        let (coarse_path, hz_path) = (coarse_dir.join(format!("{file}.npy")), hz_dir.join(format!("{file}.npy")));
        if coarse_path.is_file() && hz_path.is_file() {
            counts.skipped += 1;
            continue;
        }
        let outcome = (|| -> Result<bool> {
            guard.check()?;
            let Some(p) = ex.pitch(&read_clip(&wav)?, &guard)? else { return Ok(false) };
            npy::write_f32(&hz_path, &[p.hz.len()], &p.hz)?;
            npy::write_i64(&coarse_path, &[p.coarse.len()], &p.coarse)?;
            Ok(true)
        })();
        match &outcome {
            Ok(true) => counts.done += 1,
            Ok(false) => counts.skipped += 1,
            Err(_) => counts.failed += 1,
        }
        report(&file, &outcome);
    }
    Ok(counts)
}

/// HuBERT features for every clip: `3_feature{256,768}/<clip>.npy`, `[frames, dim]` f32.
/// Clips whose features hold a NaN are not written.
pub fn features(exp: &Experiment, ex: &mut Extractor, report: &mut dyn FnMut(&str, &Result<bool>)) -> Result<Counts> {
    let out_dir = exp.features(ex.version());
    std::fs::create_dir_all(&out_dir)?;
    let guard = ex.guard()?;
    let dim = ex.version().feature_dim();
    let mut counts = Counts::default();
    for wav in wav_files(&exp.wavs16k())? {
        let out = out_dir.join(format!("{}.npy", wav.file_stem().context("clip name")?.to_string_lossy()));
        if out.is_file() {
            counts.skipped += 1;
            continue;
        }
        let outcome = (|| -> Result<bool> {
            guard.check()?;
            let (feats, frames) = ex.features(&read_clip(&wav)?, &guard)?;
            ensure!(!feats.iter().any(|v| v.is_nan()), "the features contain NaN");
            npy::write_f32(&out, &[frames, dim], &feats)?;
            Ok(true)
        })();
        match &outcome {
            Ok(_) => counts.done += 1,
            Err(_) => counts.failed += 1,
        }
        report(&clip_name(&wav), &outcome);
    }
    Ok(counts)
}
