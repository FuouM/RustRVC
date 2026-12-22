//! `train/preprocess.py`: each input file is decoded at the training rate, high-passed
//! (48 Hz, `lfilter`), cut at silences, split into 3.7 s clips that overlap by 0.3 s,
//! peak-normalised and written at the training rate and at 16 kHz.

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result};
use rustrvc_core::{
    audio,
    encode::{self, OutputFormat},
};

use crate::{
    experiment::{Experiment, parallel},
    filter,
    slicer::Slicer,
};

/// `PreProcess`'s settings.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    pub sample_rate: u32,
    /// Clip length in seconds (`per`, 3.7 by default; the WebUI's slider).
    pub per: f64,
    /// Overlap between consecutive clips (0.3 s).
    pub overlap: f64,
    /// Peak the normalised clips aim for (0.9).
    pub max: f64,
    /// Share of the normalised clip in the mix with the original (0.75).
    pub alpha: f64,
}

impl Settings {
    pub fn new(sample_rate: u32) -> Self {
        Self { sample_rate, per: 3.7, overlap: 0.3, max: 0.9, alpha: 0.75 }
    }

    /// Clips after `tail` seconds become the last clip of a chunk: `per + overlap`.
    fn tail(&self) -> f64 {
        self.per + self.overlap
    }
}

/// One input file's result.
#[derive(Debug)]
pub struct FileReport {
    pub input: PathBuf,
    pub written: usize,
    /// Clips left out for an invalid peak (silent, non-finite or above 2.5).
    pub skipped: usize,
    pub error: Option<String>,
}

/// `PreProcess.pipeline`'s clips of one decoded, filtered recording: `(number, range)`.
///
/// Each silence-cut chunk gives 3.7 s clips every 3.4 s, and its remainder (anything
/// up to 4 s) as a last clip numbered one past the clip before it. The next chunk's
/// numbering starts at that same number, so upstream RVC overwrites a remainder whenever
/// the next chunk opens with a full clip; the list holds what each name ends up holding.
/// This repo's `preprocess.py` writes a remainder only for the last chunk (its
/// `norm_write` sits outside the chunk loop), which also drops the remainders upstream
/// keeps; the port follows upstream, which writes a superset of this repo's clips.
pub fn clip_ranges(x: &[f64], settings: &Settings, slicer: &Slicer) -> Vec<(usize, std::ops::Range<usize>)> {
    let sr = settings.sample_rate as f64;
    let mut written: Vec<(usize, std::ops::Range<usize>)> = Vec::new();
    let mut idx = 0usize;
    for chunk in slicer.slice(x) {
        let len = chunk.len();
        let mut i = 0usize;
        loop {
            let start = (sr * (settings.per - settings.overlap) * i as f64) as usize;
            i += 1;
            if len.saturating_sub(start) as f64 > settings.tail() * sr {
                let end = (start + (settings.per * sr) as usize).min(len);
                written.push((idx, chunk.start + start..chunk.start + end));
                idx += 1;
            } else {
                idx += 1;
                written.push((idx, chunk.start + start.min(len)..chunk.end));
                break;
            }
        }
    }
    // Later writes of a name replace earlier ones.
    let mut out: Vec<(usize, std::ops::Range<usize>)> = Vec::new();
    for (n, r) in written {
        out.retain(|(m, _)| *m != n);
        out.push((n, r));
    }
    out.sort_by_key(|(n, _)| *n);
    out
}

/// `norm_write`'s scaling: `x / peak * (max * alpha) + (1 - alpha) * x`. `None` for a
/// clip whose peak is not finite, is 0, or is above 2.5.
pub fn normalise(x: &[f64], settings: &Settings) -> Option<Vec<f32>> {
    let peak = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if !peak.is_finite() || peak <= 0.0 || peak > 2.5 || x.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let gain = settings.max * settings.alpha / peak;
    Some(x.iter().map(|&v| (v * gain + (1.0 - settings.alpha) * v) as f32).collect())
}

/// Decodes `path` to mono at `rate` (`load_audio(path, sr)`).
pub fn load(path: &Path, rate: u32) -> Result<Vec<f32>> {
    let decoded = audio::decode(path)?;
    audio::resample(&decoded.mono(), decoded.sample_rate, rate)
}

/// `PreProcess.pipeline` for one file: writes `<key>_<n>.wav` into both clip folders.
fn process_file(exp: &Experiment, path: &Path, key: &str, settings: &Settings) -> Result<(usize, usize)> {
    let x = load(path, settings.sample_rate)?;
    let x = filter::highpass(&x, settings.sample_rate);
    let slicer = Slicer::training(settings.sample_rate);
    let (mut written, mut skipped) = (0, 0);
    for (idx, range) in clip_ranges(&x, settings, &slicer) {
        let Some(clip) = normalise(&x[range], settings) else {
            skipped += 1;
            continue;
        };
        let name = format!("{key}_{idx}.wav");
        encode::write_mono(&exp.gt_wavs().join(&name), &clip, settings.sample_rate, OutputFormat::Wav { bits: 32 })?;
        let clip16 = audio::resample(&clip, settings.sample_rate, audio::FEATURE_RATE)?;
        encode::write_mono(&exp.wavs16k().join(&name), &clip16, audio::FEATURE_RATE, OutputFormat::Wav { bits: 32 })?;
        written += 1;
    }
    Ok((written, skipped))
}

/// The files `preprocess_trainset` reads from `input`: every file in it, sorted by name.
pub fn input_files(input: &Path) -> Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = fs::read_dir(input)
        .with_context(|| format!("reading {}", input.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .collect();
    files.sort();
    Ok(files)
}

/// `preprocess_trainset(input, sr, n_p, exp_dir, per)`: clears earlier clips, then cuts
/// every file of `input` (file `i` of the sorted list gets key `i`) on `threads` threads.
pub fn run(input: &Path, exp: &Experiment, settings: &Settings, threads: usize) -> Result<Vec<FileReport>> {
    exp.create()?;
    for dir in [exp.gt_wavs(), exp.wavs16k()] {
        fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
        for old in crate::experiment::wav_files(&dir)? {
            fs::remove_file(&old).with_context(|| format!("removing {}", old.display()))?;
        }
    }
    let files: Vec<(usize, PathBuf)> = input_files(input)?.into_iter().enumerate().collect();
    Ok(parallel(&files, threads, |(i, path)| match process_file(exp, path, &i.to_string(), settings) {
        Ok((written, skipped)) => FileReport { input: path.clone(), written, skipped, error: None },
        Err(e) => FileReport { input: path.clone(), written: 0, skipped: 0, error: Some(format!("{e:#}")) },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_chunk_splits_with_overlap() {
        let s = Settings::new(16000);
        let x = vec![0.5f64; 16000 * 10];
        let clips = clip_ranges(&x, &s, &Slicer::training(16000));
        // 10 s of steady sound: clips start every 3.4 s while more than 4 s remain.
        let starts: Vec<usize> = clips.iter().map(|c| c.1.start).collect();
        assert_eq!(starts, vec![0, 54400, 108800]);
        assert_eq!(clips[0].1.len(), 59200);
        assert_eq!(clips.last().unwrap().1.end, x.len());
        assert_eq!(clips.iter().map(|c| c.0).collect::<Vec<_>>(), vec![0, 1, 3]);
    }

    #[test]
    fn short_chunks_each_keep_a_clip() {
        let sr = 16000;
        let tone = |n: usize| (0..n).map(|i| (i as f64 * 0.05).sin() * 0.5).collect::<Vec<_>>();
        let mut x = tone(sr * 2);
        x.extend(vec![0.0; sr]);
        x.extend(tone(sr * 2));
        let clips = clip_ranges(&x, &Settings::new(sr as u32), &Slicer::training(sr as u32));
        // Two short chunks: remainders numbered 1 and 2.
        assert_eq!(clips.iter().map(|c| c.0).collect::<Vec<_>>(), vec![1, 2]);
    }

    #[test]
    fn normalise_mixes_toward_the_target_peak() {
        let s = Settings::new(16000);
        let y = normalise(&[0.5, -0.25], &s).unwrap();
        assert!((y[0] - (0.5 / 0.5 * 0.675 + 0.125) as f32).abs() < 1e-7);
        assert!(normalise(&[0.0, 0.0], &s).is_none());
        assert!(normalise(&[3.0], &s).is_none());
    }
}
