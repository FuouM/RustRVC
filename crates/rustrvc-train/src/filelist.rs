//! `webui.py` `run_train_model`'s preparation: the file list (`filelist.txt`) of clips
//! that have every file, plus a silent clip twice per speaker, and the experiment's
//! `config.json`.

use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use rustrvc_core::{
    audio,
    catalog::Version,
    encode::{self, OutputFormat},
    engine::Extractor,
};

use crate::{
    config::Rate,
    experiment::{Experiment, clip_name},
    npy,
};

/// Length of the silent clip (the WebUI's `logs/mute` clips are 3 s).
pub const MUTE_SECONDS: usize = 3;

/// One line of the file list: paths and the speaker id.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    pub wav: PathBuf,
    pub features: PathBuf,
    /// Coarse and Hz pitch files, for voices that follow pitch.
    pub pitch: Option<(PathBuf, PathBuf)>,
    pub speaker: i64,
}

impl Entry {
    /// `wav|features[|coarse|hz]|speaker`, the separator `train/utils.py` splits on.
    pub fn line(&self) -> String {
        let mut parts = vec![self.wav.display().to_string(), self.features.display().to_string()];
        if let Some((c, h)) = &self.pitch {
            parts.push(c.display().to_string());
            parts.push(h.display().to_string());
        }
        parts.push(self.speaker.to_string());
        parts.join("|")
    }

    /// Parses a line with (`f0`) or without pitch files.
    pub fn parse(line: &str, f0: bool) -> Result<Self> {
        let p: Vec<&str> = line.trim().split('|').collect();
        let need = if f0 { 5 } else { 3 };
        ensure!(p.len() >= need, "file list line has {} fields, expected {need}: {line}", p.len());
        let speaker = p[need - 1].trim().parse().with_context(|| format!("speaker id in: {line}"))?;
        Ok(Self { wav: p[0].into(), features: p[1].into(), pitch: f0.then(|| (p[2].into(), p[3].into())), speaker })
    }
}

/// The names (up to the first dot) of the files in `dir`; empty when it does not exist.
fn names(dir: &Path) -> Result<BTreeSet<String>> {
    if !dir.is_dir() {
        return Ok(BTreeSet::new());
    }
    Ok(fs::read_dir(dir)?.filter_map(|e| e.ok()).map(|e| clip_name(&e.path())).filter(|n| !n.is_empty()).collect())
}

/// The silent clip's paths under `<exp>/mute` (the WebUI's `logs/mute`).
pub struct Mute {
    pub features: PathBuf,
    pub coarse: PathBuf,
    pub hz: PathBuf,
}

impl Mute {
    pub fn new(exp: &Experiment, version: Version) -> Self {
        let root = exp.mute();
        Self {
            features: root.join(format!("3_feature{}", version.feature_dim())).join("mute.npy"),
            coarse: root.join("2a_f0").join("mute.wav.npy"),
            hz: root.join("2b-f0nsf").join("mute.wav.npy"),
        }
    }

    /// The silent clip at the training rate: `0_gt_wavs/mute<rate>.wav`.
    pub fn wav(exp: &Experiment, rate: Rate) -> PathBuf {
        exp.mute().join("0_gt_wavs").join(format!("mute{}.wav", rate.label()))
    }

    /// Writes the silent clip's HuBERT features (of the silence itself) and flat pitch
    /// files (coarse 1, 0 Hz), unless they exist.
    pub fn extract(&self, ex: &mut Extractor) -> Result<()> {
        for p in [&self.features, &self.coarse, &self.hz] {
            fs::create_dir_all(p.parent().expect("parent"))?;
        }
        if !self.features.is_file() {
            let guard = ex.guard()?;
            let dim = ex.version().feature_dim();
            let (v, frames) = ex.features(&vec![0.0; MUTE_SECONDS * audio::FEATURE_RATE as usize], &guard)?;
            npy::write_f32(&self.features, &[frames, dim], &v)?;
        }
        if !(self.coarse.is_file() && self.hz.is_file()) {
            let frames = MUTE_SECONDS * audio::FEATURE_RATE as usize / 160;
            npy::write_i64(&self.coarse, &[frames], &vec![1; frames])?;
            npy::write_f32(&self.hz, &[frames], &vec![0.0; frames])?;
        }
        Ok(())
    }

    /// The file list's entry for the silent clip; writes the clip at `rate` if needed.
    pub fn entry(&self, exp: &Experiment, rate: Rate, f0: bool, speaker: i64) -> Result<Entry> {
        ensure!(self.features.is_file(), "{} is missing; run extraction first", self.features.display());
        ensure!(!f0 || (self.coarse.is_file() && self.hz.is_file()), "the silent clip's pitch files are missing; run extraction first");
        let wav = Self::wav(exp, rate);
        if !wav.is_file() {
            fs::create_dir_all(wav.parent().expect("parent"))?;
            encode::write_mono(&wav, &vec![0.0; MUTE_SECONDS * rate.hz() as usize], rate.hz(), OutputFormat::Wav { bits: 32 })?;
        }
        Ok(Entry { wav, features: self.features.clone(), pitch: f0.then(|| (self.coarse.clone(), self.hz.clone())), speaker })
    }
}

/// The file list for a single-speaker experiment: every clip with all its files, sorted,
/// then the silent clip twice, shuffled with `seed` (`random.shuffle` in the WebUI).
pub fn build(exp: &Experiment, version: Version, f0: bool, speaker: i64, mute: &Entry, seed: u64) -> Result<Vec<Entry>> {
    let mut common = names(&exp.gt_wavs())?;
    let mut keep = |dir: &Path| -> Result<()> {
        let n = names(dir)?;
        common.retain(|c| n.contains(c));
        Ok(())
    };
    keep(&exp.features(version))?;
    if f0 {
        keep(&exp.f0_coarse())?;
        keep(&exp.f0_hz())?;
    }
    ensure!(!common.is_empty(), "no clip has every file yet; run preprocessing and extraction first");
    let mut list: Vec<Entry> = common
        .iter()
        .map(|name| Entry {
            wav: exp.gt_wavs().join(format!("{name}.wav")),
            features: exp.features(version).join(format!("{name}.npy")),
            pitch: f0.then(|| (exp.f0_coarse().join(format!("{name}.wav.npy")), exp.f0_hz().join(format!("{name}.wav.npy")))),
            speaker,
        })
        .collect();
    list.push(mute.clone());
    list.push(mute.clone());
    shuffle(&mut list, seed);
    Ok(list)
}

/// Fisher–Yates with a splitmix64 stream.
pub fn shuffle<T>(v: &mut [T], seed: u64) {
    let mut state = seed;
    for i in (1..v.len()).rev() {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let j = (rustrvc_core::noise::splitmix64(state) % (i as u64 + 1)) as usize;
        v.swap(i, j);
    }
}

/// Writes `filelist.txt`, one entry per line.
pub fn write(path: &Path, list: &[Entry]) -> Result<()> {
    let text = list.iter().map(Entry::line).collect::<Vec<_>>().join("\n");
    fs::write(path, text).with_context(|| format!("writing {}", path.display()))
}

/// Reads a file list (ours or the WebUI's).
pub fn read(path: &Path, f0: bool) -> Result<Vec<Entry>> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    text.lines().filter(|l| !l.trim().is_empty()).map(|l| Entry::parse(l, f0)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_round_trip() {
        let e = Entry {
            wav: "a/0_1.wav".into(),
            features: "b/0_1.npy".into(),
            pitch: Some(("c/0_1.wav.npy".into(), "d/0_1.wav.npy".into())),
            speaker: 3,
        };
        assert_eq!(e.line(), "a/0_1.wav|b/0_1.npy|c/0_1.wav.npy|d/0_1.wav.npy|3");
        assert_eq!(Entry::parse(&e.line(), true).unwrap(), e);
        let n = Entry { pitch: None, ..e };
        assert_eq!(Entry::parse(&n.line(), false).unwrap(), n);
    }

    #[test]
    fn shuffle_is_a_permutation() {
        let mut v: Vec<u32> = (0..50).collect();
        shuffle(&mut v, 9);
        let mut s = v.clone();
        s.sort();
        assert_eq!(s, (0..50).collect::<Vec<_>>());
        assert_ne!(v, s);
    }
}
