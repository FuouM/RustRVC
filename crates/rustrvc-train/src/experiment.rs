//! An experiment folder, laid out as the WebUI's `logs/<name>`: sliced clips at the
//! training rate and at 16 kHz, pitch curves, HuBERT features, the file list, the
//! config, checkpoints and the index.

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result};
use rustrvc_core::catalog::Version;

/// An experiment folder and the names inside it.
#[derive(Debug, Clone)]
pub struct Experiment {
    pub dir: PathBuf,
}

impl Experiment {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    /// The experiment's name: the folder's name (`exp_name` in the scripts).
    pub fn name(&self) -> String {
        self.dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "experiment".into())
    }

    /// `0_gt_wavs`: clips at the training rate, f32 WAV.
    pub fn gt_wavs(&self) -> PathBuf {
        self.dir.join("0_gt_wavs")
    }

    /// `1_16k_wavs`: the same clips at 16 kHz.
    pub fn wavs16k(&self) -> PathBuf {
        self.dir.join("1_16k_wavs")
    }

    /// `2a_f0`: coarse pitch (1–255) per 10 ms frame, `<clip>.wav.npy`.
    pub fn f0_coarse(&self) -> PathBuf {
        self.dir.join("2a_f0")
    }

    /// `2b-f0nsf`: pitch in Hz per 10 ms frame, `<clip>.wav.npy`.
    pub fn f0_hz(&self) -> PathBuf {
        self.dir.join("2b-f0nsf")
    }

    /// `3_feature256` (v1) / `3_feature768` (v2): HuBERT features, `<clip>.npy`.
    pub fn features(&self, version: Version) -> PathBuf {
        self.dir.join(format!("3_feature{}", version.feature_dim()))
    }

    /// `mute`: the silent clip every speaker trains on twice (the WebUI's `logs/mute`).
    pub fn mute(&self) -> PathBuf {
        self.dir.join("mute")
    }

    pub fn filelist(&self) -> PathBuf {
        self.dir.join("filelist.txt")
    }

    pub fn config(&self) -> PathBuf {
        self.dir.join("config.json")
    }

    /// Creates the folder (and its parents).
    pub fn create(&self) -> Result<()> {
        fs::create_dir_all(&self.dir).with_context(|| format!("creating {}", self.dir.display()))
    }
}

/// The `.wav` files of `dir`, sorted by name (`sorted(os.listdir(...))`).
pub fn wav_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("wav")))
        .collect();
    files.sort();
    Ok(files)
}

/// The stem up to the first dot (`name.split(".")[0]`), as the file list matches clips.
pub fn clip_name(path: &Path) -> String {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    name.split('.').next().unwrap_or_default().to_string()
}

/// Runs `job` over `items` on up to `threads` threads, results in item order.
pub fn parallel<T: Sync, R: Send>(items: &[T], threads: usize, job: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = threads.clamp(1, items.len().max(1));
    let mut out: Vec<Option<R>> = (0..items.len()).map(|_| None).collect();
    std::thread::scope(|s| {
        for (slots, chunk) in out.chunks_mut(items.len().div_ceil(threads).max(1)).zip(items.chunks(items.len().div_ceil(threads).max(1))) {
            let job = &job;
            s.spawn(move || {
                for (slot, item) in slots.iter_mut().zip(chunk) {
                    *slot = Some(job(item));
                }
            });
        }
    });
    out.into_iter().map(|r| r.expect("every item ran")).collect()
}
