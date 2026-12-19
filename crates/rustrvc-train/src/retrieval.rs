//! `train/train_index.py` for a single-speaker experiment: every HuBERT feature frame,
//! shuffled, reduced to 10 000 mini-batch k-means centres above 200 000 frames, then an
//! `IVF{n},Flat` index trained and filled with them. Writes
//! `added_IVF{n}_Flat_nprobe_1_{name}_{version}.index`, the file conversion reads.

use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use rustrvc_core::{
    catalog::Version,
    index::{self, IvfFlat},
    kmeans,
    noise::Rng,
};

use crate::{experiment::Experiment, npy};

/// What [`build`] wrote.
#[derive(Debug)]
pub struct Built {
    pub path: PathBuf,
    /// Feature frames read.
    pub frames: usize,
    /// Vectors in the index (frames, or the reduced centres).
    pub vectors: usize,
    pub lists: usize,
}

/// Builds the experiment's retrieval index from `3_feature*`; `threads` sets the
/// mini-batch size as the script does (`256 * n_cpu`).
pub fn build(exp: &Experiment, version: Version, threads: usize, seed: u64) -> Result<Built> {
    let dim = version.feature_dim();
    let dir = exp.features(version);
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .with_context(|| format!("reading {}; extract features first", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("npy")))
        .collect();
    files.sort();
    ensure!(!files.is_empty(), "{} has no features; extract features first", dir.display());
    let mut rows: Vec<Vec<f32>> = Vec::new();
    for f in &files {
        let a = npy::read(f)?;
        ensure!(a.shape().len() == 2 && a.shape()[1] == dim, "{} has shape {:?}, expected [frames, {dim}]", f.display(), a.shape());
        rows.extend(a.into_f32().chunks_exact(dim).map(<[f32]>::to_vec));
    }
    let frames = rows.len();
    Rng::new(seed).shuffle(&mut rows);
    let mut data: Vec<f32> = rows.concat();
    if frames > index::REDUCE_ABOVE {
        data = kmeans::minibatch_kmeans(&data, dim, index::REDUCED_CENTRES, 256 * threads.max(1), seed);
    }
    let vectors = data.len() / dim;
    let lists = index::ivf_lists(vectors);
    let mut idx = IvfFlat::train(dim, lists, &data)?;
    for batch in data.chunks(8192 * dim) {
        idx.add(batch)?;
    }
    let path = exp.dir.join(format!("added_IVF{lists}_Flat_nprobe_1_{}_{}.index", exp.name(), version.label()));
    idx.write(&path)?;
    Ok(Built { path, frames, vectors, lists })
}
