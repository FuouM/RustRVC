//! RustRVC training. Dataset preparation mirrors the WebUI's training tab:
//! [`preprocess`] (`train/preprocess.py`), [`extract`] (`train/dataset/extract_f0.py`,
//! `extract_hubert_feature.py`), [`filelist`] (`webui.py` `run_train_model`) and
//! [`retrieval`] (`train/train_index.py`), all in an [`experiment::Experiment`] folder
//! laid out like `logs/<name>`. [`model`] holds the networks [`trainer`] trains on
//! batches from [`data`]; [`export`] writes the trained voice as an RVC small model.

pub mod config;
pub mod data;
pub mod experiment;
pub mod export;
pub mod extract;
pub mod filelist;
pub mod filter;
pub mod model;
pub mod npy;
pub mod preprocess;
pub mod pth;
pub mod retrieval;
pub mod slicer;
pub mod trainer;

use anyhow::{Context, Result};
use burn::tensor::Device;

/// The device `name` names: `cpu`, `cuda[:N]` (`cuda` feature), `wgpu` (the best GPU) or
/// `wgpu:N` (the Nth discrete GPU; `wgpu` feature). Call `.autodiff()` on it to train.
#[cfg_attr(not(any(feature = "cuda", feature = "wgpu")), allow(unused_variables))]
pub fn device(name: &str) -> Result<Device> {
    let (kind, index) = match name.split_once(':') {
        Some((k, i)) => (k, Some(i.parse::<usize>().with_context(|| format!("device index in {name}"))?)),
        None => (name, None),
    };
    let d = match kind {
        "cpu" => Device::flex(),
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(index.unwrap_or(0)),
        #[cfg(feature = "wgpu")]
        "wgpu" => Device::wgpu(index.map_or(burn::tensor::DeviceKind::DefaultDevice, burn::tensor::DeviceKind::DiscreteGpu)),
        // A guard, so builds with either feature don't flag the arm as unreachable.
        other if matches!(other, "cuda" | "wgpu") => {
            anyhow::bail!("this build has no {kind} backend; build rustrvc-train with --features {kind}")
        }
        other => anyhow::bail!("unknown device {other}; use cpu, cuda or wgpu"),
    };
    Ok(d)
}
