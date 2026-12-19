//! Training hyperparameters: `configs/{v1,v2}/{32k,40k,48k}.json`, the files the WebUI
//! copies to an experiment's `config.json` (`webui.py` `run_train_model`).

use std::{fs, path::Path};

use anyhow::{Context, Result, bail};
use rustrvc_core::catalog::Version;
use serde::{Deserialize, Serialize};

/// The `train` section.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainParams {
    pub log_interval: usize,
    pub seed: u64,
    pub epochs: usize,
    pub learning_rate: f64,
    pub betas: [f64; 2],
    pub eps: f64,
    pub batch_size: usize,
    pub lr_decay: f64,
    pub segment_size: usize,
    pub init_lr_ratio: f64,
    pub warmup_epochs: usize,
    pub c_mel: f64,
    pub c_kl: f64,
}

/// The `data` section.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DataParams {
    pub max_wav_value: f64,
    pub sampling_rate: u32,
    pub filter_length: usize,
    pub hop_length: usize,
    pub win_length: usize,
    pub n_mel_channels: usize,
    pub mel_fmin: f64,
    pub mel_fmax: Option<f64>,
}

/// The `model` section: the synthesiser's shape (`SynthesizerTrnMs*NSFsid` arguments).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelParams {
    pub inter_channels: usize,
    pub hidden_channels: usize,
    pub filter_channels: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub kernel_size: usize,
    pub p_dropout: f64,
    pub resblock: String,
    pub resblock_kernel_sizes: Vec<usize>,
    pub resblock_dilation_sizes: Vec<Vec<usize>>,
    pub upsample_rates: Vec<usize>,
    pub upsample_initial_channel: usize,
    pub upsample_kernel_sizes: Vec<usize>,
    pub use_spectral_norm: bool,
    pub gin_channels: usize,
    pub spk_embed_dim: usize,
}

/// A whole `config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Config {
    pub train: TrainParams,
    pub data: DataParams,
    pub model: ModelParams,
}

/// RVC's training rates, as the WebUI names them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rate {
    K32,
    K40,
    K48,
}

impl Rate {
    pub fn hz(self) -> u32 {
        match self {
            Rate::K32 => 32_000,
            Rate::K40 => 40_000,
            Rate::K48 => 48_000,
        }
    }

    /// `32k` / `40k` / `48k`: the voice file's `sr` field and the WebUI's label.
    pub fn label(self) -> &'static str {
        match self {
            Rate::K32 => "32k",
            Rate::K40 => "40k",
            Rate::K48 => "48k",
        }
    }
}

impl std::str::FromStr for Rate {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "32k" | "32000" => Rate::K32,
            "40k" | "40000" => Rate::K40,
            "48k" | "48000" => Rate::K48,
            _ => bail!("unknown sample rate {s}; use 32k, 40k or 48k"),
        })
    }
}

impl std::fmt::Display for Rate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

impl Config {
    /// The repo's config for `version` at `rate`: `v1/{rate}.json` for v1 and for 40k
    /// (there is no v2 40k file), `v2/{rate}.json` otherwise.
    pub fn default_for(version: Version, rate: Rate) -> Self {
        let text = match (version, rate) {
            (Version::V1, Rate::K32) => include_str!("../../../configs/v1/32k.json"),
            (_, Rate::K40) => include_str!("../../../configs/v1/40k.json"),
            (Version::V1, Rate::K48) => include_str!("../../../configs/v1/48k.json"),
            (Version::V2, Rate::K32) => include_str!("../../../configs/v2/32k.json"),
            (Version::V2, Rate::K48) => include_str!("../../../configs/v2/48k.json"),
        };
        serde_json::from_str(text).expect("the repo's training configs parse")
    }

    /// Reads an experiment's `config.json`.
    pub fn read(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
    }

    /// Writes `config.json` as the WebUI does (sorted keys, 4-space indent).
    pub fn write(&self, path: &Path) -> Result<()> {
        // serde_json::Value sorts object keys (no preserve_order feature).
        let value = serde_json::to_value(self)?;
        let mut out = Vec::new();
        let mut ser = serde_json::Serializer::with_formatter(&mut out, serde_json::ser::PrettyFormatter::with_indent(b"    "));
        value.serialize(&mut ser)?;
        out.push(b'\n');
        fs::write(path, out).with_context(|| format!("writing {}", path.display()))
    }

    /// Spectrogram bins: `filter_length / 2 + 1`.
    pub fn spec_channels(&self) -> usize {
        self.data.filter_length / 2 + 1
    }

    /// Synthesiser output samples per frame: the product of the upsample rates.
    pub fn upsample_factor(&self) -> usize {
        self.model.upsample_rates.iter().product()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repo_configs_are_consistent() {
        for v in [Version::V1, Version::V2] {
            for r in [Rate::K32, Rate::K40, Rate::K48] {
                let c = Config::default_for(v, r);
                assert_eq!(c.data.sampling_rate, r.hz());
                assert_eq!(c.upsample_factor(), c.data.hop_length, "{v} {r}");
                assert_eq!(c.train.segment_size % c.data.hop_length, 0);
            }
        }
    }
}
