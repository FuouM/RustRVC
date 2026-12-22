//! RVC's small model (`train/process_ckpt.py` `savee` / `extract_small_model`): the
//! generator's weights without the posterior encoder, in f16, with the synthesiser's
//! config list, as the WebUI, `converter/convert.py voice` and other RVC tools read it.

use std::path::Path;

use anyhow::Result;
use rustrvc_core::catalog::Version;

use crate::{
    config::{Config, Rate},
    model::weights::StateDict,
    pth::{self, Precision, Value},
};

/// `savee(ckpt, sr, if_f0, name, epoch, version, hps)`'s `config` list.
fn config_list(cfg: &Config) -> Value {
    let m = &cfg.model;
    let ints = |v: &[usize]| Value::List(v.iter().map(|&x| Value::Int(x as i64)).collect());
    Value::List(vec![
        Value::Int(cfg.spec_channels() as i64),
        Value::Int(32),
        Value::Int(m.inter_channels as i64),
        Value::Int(m.hidden_channels as i64),
        Value::Int(m.filter_channels as i64),
        Value::Int(m.n_heads as i64),
        Value::Int(m.n_layers as i64),
        Value::Int(m.kernel_size as i64),
        // The JSON configs write p_dropout as the integer 0.
        if m.p_dropout.fract() == 0.0 { Value::Int(m.p_dropout as i64) } else { Value::Float(m.p_dropout) },
        Value::str(&m.resblock),
        ints(&m.resblock_kernel_sizes),
        Value::List(m.resblock_dilation_sizes.iter().map(|d| ints(d)).collect()),
        ints(&m.upsample_rates),
        Value::Int(m.upsample_initial_channel as i64),
        ints(&m.upsample_kernel_sizes),
        Value::Int(m.spk_embed_dim as i64),
        Value::Int(m.gin_channels as i64),
        Value::Int(cfg.data.sampling_rate as i64),
    ])
}

/// Writes the small model of generator weights `g` to `path`: `{"weight", "config",
/// "info": "<epoch>epoch", "sr", "f0", "version"}`.
pub fn save_small_model(path: &Path, g: &StateDict, cfg: &Config, rate: Rate, f0: bool, version: Version, epoch: usize) -> Result<()> {
    let weight: StateDict = g.iter().filter(|(k, _)| !k.contains("enc_q")).map(|(k, v)| (k.clone(), v.clone())).collect();
    let root = Value::OrderedDict(vec![
        ("weight".into(), Value::Dict(weight.iter().map(|(k, v)| (k.clone(), Value::Tensor(v.clone(), Precision::F16))).collect())),
        ("config".into(), config_list(cfg)),
        ("info".into(), Value::str(format!("{epoch}epoch"))),
        ("sr".into(), Value::str(rate.label())),
        ("f0".into(), Value::Int(f0 as i64)),
        ("version".into(), Value::str(version.label())),
    ]);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    pth::save(path, &root)
}

/// `extract_small_model`: a small model from a `G_*.pth` checkpoint.
pub fn from_checkpoint(
    checkpoint: &Path,
    out: &Path,
    cfg: &Config,
    rate: Rate,
    f0: bool,
    version: Version,
    info_epoch: usize,
) -> Result<()> {
    let g = pth::read_state_dict(checkpoint, "model")?;
    save_small_model(out, &g, cfg, rate, f0, version, info_epoch)
}
