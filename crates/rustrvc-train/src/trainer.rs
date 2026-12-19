//! `train/train.py`: the GAN loop. Each step trains the discriminator on real and
//! detached generated audio, then the generator on the adversarial, feature-matching,
//! mel (×45) and KL losses; AdamW (β 0.8/0.99, ε 1e-9, weight decay 0.01, PyTorch's
//! default) for both, the learning rate decaying per epoch. Checkpoints are
//! `G_<step>.pth`/`D_<step>.pth` in PyTorch's format (plus the optimizer moments in
//! `*.optim`), and the trained voice an RVC small model.
//!
//! Training runs in f32 (the WebUI's fp16 autocast is not ported).

use std::{
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use burn::{
    optim::{AdamWConfig, GradientsParams},
    prelude::*,
};
use rustrvc_core::{
    catalog::Version,
    noise::{self, Rng, Stream},
};

use crate::{
    config::{Config, Rate},
    data::{BucketSampler, Dataset, collate},
    experiment::Experiment,
    export, filelist,
    model::{
        Synthesizer, TrainNoise,
        discriminator::MultiPeriodDiscriminator,
        loss,
        mel::{MelLoss, StftSpec},
        slice_segments,
        weights::{self, StateDict},
    },
    pth::{self, Precision, Value},
};

/// `train.py`'s command-line options (`-te`, `-se`, `-bs`, `-pg`, `-pd`, `-l`, `-sw`).
#[derive(Debug, Clone)]
pub struct Options {
    pub version: Version,
    pub rate: Rate,
    pub f0: bool,
    /// Train up to this epoch (`total_epoch`).
    pub epochs: usize,
    /// Checkpoint every this many epochs (`save_every_epoch`).
    pub save_every: usize,
    pub batch_size: usize,
    pub pretrained_g: Option<PathBuf>,
    pub pretrained_d: Option<PathBuf>,
    /// Keep one checkpoint pair (`G_2333333.pth`) instead of one per save (`if_latest`).
    pub latest_only: bool,
    /// Also write a small model at every save (`save_every_weights`).
    pub save_weights: bool,
    pub seed: u64,
}

/// Progress the trainer reports.
#[derive(Debug, Clone)]
pub enum Event {
    Resumed {
        epoch: usize,
        step: usize,
    },
    Pretrained {
        what: &'static str,
        missing: usize,
        unused: usize,
    },
    /// Every `log_interval` steps.
    Log {
        epoch: usize,
        step: usize,
        batch: usize,
        batches: usize,
        lr: f64,
        losses: Losses,
    },
    Epoch {
        epoch: usize,
        seconds: f64,
    },
    Saved {
        path: PathBuf,
    },
    Finished {
        voice: PathBuf,
    },
}

/// One step's losses.
#[derive(Debug, Clone, Copy, Default)]
pub struct Losses {
    pub discriminator: f64,
    pub generator: f64,
    pub fm: f64,
    pub mel: f64,
    pub kl: f64,
}

/// Seeds of a parameter's id: the generator's and the discriminator's never collide.
const G_SALT: u64 = 0x4721;
const D_SALT: u64 = 0xD15C;

/// `latest_checkpoint_path(dir, "G_*.pth")`: the file whose name's digits are largest.
pub fn latest_checkpoint(dir: &Path, prefix: &str) -> Option<PathBuf> {
    let digits = |p: &Path| -> Option<u64> {
        let name = p.file_name()?.to_str()?;
        let rest = name.strip_prefix(prefix)?.strip_suffix(".pth")?;
        name.chars().filter(char::is_ascii_digit).collect::<String>().parse().ok().filter(|_| rest.chars().all(|c| c.is_ascii_digit()))
    };
    std::fs::read_dir(dir).ok()?.filter_map(|e| e.ok().map(|e| e.path())).filter_map(|p| digits(&p).map(|d| (d, p))).max().map(|(_, p)| p)
}

/// `utils.save_checkpoint`: `{"model", "iteration", "optimizer", "learning_rate"}`. The
/// optimizer entry is PyTorch's layout with no state, so the WebUI can resume from it
/// (with fresh moments); this trainer keeps the moments beside it in `<name>.optim`.
fn save_checkpoint(path: &Path, sd: &StateDict, epoch: usize, cfg: &Config) -> Result<()> {
    let group = Value::Dict(vec![
        ("lr".into(), Value::Float(cfg.train.learning_rate)),
        ("betas".into(), Value::Tuple(cfg.train.betas.iter().map(|&b| Value::Float(b)).collect())),
        ("eps".into(), Value::Float(cfg.train.eps)),
        ("weight_decay".into(), Value::Float(0.01)),
        ("amsgrad".into(), Value::Bool(false)),
        ("foreach".into(), Value::None),
        ("maximize".into(), Value::Bool(false)),
        ("capturable".into(), Value::Bool(false)),
        ("differentiable".into(), Value::Bool(false)),
        ("fused".into(), Value::None),
        ("initial_lr".into(), Value::Float(cfg.train.learning_rate)),
        ("params".into(), Value::List((0..sd.len() as i64).map(Value::Int).collect())),
    ]);
    let optimizer = Value::Dict(vec![("state".into(), Value::Dict(Vec::new())), ("param_groups".into(), Value::List(vec![group]))]);
    let root = Value::Dict(vec![
        ("model".into(), Value::state_dict(sd, Precision::F32)),
        ("iteration".into(), Value::Int(epoch as i64)),
        ("optimizer".into(), optimizer),
        ("learning_rate".into(), Value::Float(cfg.train.learning_rate)),
    ]);
    pth::save(path, &root)
}

/// `iteration` of a checkpoint (the epoch it was saved after).
fn checkpoint_epoch(path: &Path) -> Result<usize> {
    let v: i64 =
        pytorch_reader::PytorchReader::load_config(path, Some("iteration")).with_context(|| format!("reading {}", path.display()))?;
    Ok(v.max(1) as usize)
}

fn optim_path(checkpoint: &Path) -> PathBuf {
    checkpoint.with_extension("optim")
}

/// Trains the experiment's voice on `device` (an autodiff device).
pub fn train(exp: &Experiment, opts: &Options, device: &Device, events: &mut dyn FnMut(Event)) -> Result<PathBuf> {
    let cfg = Config::read(&exp.config()).context("the experiment has no config.json; write the file list first")?;
    let entries = filelist::read(&exp.filelist(), opts.f0).context("the experiment has no filelist.txt; write the file list first")?;
    let dim = opts.version.feature_dim();
    let ds = Dataset::new(entries, &cfg, dim)?;
    let sampler = BucketSampler::for_dataset(&ds, opts.batch_size);
    ensure!(!sampler.is_empty(), "no clip falls in the trainer's length range; the clips are too short or too long");
    device.seed(cfg.train.seed);

    let mut net_g = weights::stable_ids(Synthesizer::new(&cfg, opts.version, opts.f0, device), G_SALT);
    let mut net_d = weights::stable_ids(MultiPeriodDiscriminator::new(opts.version == Version::V2, device), D_SALT);
    let adam = AdamWConfig::new()
        .with_beta_1(cfg.train.betas[0] as f32)
        .with_beta_2(cfg.train.betas[1] as f32)
        .with_epsilon(cfg.train.eps as f32)
        .with_weight_decay(0.01);
    let mut optim_g = adam.init();
    let mut optim_d = adam.init();

    // Resume from the newest checkpoints, else start from the pretrained networks.
    let mut epoch_start = 1;
    match (latest_checkpoint(&exp.dir, "G_"), latest_checkpoint(&exp.dir, "D_")) {
        (Some(g), Some(d)) => {
            (net_d, _) = weights::load(net_d, &pth::read_state_dict(&d, "model")?)?;
            (net_g, _) = weights::load(net_g, &pth::read_state_dict(&g, "model")?)?;
            if optim_path(&d).is_file() && optim_path(&g).is_file() {
                optim_d = optim_d.load(optim_path(&d)).with_context(|| format!("reading {}", optim_path(&d).display()))?;
                optim_g = optim_g.load(optim_path(&g)).with_context(|| format!("reading {}", optim_path(&g).display()))?;
            }
            epoch_start = checkpoint_epoch(&g)?;
        }
        _ => {
            if let Some(p) = &opts.pretrained_g {
                let (n, r) = weights::load(net_g, &pth::read_state_dict(p, "model")?)?;
                net_g = n;
                events(Event::Pretrained { what: "generator", missing: r.missing.len(), unused: r.unused.len() });
            }
            if let Some(p) = &opts.pretrained_d {
                let (n, r) = weights::load(net_d, &pth::read_state_dict(p, "model")?)?;
                net_d = n;
                events(Event::Pretrained { what: "discriminator", missing: r.missing.len(), unused: r.unused.len() });
            }
        }
    }
    let batches_per_epoch = sampler.len();
    let mut step = (epoch_start - 1) * batches_per_epoch;
    if epoch_start > 1 {
        events(Event::Resumed { epoch: epoch_start, step });
    }

    let d = &cfg.data;
    let stft = StftSpec { n_fft: d.filter_length, hop: d.hop_length, win: d.win_length };
    let mel = MelLoss::new(stft, d.sampling_rate, d.n_mel_channels, d.mel_fmin, d.mel_fmax, device);
    let seg = net_g.segment_frames();
    let hop = d.hop_length;
    let name = exp.name();
    let voice_path = exp.dir.join("weights").join(format!("{name}.pth"));
    let mut rng = Rng::new(opts.seed);

    for epoch in epoch_start..=opts.epochs.max(epoch_start) {
        let started = Instant::now();
        let lr = cfg.train.learning_rate * cfg.train.lr_decay.powi(epoch as i32 - 1);
        for (bi, ids) in sampler.batches(epoch as u64, opts.seed).into_iter().enumerate() {
            let items = ids.iter().map(|&i| ds.load(i)).collect::<Result<Vec<_>>>()?;
            let batch = collate(items, dim, hop, device);
            let b = batch.lengths.len();
            let t = batch.lengths[0];
            ensure!(batch.lengths.iter().all(|&l| l >= seg), "a clip is shorter than the {seg}-frame training segment");
            let inter = net_g.inter_channels();
            let noise = TrainNoise {
                z: Tensor::<1>::from_data(
                    TensorData::new(noise::gaussian(opts.seed, step as u64, Stream::Prior, b * inter * t), [b * inter * t]),
                    device,
                )
                .reshape([b, inter, t]),
                // rand_slice_segments: int(rand * (length - segment + 1)).
                starts: batch.lengths.iter().map(|&l| rng.below(l - seg + 1)).collect(),
                sine: noise::gaussian(opts.seed, step as u64, Stream::Source, b * seg * net_g.upp()),
            };
            let out = net_g.forward(&batch, &noise);
            let y_mel = slice_segments(mel.spec_to_mel(batch.spec.clone()), &out.starts, seg);
            let y_hat_mel = mel.mel(out.y_hat.clone());
            let starts_wave: Vec<usize> = out.starts.iter().map(|s| s * hop).collect();
            let wave = slice_segments(batch.wave.clone(), &starts_wave, seg * hop);

            // Discriminator.
            let dout = net_d.forward(wave.clone(), out.y_hat.clone().detach());
            let (loss_disc, _, _) = loss::discriminator(&dout.real, &dout.fake);
            let grads = GradientsParams::from_grads(loss_disc.backward(), &net_d);
            net_d = optim_d.step(lr, net_d, grads);

            // Generator.
            let dout = net_d.forward(wave, out.y_hat);
            let loss_mel = loss::l1(y_mel, y_hat_mel) * cfg.train.c_mel;
            let loss_kl = loss::kl(out.z_p, out.logs_q, out.m_p, out.logs_p, out.mask) * cfg.train.c_kl;
            let loss_fm = loss::feature(&dout.fmap_real, &dout.fmap_fake);
            let (loss_gen, _) = loss::generator(&dout.fake);
            let total = loss_gen.clone() + loss_fm.clone() + loss_mel.clone() + loss_kl.clone();
            let grads = GradientsParams::from_grads(total.backward(), &net_g);
            net_g = optim_g.step(lr, net_g, grads);

            if step.is_multiple_of(cfg.train.log_interval.max(1)) {
                let v = |t: Tensor<1>| t.into_scalar::<f32>() as f64;
                let losses =
                    Losses { discriminator: v(loss_disc), generator: v(loss_gen), fm: v(loss_fm), mel: v(loss_mel), kl: v(loss_kl) };
                events(Event::Log { epoch, step, batch: bi, batches: batches_per_epoch, lr, losses });
            }
            step += 1;
        }
        events(Event::Epoch { epoch, seconds: started.elapsed().as_secs_f64() });

        if epoch.is_multiple_of(opts.save_every.max(1)) {
            let tag = if opts.latest_only { 2_333_333 } else { step };
            let sd_g = weights::state_dict(&net_g);
            for (prefix, sd, optim) in [("G", &sd_g, &optim_g), ("D", &weights::state_dict(&net_d), &optim_d)] {
                let path = exp.dir.join(format!("{prefix}_{tag}.pth"));
                save_checkpoint(&path, sd, epoch, &cfg)?;
                optim.save(optim_path(&path)).with_context(|| format!("writing {}", optim_path(&path).display()))?;
                events(Event::Saved { path });
            }
            if opts.save_weights {
                let path = exp.dir.join("weights").join(format!("{name}_e{epoch}_s{step}.pth"));
                export::save_small_model(&path, &sd_g, &cfg, opts.rate, opts.f0, opts.version, epoch)?;
                events(Event::Saved { path });
            }
        }
        if epoch >= opts.epochs {
            export::save_small_model(&voice_path, &weights::state_dict(&net_g), &cfg, opts.rate, opts.f0, opts.version, epoch)?;
            events(Event::Finished { voice: voice_path.clone() });
            break;
        }
    }
    Ok(voice_path)
}
