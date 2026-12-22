//! The trainer end to end on the CPU with a tiny synthesiser: a made-up experiment
//! (clips, features, pitch), two epochs, checkpoints in PyTorch's format, the small
//! model, and resuming from the checkpoints.

use std::path::{Path, PathBuf};

use burn::tensor::Device;
use rustrvc_core::{
    catalog::Version,
    encode::{self, OutputFormat},
};
use rustrvc_train::{
    config::{Config, Rate},
    experiment::Experiment,
    filelist::{self, Entry},
    npy, pth,
    trainer::{self, Event, Options},
};

/// v1 40k's config shrunk: 16 channels, one attention layer, hop 32.
fn tiny_config() -> Config {
    let mut c = Config::default_for(Version::V1, Rate::K40);
    c.data.filter_length = 128;
    c.data.win_length = 128;
    c.data.hop_length = 32;
    c.data.n_mel_channels = 20;
    c.train.segment_size = 8 * 32;
    c.train.log_interval = 1;
    let m = &mut c.model;
    m.inter_channels = 16;
    m.hidden_channels = 16;
    m.filter_channels = 32;
    m.n_layers = 1;
    m.upsample_rates = vec![4, 2, 2, 2];
    m.upsample_kernel_sizes = vec![8, 4, 4, 4];
    m.upsample_initial_channel = 32;
    m.resblock_kernel_sizes = vec![3];
    m.resblock_dilation_sizes = vec![vec![1, 3, 5]];
    m.gin_channels = 8;
    m.spk_embed_dim = 4;
    c
}

/// Four clips of 100 frames: a tone, its features (50 rows, repeated to 100 by the
/// loader) and its pitch.
fn experiment(dir: &Path) -> Experiment {
    let exp = Experiment::new(dir);
    let _ = std::fs::remove_dir_all(dir);
    for d in [exp.gt_wavs(), exp.features(Version::V1), exp.f0_coarse(), exp.f0_hz()] {
        std::fs::create_dir_all(d).unwrap();
    }
    let mut entries = Vec::new();
    for k in 0..4 {
        let name = format!("0_{k}");
        let hz = 150.0 + 30.0 * k as f32;
        let wav: Vec<f32> = (0..3200).map(|i| 0.3 * (std::f32::consts::TAU * hz * i as f32 / 40_000.0).sin()).collect();
        let wav_path = exp.gt_wavs().join(format!("{name}.wav"));
        encode::write_mono(&wav_path, &wav, 40_000, OutputFormat::Wav { bits: 32 }).unwrap();
        let feats: Vec<f32> = (0..50 * 256).map(|i| ((i * 7 + k) % 13) as f32 / 13.0 - 0.5).collect();
        let f = exp.features(Version::V1).join(format!("{name}.npy"));
        npy::write_f32(&f, &[50, 256], &feats).unwrap();
        let (c, h) = (exp.f0_coarse().join(format!("{name}.wav.npy")), exp.f0_hz().join(format!("{name}.wav.npy")));
        npy::write_i64(&c, &[100], &[60 + k as i64; 100]).unwrap();
        npy::write_f32(&h, &[100], &[hz; 100]).unwrap();
        entries.push(Entry { wav: wav_path, features: f, pitch: Some((c, h)), speaker: 1 });
    }
    filelist::write(&exp.filelist(), &entries).unwrap();
    tiny_config().write(&exp.config()).unwrap();
    exp
}

fn options() -> Options {
    Options {
        version: Version::V1,
        rate: Rate::K40,
        f0: true,
        epochs: 2,
        save_every: 1,
        batch_size: 2,
        pretrained_g: None,
        pretrained_d: None,
        latest_only: false,
        save_weights: false,
        seed: 7,
    }
}

fn run(exp: &Experiment, opts: &Options) -> (PathBuf, Vec<Event>) {
    let device = test_device().autodiff();
    let mut events = Vec::new();
    let voice = trainer::train(exp, opts, &device, &mut |e| events.push(e)).unwrap();
    (voice, events)
}

#[test]
fn trains_saves_and_resumes() {
    let dir = std::env::temp_dir().join(format!("rustrvc-train-{}", std::process::id()));
    let exp = experiment(&dir);
    let (voice, events) = run(&exp, &options());

    // Two buckets' worth: four clips in batches of two, two epochs.
    let logs: Vec<_> = events.iter().filter_map(|e| if let Event::Log { losses, .. } = e { Some(*losses) } else { None }).collect();
    assert_eq!(logs.len(), 4);
    assert!(logs.iter().all(|l| [l.discriminator, l.generator, l.fm, l.mel, l.kl].iter().all(|v| v.is_finite())));
    for name in ["G_2.pth", "D_2.pth", "G_4.pth", "D_4.pth", "G_4.optim", "D_4.optim"] {
        assert!(exp.dir.join(name).is_file(), "{name} missing");
    }

    // The checkpoint holds the generator under "model", the small model its f16 weights
    // without the posterior encoder.
    let g = pth::read_state_dict(&exp.dir.join("G_4.pth"), "model").unwrap();
    assert!(
        g.contains_key("enc_q.pre.weight") && g.contains_key("flow.flows.6.post.bias") && g.contains_key("dec.m_source.l_linear.weight")
    );
    let small = pth::read_state_dict(&voice, "weight").unwrap();
    assert_eq!(small.len(), g.keys().filter(|k| !k.contains("enc_q")).count());
    let (a, b) = (&g["dec.conv_post.weight"].data, &small["dec.conv_post.weight"].data);
    assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() <= x.abs() * 1e-3 + 1e-6), "the small model holds the trained weights");

    // Resuming: the newest checkpoint is epoch 2, which the WebUI's trainer re-runs.
    let (_, events) = run(&exp, &Options { epochs: 3, ..options() });
    assert!(events.iter().any(|e| matches!(e, Event::Resumed { epoch: 2, step: 2 })), "{events:?}");
    assert!(exp.dir.join("G_6.pth").is_file());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn latest_checkpoint_reads_the_digits() {
    let dir = std::env::temp_dir().join(format!("rustrvc-ckpt-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for n in ["G_9.pth", "G_100.pth", "G_2333333.pth", "D_5.pth", "G_x.pth"] {
        std::fs::write(dir.join(n), b"").unwrap();
    }
    assert_eq!(trainer::latest_checkpoint(&dir, "G_").unwrap().file_name().unwrap(), "G_2333333.pth");
    assert_eq!(trainer::latest_checkpoint(&dir, "D_").unwrap().file_name().unwrap(), "D_5.pth");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `RUSTRVC_TEST_DEVICE` (`cpu` by default; `wgpu` with `--features wgpu`), so the same
/// checks run on a GPU backend.
fn test_device() -> Device {
    rustrvc_train::device(&std::env::var("RUSTRVC_TEST_DEVICE").unwrap_or_else(|_| "cpu".into())).unwrap()
}
