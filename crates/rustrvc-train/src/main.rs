//! `rustrvc-train`: RVC training from the command line, step by step as the WebUI's
//! training tab runs it: `preprocess`, `extract`, `filelist`, `train`, `index`, and
//! `export` for a small model from any checkpoint. Progress goes to
//! stderr; `--json` prints one JSON document to stdout; failures exit non-zero.

use std::{
    path::{Path, PathBuf},
    process::ExitCode,
    time::Instant,
};

use anyhow::{Context, Result, bail};
use burn::tensor::Device;
use clap::{Args, Parser, Subcommand};
use rustrvc_core::{
    catalog::{self, Version},
    engine::{self, EngineConfig, Extractor},
};
use rustrvc_train::{
    config::{Config, Rate},
    experiment::Experiment,
    export, extract, filelist, preprocess, retrieval,
    trainer::{self, Event},
};
use serde_json::json;
use yojin::runtime::Backend;

#[derive(Parser)]
#[command(name = "rustrvc-train", version, about = "Train RVC voices in Rust")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
    /// Print one JSON document to stdout.
    #[arg(long, global = true)]
    json: bool,
}

#[derive(Subcommand)]
enum Cmd {
    /// Cut a folder of recordings into training clips (`train/preprocess.py`).
    Preprocess(PreprocessArgs),
    /// Pitch and HuBERT features of every clip (`extract_f0.py`, `extract_hubert_feature.py`).
    Extract(ExtractArgs),
    /// Write the file list and config.json for training (`webui.py` `run_train_model`).
    Filelist(FilelistArgs),
    /// Train the retrieval index from the features (`train/train_index.py`).
    Index(IndexArgs),
    /// Train the voice (`train/train.py`); resumes from the newest G_/D_ checkpoints.
    Train(Box<TrainArgs>),
    /// Write an RVC small model from a G_*.pth checkpoint (`extract_small_model`).
    Export(ExportArgs),
}

#[derive(Args)]
struct ExpArgs {
    /// The experiment folder (the WebUI's `logs/<name>`).
    #[arg(long)]
    exp: PathBuf,
}

#[derive(Args)]
struct PreprocessArgs {
    #[command(flatten)]
    exp: ExpArgs,
    /// Folder of recordings.
    #[arg(long)]
    input: PathBuf,
    /// Training rate: 32k, 40k or 48k.
    #[arg(long)]
    sr: Rate,
    /// Clip length in seconds.
    #[arg(long, default_value_t = 3.7)]
    per: f64,
    /// Threads; 0 = every logical core.
    #[arg(long, default_value_t = 0)]
    threads: usize,
}

#[derive(Args)]
struct ExtractArgs {
    #[command(flatten)]
    exp: ExpArgs,
    /// HuBERT features: v1 (256) or v2 (768).
    #[arg(long)]
    version: Version,
    /// Skip pitch (voices that do not follow pitch).
    #[arg(long)]
    no_f0: bool,
    /// directml, webgpu or cpu.
    #[arg(long, default_value = "cpu")]
    backend: String,
    #[arg(long, default_value_t = 0)]
    adapter: u32,
    /// CPU threads for ONNX Runtime; 0 = every logical core.
    #[arg(long, default_value_t = 0)]
    threads: usize,
}

#[derive(Args)]
struct FilelistArgs {
    #[command(flatten)]
    exp: ExpArgs,
    #[arg(long)]
    sr: Rate,
    #[arg(long)]
    version: Version,
    #[arg(long)]
    no_f0: bool,
    /// Speaker id the clips train (0–108).
    #[arg(long, default_value_t = 0)]
    speaker: i64,
    /// Seed of the list's shuffle.
    #[arg(long, default_value_t = 0)]
    seed: u64,
}

#[derive(Args)]
struct IndexArgs {
    #[command(flatten)]
    exp: ExpArgs,
    #[arg(long)]
    version: Version,
    #[arg(long, default_value_t = 0)]
    threads: usize,
    #[arg(long, default_value_t = 0)]
    seed: u64,
}

#[derive(Args)]
struct TrainArgs {
    #[command(flatten)]
    exp: ExpArgs,
    #[arg(long)]
    sr: Rate,
    #[arg(long)]
    version: Version,
    #[arg(long)]
    no_f0: bool,
    /// Train up to this epoch.
    #[arg(long, default_value_t = 20)]
    epochs: usize,
    /// Save checkpoints every this many epochs.
    #[arg(long, default_value_t = 5)]
    save_every: usize,
    #[arg(long, default_value_t = 4)]
    batch_size: usize,
    /// Pretrained generator (f0G40k.pth etc.).
    #[arg(long)]
    pretrained_g: Option<PathBuf>,
    /// Pretrained discriminator (f0D40k.pth etc.).
    #[arg(long)]
    pretrained_d: Option<PathBuf>,
    /// Keep only the newest checkpoint pair.
    #[arg(long)]
    latest_only: bool,
    /// Write a small model at every save too.
    #[arg(long)]
    save_weights: bool,
    /// cpu, cuda[:N] (with the cuda feature) or wgpu[:N] (with the wgpu feature).
    #[arg(long, default_value = "cpu")]
    device: String,
    #[arg(long, default_value_t = 0)]
    seed: u64,
}

#[derive(Args)]
struct ExportArgs {
    #[command(flatten)]
    exp: ExpArgs,
    /// The G_*.pth checkpoint.
    #[arg(long)]
    checkpoint: PathBuf,
    /// Output .pth.
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    sr: Rate,
    #[arg(long)]
    version: Version,
    #[arg(long)]
    no_f0: bool,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let json = cli.json;
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            if json {
                println!("{}", json!({ "ok": false, "error": format!("{e:#}") }));
            }
            eprintln!("rustrvc-train: error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

fn threads(n: usize) -> usize {
    if n > 0 { n } else { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) }
}

fn run(cli: Cli) -> Result<()> {
    let json = cli.json;
    match cli.cmd {
        Cmd::Preprocess(a) => run_preprocess(&a, json),
        Cmd::Extract(a) => run_extract(&a, json),
        Cmd::Filelist(a) => run_filelist(&a, json),
        Cmd::Index(a) => run_index(&a, json),
        Cmd::Train(a) => run_train(&a, json),
        Cmd::Export(a) => run_export(&a, json),
    }
}

fn run_preprocess(a: &PreprocessArgs, json: bool) -> Result<()> {
    let exp = Experiment::new(&a.exp.exp);
    let settings = preprocess::Settings { per: a.per, ..preprocess::Settings::new(a.sr.hz()) };
    let t = Instant::now();
    let reports = preprocess::run(&a.input, &exp, &settings, threads(a.threads))?;
    let (clips, skipped) = reports.iter().fold((0, 0), |(c, s), r| (c + r.written, s + r.skipped));
    let failed: Vec<_> = reports.iter().filter_map(|r| r.error.as_ref().map(|e| (r.input.display().to_string(), e.clone()))).collect();
    for (file, e) in &failed {
        eprintln!("{file}: {e}");
    }
    eprintln!("{} files, {clips} clips ({skipped} left out), {} failed, {:.1} s", reports.len(), failed.len(), t.elapsed().as_secs_f64());
    if json {
        let failed: Vec<_> = failed.iter().map(|(f, e)| json!({ "file": f, "error": e })).collect();
        println!("{}", json!({ "ok": failed.is_empty(), "files": reports.len(), "clips": clips, "skipped": skipped, "failed": failed }));
    }
    if reports.is_empty() {
        bail!("{} has no files", a.input.display());
    }
    Ok(())
}

fn run_extract(a: &ExtractArgs, json: bool) -> Result<()> {
    let exp = Experiment::new(&a.exp.exp);
    let cfg = EngineConfig { backend: a.backend.parse::<Backend>()?, adapter: a.adapter, cpu_threads: a.threads, vram_cap: None };
    let models = catalog::models_dir()?;
    let mut ex = Extractor::new(engine::open_runtime()?, &models, cfg, a.version, !a.no_f0)?;
    let t = Instant::now();
    let pitch = if a.no_f0 { None } else { Some(extract::pitch(&exp, &mut ex, &mut log("pitch"))?) };
    let feats = extract::features(&exp, &mut ex, &mut log("features"))?;
    filelist::Mute::new(&exp, a.version).extract(&mut ex)?;
    if let Some(p) = pitch {
        eprintln!("pitch: {} done, {} skipped, {} failed", p.done, p.skipped, p.failed);
    }
    eprintln!("features: {} done, {} skipped, {} failed ({:.1} s)", feats.done, feats.skipped, feats.failed, t.elapsed().as_secs_f64());
    if json {
        let counts = |c: extract::Counts| json!({ "done": c.done, "skipped": c.skipped, "failed": c.failed });
        println!(
            "{}",
            json!({ "ok": feats.failed == 0 && pitch.is_none_or(|p| p.failed == 0), "pitch": pitch.map(counts), "features": counts(feats) })
        );
    }
    Ok(())
}

fn run_filelist(a: &FilelistArgs, json: bool) -> Result<()> {
    let exp = Experiment::new(&a.exp.exp);
    if !(0..=108).contains(&a.speaker) {
        bail!("speaker id {} is outside 0–108", a.speaker);
    }
    let f0 = !a.no_f0;
    let mute = filelist::Mute::new(&exp, a.version).entry(&exp, a.sr, f0, a.speaker)?;
    let list = filelist::build(&exp, a.version, f0, a.speaker, &mute, a.seed)?;
    filelist::write(&exp.filelist(), &list)?;
    let config_path = exp.config();
    // An existing config.json is kept, as the WebUI keeps it.
    if !config_path.is_file() {
        Config::default_for(a.version, a.sr).write(&config_path)?;
    }
    eprintln!("{} entries in {}", list.len(), exp.filelist().display());
    if json {
        println!("{}", json!({ "ok": true, "entries": list.len(), "filelist": exp.filelist(), "config": config_path }));
    }
    Ok(())
}

fn run_index(a: &IndexArgs, json: bool) -> Result<()> {
    let exp = Experiment::new(&a.exp.exp);
    let t = Instant::now();
    let built = retrieval::build(&exp, a.version, threads(a.threads), a.seed)?;
    eprintln!(
        "{}: {} vectors ({} frames), {} lists ({:.1} s)",
        file_name(&built.path),
        built.vectors,
        built.frames,
        built.lists,
        t.elapsed().as_secs_f64()
    );
    if json {
        println!("{}", json!({ "ok": true, "path": built.path, "frames": built.frames, "vectors": built.vectors, "lists": built.lists }));
    }
    Ok(())
}

/// The autodiff device `name` names.
fn device(name: &str) -> Result<Device> {
    let (kind, index) = match name.split_once(':') {
        Some((k, i)) => (k, i.parse::<usize>().with_context(|| format!("device index in {name}"))?),
        None => (name, 0),
    };
    let d = match kind {
        "cpu" => Device::flex(),
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(index),
        #[cfg(feature = "wgpu")]
        "wgpu" => Device::wgpu(burn::tensor::DeviceKind::DiscreteGpu(index)),
        // A guard, so builds with either feature don't flag the arm as unreachable.
        other if matches!(other, "cuda" | "wgpu") => {
            bail!("this build has no {kind} backend; build rustrvc-train with --features {kind}")
        }
        other => bail!("unknown device {other}; use cpu, cuda or wgpu"),
    };
    let _ = index;
    Ok(d.autodiff())
}

fn run_train(a: &TrainArgs, json: bool) -> Result<()> {
    let exp = Experiment::new(&a.exp.exp);
    let opts = trainer::Options {
        version: a.version,
        rate: a.sr,
        f0: !a.no_f0,
        epochs: a.epochs,
        save_every: a.save_every,
        batch_size: a.batch_size,
        pretrained_g: a.pretrained_g.clone(),
        pretrained_d: a.pretrained_d.clone(),
        latest_only: a.latest_only,
        save_weights: a.save_weights,
        seed: a.seed,
    };
    let device = device(&a.device)?;
    let voice = trainer::train(&exp, &opts, &device, &mut |e| match e {
        Event::Resumed { epoch, step } => eprintln!("resuming at epoch {epoch} (step {step})"),
        Event::Pretrained { what, missing, unused } => {
            eprintln!("pretrained {what} loaded ({missing} parameters missing, {unused} unused)")
        }
        Event::Log { epoch, step, batch, batches, lr, losses: l } => eprintln!(
            "epoch {epoch} [{:.0}%] step {step} lr {lr:.3e}: disc {:.3} gen {:.3} fm {:.3} mel {:.3} kl {:.3}",
            100.0 * batch as f64 / batches as f64,
            l.discriminator,
            l.generator,
            l.fm,
            l.mel,
            l.kl
        ),
        Event::Epoch { epoch, seconds } => eprintln!("epoch {epoch} done in {seconds:.1} s"),
        Event::Saved { path } => eprintln!("saved {}", path.display()),
        Event::Finished { voice } => eprintln!("finished: {}", voice.display()),
    })?;
    if json {
        println!("{}", json!({ "ok": true, "voice": voice }));
    }
    Ok(())
}

fn run_export(a: &ExportArgs, json: bool) -> Result<()> {
    let exp = Experiment::new(&a.exp.exp);
    let cfg = Config::read(&exp.config())?;
    export::from_checkpoint(&a.checkpoint, &a.output, &cfg, a.sr, !a.no_f0, a.version, 0)?;
    eprintln!("wrote {}", a.output.display());
    if json {
        println!("{}", json!({ "ok": true, "output": a.output }));
    }
    Ok(())
}

/// Prints a clip's failure or skip to stderr.
fn log(stage: &'static str) -> impl FnMut(&str, &Result<bool>) {
    move |name, r| match r {
        Err(e) => eprintln!("{stage} {name}: {e:#}"),
        Ok(false) => eprintln!("{stage} {name}: no voiced frame, skipped"),
        Ok(true) => {}
    }
}

fn file_name(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}
