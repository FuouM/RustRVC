//! `rustrvc-cli`: the scriptable surface of RustRVC (scripts, agents, CI). Every
//! command takes `--json` and then prints one JSON document to stdout; progress and
//! logs go to stderr; failures exit non-zero. `convert` mirrors `infer/cli.py`.

use std::{
    path::{Path, PathBuf},
    process::ExitCode,
    time::Instant,
};

use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Parser, Subcommand, ValueEnum};
use rustrvc_core::{
    audio, catalog,
    encode::{self, OutputFormat},
    engine::{self, Engine, EngineConfig, F0Method, Options, Progress},
    index::IvfFlat,
    segment::Segmenting,
};
use serde_json::json;
use yojin::runtime::Backend;

/// Input extensions `convert` picks up in a folder.
const AUDIO_EXTENSIONS: [&str; 9] = ["wav", "flac", "mp3", "m4a", "ogg", "aac", "aiff", "aif", "opus"];

#[derive(Parser)]
#[command(name = "rustrvc-cli", version, about = "RVC voice conversion in Rust")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
    /// Print one JSON document to stdout.
    #[arg(long, global = true)]
    json: bool,
}

#[derive(Subcommand)]
enum Cmd {
    /// Convert a file or a folder of files with a voice.
    Convert(Box<ConvertArgs>),
    /// List the converted voices in the models folder.
    Voices,
    /// Show a voice's speakers (`infer/cli.py --list-speakers`).
    Speakers { voice: String },
    /// Read a faiss index and report its shape.
    IndexInfo { path: PathBuf },
    /// ONNX Runtime's devices per execution provider.
    Devices,
    /// The models folder this build reads.
    ModelsDir,
}

#[derive(Clone, Copy, ValueEnum)]
enum Segment {
    /// Cut every 30 s (cards with 4 GB or less).
    Small,
    /// Cut every 38 s (RVC's fp32 setting).
    Medium,
    /// Cut every 60 s (RVC's fp16 6 GB setting).
    Large,
}

#[derive(Args)]
struct ConvertArgs {
    /// Voice: its folder name under <models>/voices, or a path to the folder.
    #[arg(long)]
    voice: String,
    /// Input audio file or folder.
    #[arg(long)]
    input: PathBuf,
    /// Output file or folder.
    #[arg(long)]
    output: PathBuf,
    /// Speaker id; default: the voice's lowest named speaker, else 0.
    #[arg(long)]
    speaker_id: Option<i64>,
    /// Pitch shift in semitones.
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    pitch: f64,
    #[arg(long, default_value = "rmvpe")]
    f0_method: String,
    /// An index to use instead of the voice's own.
    #[arg(long)]
    index: Option<PathBuf>,
    #[arg(long, default_value_t = 0.75)]
    index_rate: f32,
    /// Output sample rate; 0 keeps the voice's.
    #[arg(long, default_value_t = 0)]
    resample_sr: u32,
    #[arg(long, default_value_t = 1.0)]
    rms_mix_rate: f32,
    #[arg(long, default_value_t = 0.33)]
    protect: f32,
    /// wav, wav24, wav32f, flac, flac24, mp3, mp3-<kbps>; default from the output name, else wav.
    #[arg(long)]
    format: Option<String>,
    #[arg(long, value_enum, default_value_t = Segment::Medium)]
    segment: Segment,
    /// Seed of the synthesiser's noise.
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// directml, webgpu or cpu.
    #[arg(long, default_value = "cpu")]
    backend: String,
    #[arg(long, default_value_t = 0)]
    adapter: u32,
    /// CPU threads; 0 = every logical core.
    #[arg(long, default_value_t = 0)]
    threads: usize,
    /// GPU: VRAM limit in GB (Windows).
    #[arg(long)]
    vram_limit_gb: Option<f64>,
    /// Scan input subfolders.
    #[arg(long)]
    recursive: bool,
    #[arg(long)]
    overwrite: bool,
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
            eprintln!("rustrvc-cli: error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.cmd {
        Cmd::Convert(args) => convert(*args, cli.json),
        Cmd::Voices => voices(cli.json),
        Cmd::Speakers { voice } => speakers(&voice, cli.json),
        Cmd::IndexInfo { path } => index_info(&path, cli.json),
        Cmd::Devices => devices(cli.json),
        Cmd::ModelsDir => {
            let dir = catalog::models_dir()?;
            if cli.json {
                println!("{}", json!({ "ok": true, "modelsDir": dir }));
            } else {
                println!("{}", dir.display());
            }
            Ok(())
        }
    }
}

fn voices(as_json: bool) -> Result<()> {
    let models = catalog::models_dir()?;
    let list = catalog::voices(&models);
    if as_json {
        let items: Vec<_> = list
            .iter()
            .map(|(dir, v)| match v {
                Ok(v) => json!({
                    "dir": dir, "name": v.name, "version": engine::version_label(v.version), "f0": v.f0,
                    "sampleRate": v.sample_rate, "speakers": v.speakers, "speakerInfo": v.speaker_info, "index": v.index,
                }),
                Err(e) => json!({ "dir": dir, "error": format!("{e:#}") }),
            })
            .collect();
        println!("{}", json!({ "ok": true, "modelsDir": models, "voices": items }));
        return Ok(());
    }
    if list.is_empty() {
        println!("No voices in {}; convert one with converter/convert.py voice MODEL.pth", models.join("voices").display());
    }
    for (dir, v) in list {
        match v {
            Ok(v) => println!(
                "{}\t{} {}\t{} Hz\t{}",
                v.name,
                engine::version_label(v.version),
                if v.f0 { "pitch" } else { "no pitch" },
                v.sample_rate,
                v.index.as_deref().unwrap_or("no index")
            ),
            Err(e) => println!("{}\terror: {e:#}", dir.display()),
        }
    }
    Ok(())
}

fn speakers(name: &str, as_json: bool) -> Result<()> {
    let v = catalog::find_voice(&catalog::models_dir()?, name)?;
    if as_json {
        println!("{}", json!({ "ok": true, "speakers": v.speakers, "speakerInfo": v.speaker_info }));
    } else if v.speaker_info.is_empty() {
        println!("0-{}", v.speakers - 1);
    } else {
        for s in &v.speaker_info {
            println!("{}\t{}", s.id, s.name);
        }
    }
    Ok(())
}

fn index_info(path: &Path, as_json: bool) -> Result<()> {
    let idx = IvfFlat::read(path)?;
    if as_json {
        println!("{}", json!({ "ok": true, "dim": idx.dim, "vectors": idx.len(), "lists": idx.nlist(), "nprobe": idx.nprobe }));
    } else {
        println!("IVF-Flat: {} vectors of {} values, {} lists, nprobe {}", idx.len(), idx.dim, idx.nlist(), idx.nprobe);
    }
    Ok(())
}

fn devices(as_json: bool) -> Result<()> {
    let rt = yojin::runtime::Runtime::new(&engine::runtime_dir()?)?;
    let devices = rt.devices();
    if as_json {
        println!("{}", json!({ "ok": true, "devices": devices }));
    } else {
        for d in devices {
            println!("{}\t{}\t{}\t{}", d.ep, d.kind, d.vendor, d.device_id);
        }
    }
    Ok(())
}

/// (input, output, format) per file, as `collect_jobs` in `infer/cli.py`.
fn collect_jobs(input: &Path, output: &Path, format: Option<&str>, recursive: bool) -> Result<Vec<(PathBuf, PathBuf, OutputFormat)>> {
    ensure!(input.exists(), "input not found: {}", input.display());
    let parse = |s: &str| s.parse::<OutputFormat>();
    if input.is_file() {
        let suffix = output.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
        let fmt = match (format, &suffix) {
            (Some(f), _) => parse(f)?,
            (None, Some(s)) => parse(s).with_context(|| format!("unsupported output suffix .{s}"))?,
            (None, None) => OutputFormat::default(),
        };
        let out = if suffix.is_some() {
            output.with_extension(fmt.extension())
        } else {
            output.join(format!("{}.{}", stem(input), fmt.extension()))
        };
        return Ok(vec![(input.to_path_buf(), out, fmt)]);
    }
    let fmt = format.map(parse).transpose()?.unwrap_or_default();
    let mut files = Vec::new();
    walk(input, recursive, &mut files)?;
    files.sort();
    let jobs: Vec<_> = files
        .into_iter()
        .map(|p| {
            let rel_parent = if recursive { p.strip_prefix(input).ok().and_then(Path::parent).map(Path::to_path_buf) } else { None };
            let dir = rel_parent.map_or_else(|| output.to_path_buf(), |r| output.join(r));
            let out = dir.join(format!("{}.{}", stem(&p), fmt.extension()));
            (p, out, fmt)
        })
        .collect();
    ensure!(!jobs.is_empty(), "no supported audio files in {}", input.display());
    Ok(jobs)
}

fn stem(p: &Path) -> String {
    p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "output".into())
}

fn walk(dir: &Path, recursive: bool, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let path = entry?.path();
        if path.is_dir() {
            if recursive {
                walk(&path, recursive, out)?;
            }
        } else if path.extension().and_then(|e| e.to_str()).is_some_and(|e| AUDIO_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str())) {
            out.push(path);
        }
    }
    Ok(())
}

fn convert(args: ConvertArgs, as_json: bool) -> Result<()> {
    let models = catalog::models_dir()?;
    let voice = catalog::find_voice(&models, &args.voice)?;
    let opts = Options {
        pitch: args.pitch,
        f0_method: args.f0_method.parse::<F0Method>()?,
        index_rate: args.index_rate,
        protect: args.protect,
        rms_mix_rate: args.rms_mix_rate,
        resample_rate: args.resample_sr,
        speaker: args.speaker_id,
        segmenting: match args.segment {
            Segment::Small => Segmenting::SMALL,
            Segment::Medium => Segmenting::MEDIUM,
            Segment::Large => Segmenting::LARGE,
        },
        seed: args.seed,
    };
    opts.validate()?;
    if args.resample_sr != 0 && args.resample_sr < 16_000 {
        bail!("--resample-sr must be 0 or at least 16000");
    }
    let jobs = collect_jobs(&args.input, &args.output, args.format.as_deref(), args.recursive)?;
    if !args.overwrite
        && let Some((_, out, _)) = jobs.iter().find(|(_, o, _)| o.exists())
    {
        bail!("output already exists; use --overwrite: {}", out.display());
    }
    let cfg = EngineConfig {
        backend: args.backend.parse::<Backend>()?,
        adapter: args.adapter,
        cpu_threads: args.threads,
        vram_cap: args.vram_limit_gb.map(|g| (g * 1024.0 * 1024.0 * 1024.0) as u64),
    };
    let mut engine = Engine::new(&engine::runtime_dir()?, &models, cfg)?;
    let guard = engine.guard()?;
    let t = Instant::now();
    engine.load(&voice, args.index.as_deref(), &guard)?;
    eprintln!(
        "{}: {} on {} (loaded in {:.1} s)",
        voice.name,
        engine::version_label(voice.version),
        engine.config().backend,
        t.elapsed().as_secs_f64()
    );
    let mut results = Vec::new();
    let mut failed = 0;
    for (input, output, fmt) in &jobs {
        let started = Instant::now();
        let outcome = (|| -> Result<_> {
            let audio = audio::load_input(input)?;
            let out = engine.convert(&audio, &opts, &guard, &mut |p| {
                if let Progress::Piece { done, total } = p
                    && total > 1
                {
                    eprintln!("  {}: piece {done}/{total}", input.display());
                }
            })?;
            if let Some(dir) = output.parent() {
                std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
            }
            encode::write_mono(output, &out.audio, out.sample_rate, *fmt)?;
            Ok(out)
        })();
        match outcome {
            Ok(out) => {
                eprintln!(
                    "{} -> {} ({:.1} s: features {:.1} s, pitch {:.1} s, synthesis {:.1} s)",
                    input.display(),
                    output.display(),
                    started.elapsed().as_secs_f64(),
                    out.timings.features,
                    out.timings.pitch,
                    out.timings.synthesis
                );
                results.push(json!({
                    "input": input, "output": output, "sampleRate": out.sample_rate, "index": out.index_used, "timings": out.timings,
                }));
            }
            Err(e) => {
                failed += 1;
                eprintln!("{}: failed: {e:#}", input.display());
                results.push(json!({ "input": input, "error": format!("{e:#}") }));
            }
        }
    }
    if as_json {
        println!("{}", json!({ "ok": failed == 0, "voice": voice.name, "results": results }));
    }
    ensure!(failed == 0, "{failed} of {} files failed", jobs.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jobs_follow_infer_cli() {
        let dir = std::env::temp_dir().join(format!("rustrvc_cli_jobs_{}", std::process::id()));
        let inp = dir.join("in");
        std::fs::create_dir_all(inp.join("sub")).unwrap();
        for f in ["a.wav", "b.MP3", "notes.txt", "sub/c.flac"] {
            std::fs::write(inp.join(f), b"").unwrap();
        }
        let out = dir.join("out");
        let jobs = collect_jobs(&inp, &out, None, false).unwrap();
        let names: Vec<_> = jobs.iter().map(|j| j.1.strip_prefix(&out).unwrap().to_path_buf()).collect();
        assert_eq!(names, vec![PathBuf::from("a.wav"), PathBuf::from("b.wav")]);
        let jobs = collect_jobs(&inp, &out, Some("flac"), true).unwrap();
        assert_eq!(jobs.len(), 3);
        assert_eq!(jobs[2].1, out.join("sub").join("c.flac"));
        let one = collect_jobs(&inp.join("a.wav"), &dir.join("x.mp3"), None, false).unwrap();
        assert_eq!(one[0].1, dir.join("x.mp3"));
        assert_eq!(one[0].2, OutputFormat::Mp3 { kbps: 320 });
        let to_dir = collect_jobs(&inp.join("a.wav"), &out, None, false).unwrap();
        assert_eq!(to_dir[0].1, out.join("a.wav"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
