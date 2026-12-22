//! The conversion queue: files the user added, run one at a time on a worker thread
//! with one voice and one set of options. The engine (and the voice's sessions) stay
//! loaded between jobs while the backend and models folder stay the same.

use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard},
    time::Instant,
};

use anyhow::{Context, Result, bail};
use rustrvc_core::{
    audio,
    catalog::{self, VoiceManifest},
    encode::{self, OutputFormat},
    engine::{Engine, EngineConfig, Options, Progress},
};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter};
use yojin::{guard::Stopper, runtime::Runtime};

pub type ItemId = u64;

/// What a running item is doing; the UI shows the name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Stage {
    Reading,
    Pitch,
    Converting,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum ItemState {
    Queued,
    Running { stage: Stage, done: usize, total: usize },
    Done { output: PathBuf, seconds: f64 },
    Failed { error: String },
    Cancelled,
}

#[derive(Debug, Clone, Serialize)]
pub struct Item {
    pub id: ItemId,
    pub path: PathBuf,
    pub state: ItemState,
}

/// What the UI shows of the queue (event `queue`, command `queue_snapshot`).
#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Snapshot {
    pub items: Vec<Item>,
    pub running: bool,
    /// The loaded voice's folder, if any.
    pub loaded: Option<PathBuf>,
    /// Why the last job stopped before its files (loading the voice, the engine...).
    pub job_error: Option<String>,
}

/// One run of the queue.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StartJob {
    /// The voice's folder.
    pub voice: PathBuf,
    /// An index instead of the voice's own; `None` = the voice's.
    pub index: Option<PathBuf>,
    pub options: Options,
    pub engine: EngineConfig,
    pub format: OutputFormat,
    /// `None`: next to each input.
    pub out_dir: Option<PathBuf>,
    /// Only these items (requeued first when processed); `None` = every queued item.
    pub only: Option<Vec<ItemId>>,
}

impl StartJob {
    /// Whether this job runs `item` when it is queued.
    fn takes(&self, item: &Item) -> bool {
        self.only.as_ref().is_none_or(|o| o.contains(&item.id))
    }
}

impl Item {
    fn is_queued(&self) -> bool {
        matches!(self.state, ItemState::Queued)
    }

    fn is_running(&self) -> bool {
        matches!(self.state, ItemState::Running { .. })
    }
}

#[derive(Default)]
struct Inner {
    snap: Snapshot,
    next_id: ItemId,
    stopper: Option<Stopper>,
}

#[derive(Default)]
struct Shared {
    inner: Mutex<Inner>,
    /// The engine kept between jobs (it knows its configuration and models folder);
    /// locked by the running job.
    engine: Mutex<Option<Engine>>,
}

#[derive(Default, Clone)]
pub struct Jobs(Arc<Shared>);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Jobs {
    fn emit(&self, app: &AppHandle) {
        let snap = lock(&self.0.inner).snap.clone();
        let _ = app.emit("queue", snap);
    }

    pub fn snapshot(&self) -> Snapshot {
        lock(&self.0.inner).snap.clone()
    }

    pub fn add(&self, app: &AppHandle, paths: Vec<PathBuf>) {
        {
            let mut inner = lock(&self.0.inner);
            for path in paths {
                if inner.snap.items.iter().any(|i| i.path == path && i.is_queued()) {
                    continue;
                }
                inner.next_id += 1;
                let id = inner.next_id;
                inner.snap.items.push(Item { id, path, state: ItemState::Queued });
            }
        }
        self.emit(app);
    }

    /// Removes items that are not running.
    pub fn remove(&self, app: &AppHandle, ids: &[ItemId]) {
        lock(&self.0.inner).snap.items.retain(|i| !ids.contains(&i.id) || i.is_running());
        self.emit(app);
    }

    /// Removes done, failed and cancelled items.
    pub fn clear_finished(&self, app: &AppHandle) {
        lock(&self.0.inner).snap.items.retain(|i| i.is_queued() || i.is_running());
        self.emit(app);
    }

    /// Queues a finished item again.
    pub fn requeue(&self, app: &AppHandle, id: ItemId) {
        if let Some(item) = lock(&self.0.inner).snap.items.iter_mut().find(|i| i.id == id && !i.is_running()) {
            item.state = ItemState::Queued;
        }
        self.emit(app);
    }

    /// Stops the running job: the current file stops within a model run and is marked
    /// cancelled; the rest stay queued.
    pub fn cancel(&self) {
        if let Some(s) = &lock(&self.0.inner).stopper {
            s.stop();
        }
    }

    /// Frees the loaded voice and engine (not while a job runs).
    pub fn unload(&self, app: &AppHandle) -> Result<()> {
        if lock(&self.0.inner).snap.running {
            bail!("a conversion is running");
        }
        *lock(&self.0.engine) = None;
        lock(&self.0.inner).snap.loaded = None;
        self.emit(app);
        Ok(())
    }

    pub fn start(&self, app: AppHandle, runtime: Arc<Runtime>, req: StartJob) -> Result<()> {
        {
            let mut inner = lock(&self.0.inner);
            if inner.snap.running {
                bail!("a conversion is already running");
            }
            if let Some(only) = &req.only {
                for item in inner.snap.items.iter_mut().filter(|i| only.contains(&i.id)) {
                    item.state = ItemState::Queued;
                }
            }
            if !inner.snap.items.iter().any(|i| i.is_queued() && req.takes(i)) {
                bail!("nothing is queued");
            }
            inner.snap.running = true;
            inner.snap.job_error = None;
        }
        self.emit(&app);
        let (jobs, handle) = (self.clone(), app.clone());
        let spawned = std::thread::Builder::new().name("conversion".into()).spawn(move || {
            let outcome = jobs.run(&handle, runtime, &req);
            {
                let mut inner = lock(&jobs.0.inner);
                inner.snap.running = false;
                inner.stopper = None;
                if let Err(e) = outcome {
                    inner.snap.job_error = Some(format!("{e:#}"));
                }
            }
            jobs.emit(&handle);
        });
        if let Err(e) = spawned {
            // No thread will clear the flag: the queue would stay "running" forever.
            lock(&self.0.inner).snap.running = false;
            self.emit(&app);
            return Err(e).context("starting the conversion thread");
        }
        Ok(())
    }

    fn set_state(&self, app: &AppHandle, id: ItemId, state: ItemState) {
        if let Some(item) = lock(&self.0.inner).snap.items.iter_mut().find(|i| i.id == id) {
            item.state = state;
        }
        self.emit(app);
    }

    /// The next queued item this job runs.
    fn next(&self, req: &StartJob) -> Option<(ItemId, PathBuf)> {
        let inner = lock(&self.0.inner);
        inner.snap.items.iter().find(|i| i.is_queued() && req.takes(i)).map(|i| (i.id, i.path.clone()))
    }

    fn run(&self, app: &AppHandle, runtime: Arc<Runtime>, req: &StartJob) -> Result<()> {
        req.options.validate()?;
        let format = req.format.validate()?;
        let models = catalog::models_dir()?;
        let voice = VoiceManifest::read(&req.voice)?;
        let mut slot = lock(&self.0.engine);
        if !slot.as_ref().is_some_and(|e| *e.config() == req.engine && e.models_dir() == models.as_path()) {
            // The old engine's sessions go before the new one loads.
            *slot = None;
            *slot = Some(Engine::new(runtime, &models, req.engine.clone())?);
        }
        let engine = slot.as_mut().expect("engine just set");
        let guard = engine.guard()?;
        lock(&self.0.inner).stopper = Some(guard.stopper());
        engine.load(&voice, req.index.as_deref(), &guard)?;
        lock(&self.0.inner).snap.loaded = Some(voice.dir.clone());

        while let Some((id, path)) = self.next(req) {
            if guard.check().is_err() {
                break;
            }
            self.set_state(app, id, ItemState::Running { stage: Stage::Reading, done: 0, total: 0 });
            let started = Instant::now();
            let outcome = (|| -> Result<PathBuf> {
                let input = audio::load_input(&path)?;
                let out = engine.convert(&input, &req.options, &guard, &mut |p| {
                    let state = match p {
                        Progress::Pitch => ItemState::Running { stage: Stage::Pitch, done: 0, total: 0 },
                        Progress::Piece { done, total } => ItemState::Running { stage: Stage::Converting, done, total },
                    };
                    self.set_state(app, id, state);
                })?;
                let target = output_path(&path, req.out_dir.as_deref(), &voice.name, format)?;
                encode::write_mono(&target, &out.audio, out.sample_rate, format)?;
                Ok(target)
            })();
            let error = match outcome {
                Ok(output) => {
                    self.set_state(app, id, ItemState::Done { output, seconds: started.elapsed().as_secs_f64() });
                    continue;
                }
                Err(e) => e,
            };
            match guard.check() {
                // This file failed on its own: the next one runs.
                Ok(()) => self.set_state(app, id, ItemState::Failed { error: format!("{error:#}") }),
                // Stopped (the user's cancel) or tripped (memory): this file ends, the job too.
                Err(g) => {
                    let state =
                        if g.is::<yojin::guard::Stopped>() { ItemState::Cancelled } else { ItemState::Failed { error: format!("{g:#}") } };
                    self.set_state(app, id, state);
                    break;
                }
            }
        }
        Ok(())
    }
}

/// `<stem>_<voice>.<ext>` next to the input or in `out_dir`; an existing file is kept and
/// the new one gets `_2`, `_3`... (the input itself is never a target).
pub fn output_path(input: &Path, out_dir: Option<&Path>, voice: &str, format: OutputFormat) -> Result<PathBuf> {
    let dir = match out_dir {
        Some(d) => d.to_path_buf(),
        None => input.parent().context("the input has no folder")?.to_path_buf(),
    };
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let stem = input.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "output".into());
    let voice: String = voice.chars().map(|c| if c.is_alphanumeric() || "-_ .".contains(c) { c } else { '_' }).collect();
    let ext = format.extension();
    let mut n = 1;
    loop {
        let name = if n == 1 { format!("{stem}_{voice}.{ext}") } else { format!("{stem}_{voice}_{n}.{ext}") };
        let candidate = dir.join(name);
        if !candidate.exists() && candidate != input {
            return Ok(candidate);
        }
        n += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn item_states_keep_their_wire_shape() {
        let running = ItemState::Running { stage: Stage::Converting, done: 1, total: 3 };
        assert_eq!(
            serde_json::to_value(running).unwrap(),
            serde_json::json!({ "kind": "running", "stage": "Converting", "done": 1, "total": 3 })
        );
        assert_eq!(serde_json::to_value(ItemState::Queued).unwrap(), serde_json::json!({ "kind": "queued" }));
    }

    #[test]
    fn outputs_never_overwrite() {
        let dir = std::env::temp_dir().join(format!("rustrvc_out_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let input = dir.join("song.wav");
        std::fs::write(&input, b"").unwrap();
        let fmt = OutputFormat::Wav { bits: 16 };
        let first = output_path(&input, None, "Alto/1", fmt).unwrap();
        assert_eq!(first, dir.join("song_Alto_1.wav"));
        std::fs::write(&first, b"").unwrap();
        assert_eq!(output_path(&input, None, "Alto/1", fmt).unwrap(), dir.join("song_Alto_1_2.wav"));
        let other = dir.join("out");
        assert_eq!(output_path(&input, Some(&other), "Alto", OutputFormat::Mp3 { kbps: 320 }).unwrap(), other.join("song_Alto.mp3"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
