//! RustRVC desktop app: Tauri commands over `rustrvc-core`.

mod error;
mod job;
mod settings;

use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
};

use error::{CmdResult, blocking};
use rustrvc_core::{
    catalog::{self, Speaker, VoiceManifest},
    engine,
};
use serde::Serialize;
use tauri::{AppHandle, State};
use yojin::runtime::{Backend, EpDevice, Runtime, default_cpu_threads};

#[derive(Default)]
struct AppState {
    /// ONNX Runtime allows one environment per process: created on first use, then shared.
    runtime: Mutex<Option<Arc<Runtime>>>,
    jobs: job::Jobs,
}

impl AppState {
    fn runtime(&self) -> anyhow::Result<Arc<Runtime>> {
        let mut slot = self.runtime.lock().map_err(|_| anyhow::anyhow!("runtime lock poisoned"))?;
        if let Some(rt) = &*slot {
            return Ok(rt.clone());
        }
        let rt = engine::open_runtime()?;
        *slot = Some(rt.clone());
        Ok(rt)
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BackendInfo {
    id: Backend,
    label: &'static str,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SystemInfo {
    version: &'static str,
    /// Where the ONNX Runtime libraries are looked for.
    runtime_dir: Option<PathBuf>,
    /// Why ONNX Runtime could not be loaded (the app still opens; conversions need it).
    runtime_error: Option<String>,
    ep_devices: Vec<EpDevice>,
    #[cfg(windows)]
    adapters: Vec<yojin::gpu::AdapterInfo>,
    cpu_threads: usize,
    backends: Vec<BackendInfo>,
}

#[tauri::command]
async fn system_info(state: State<'_, AppState>) -> CmdResult<SystemInfo> {
    let runtime = state.runtime();
    blocking(move || {
        let (ep_devices, runtime_error) = match &runtime {
            Ok(rt) => (rt.devices(), None),
            Err(e) => (Vec::new(), Some(format!("{e:#}"))),
        };
        Ok(SystemInfo {
            version: env!("CARGO_PKG_VERSION"),
            runtime_dir: engine::runtime_dir().ok(),
            runtime_error,
            ep_devices,
            #[cfg(windows)]
            adapters: yojin::gpu::adapters()?,
            cpu_threads: default_cpu_threads(),
            backends: Backend::ALL.iter().map(|&b| BackendInfo { id: b, label: b.label() }).collect(),
        })
    })
    .await
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ModelsInfo {
    /// The models folder in use.
    dir: PathBuf,
    /// `RUSTRVC_MODELS_DIR` sets it; the settings' `modelsDir` is ignored.
    from_env: bool,
    /// The base networks (HuBERT, RMVPE) are there.
    base_ready: bool,
    base_error: Option<String>,
    voices: Vec<VoiceInfo>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct VoiceInfo {
    dir: PathBuf,
    name: String,
    version: Option<&'static str>,
    f0: bool,
    sample_rate: u32,
    speakers: i64,
    speaker_info: Vec<Speaker>,
    default_speaker: i64,
    index: Option<PathBuf>,
    error: Option<String>,
}

impl VoiceInfo {
    /// One entry of [`catalog::voices`]: the manifest, or why it could not be read.
    fn new(dir: PathBuf, manifest: anyhow::Result<VoiceManifest>) -> Self {
        match manifest {
            Ok(v) => VoiceInfo {
                dir,
                version: Some(v.version.label()),
                f0: v.f0,
                sample_rate: v.sample_rate,
                speakers: v.speakers,
                default_speaker: v.default_speaker(),
                index: v.index_path(),
                name: v.name,
                speaker_info: v.speaker_info,
                error: None,
            },
            Err(e) => VoiceInfo {
                name: dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                dir,
                version: None,
                f0: false,
                sample_rate: 0,
                speakers: 0,
                speaker_info: Vec::new(),
                default_speaker: 0,
                index: None,
                error: Some(format!("{e:#}")),
            },
        }
    }
}

/// The models folder and its voices.
#[tauri::command]
async fn scan_models() -> CmdResult<ModelsInfo> {
    blocking(|| {
        let dir = catalog::models_dir()?;
        let base = catalog::BaseManifest::read(&dir.join("base"));
        let voices = catalog::voices(&dir).into_iter().map(|(path, v)| VoiceInfo::new(path, v)).collect();
        Ok(ModelsInfo {
            from_env: std::env::var_os(catalog::MODELS_DIR_ENV).is_some(),
            base_ready: base.is_ok(),
            base_error: base.err().map(|e| format!("{e:#}")),
            dir,
            voices,
        })
    })
    .await
}

#[tauri::command]
fn start_job(app: AppHandle, state: State<'_, AppState>, request: job::StartJob) -> CmdResult<()> {
    let rt = state.runtime()?;
    Ok(state.jobs.start(app, rt, request)?)
}

/// Stops the running job: the current file stops at once, the rest stay queued.
#[tauri::command]
fn cancel_job(state: State<'_, AppState>) {
    state.jobs.cancel();
}

#[tauri::command]
fn queue_snapshot(state: State<'_, AppState>) -> job::Snapshot {
    state.jobs.snapshot()
}

#[tauri::command]
fn queue_add(app: AppHandle, state: State<'_, AppState>, paths: Vec<PathBuf>) {
    state.jobs.add(&app, paths);
}

#[tauri::command]
fn queue_remove(app: AppHandle, state: State<'_, AppState>, ids: Vec<job::ItemId>) {
    state.jobs.remove(&app, &ids);
}

#[tauri::command]
fn queue_clear_finished(app: AppHandle, state: State<'_, AppState>) {
    state.jobs.clear_finished(&app);
}

#[tauri::command]
fn queue_requeue(app: AppHandle, state: State<'_, AppState>, id: job::ItemId) {
    state.jobs.requeue(&app, id);
}

/// Frees the loaded voice (its sessions' memory).
#[tauri::command]
fn unload_voice(app: AppHandle, state: State<'_, AppState>) -> CmdResult<()> {
    Ok(state.jobs.unload(&app)?)
}

/// WebView2's profile folder override (the app's UI cache and storage).
const WEBVIEW_DATA_ENV: &str = "WEBVIEW2_USER_DATA_FOLDER";

pub fn run() {
    // Portable: WebView2 keeps its profile next to the executable, not in %LOCALAPPDATA%.
    if std::env::var_os(WEBVIEW_DATA_ENV).is_none()
        && let Ok(dir) = catalog::exe_dir()
    {
        // SAFETY: no other thread runs yet; Tauri's runtime and the webview start below.
        unsafe { std::env::set_var(WEBVIEW_DATA_ENV, dir.join("webview")) };
    }
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .manage(AppState::default())
        .invoke_handler(tauri::generate_handler![
            system_info,
            scan_models,
            start_job,
            cancel_job,
            queue_snapshot,
            queue_add,
            queue_remove,
            queue_clear_finished,
            queue_requeue,
            unload_voice,
            settings::load_settings,
            settings::save_settings,
        ])
        .run(tauri::generate_context!())
        .expect("error while running RustRVC");
}
