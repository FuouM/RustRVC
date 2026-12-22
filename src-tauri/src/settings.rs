//! The settings commands over [`rustrvc_core::settings`] (`file` here): the UI owns the document's
//! shape; Rust reads it and replaces it atomically.

use std::sync::Mutex;

use rustrvc_core::settings as file;
use serde_json::Value;

/// Saves run one at a time (the temporary file is shared).
static SAVING: Mutex<()> = Mutex::new(());

#[tauri::command]
pub async fn load_settings() -> Result<Option<Value>, String> {
    file::path().and_then(|p| file::load(&p)).map_err(crate::err)
}

#[tauri::command]
pub async fn save_settings(settings: Value) -> Result<(), String> {
    let _one = SAVING.lock().unwrap_or_else(|e| e.into_inner());
    file::path().and_then(|p| file::save(&p, &settings)).map_err(crate::err)
}
