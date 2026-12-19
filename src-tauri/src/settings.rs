//! The settings commands over [`rustrvc_core::settings`] (`file` here): the UI owns the document's
//! shape; Rust reads it and replaces it atomically.

use std::sync::Mutex;

use rustrvc_core::settings as file;
use serde_json::Value;

use crate::error::{CmdResult, blocking};

/// Saves run one at a time (the temporary file is shared).
static SAVING: Mutex<()> = Mutex::new(());

#[tauri::command]
pub async fn load_settings() -> CmdResult<Option<Value>> {
    blocking(|| file::load(&file::path()?)).await
}

#[tauri::command]
pub async fn save_settings(settings: Value) -> CmdResult<()> {
    blocking(move || {
        let _one = SAVING.lock().unwrap_or_else(|e| e.into_inner());
        file::save(&file::path()?, &settings)
    })
    .await
}
