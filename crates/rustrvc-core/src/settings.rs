//! The settings file: one JSON document, `settings.json` next to the executable
//! (`RUSTRVC_SETTINGS` overrides the path). The app's UI owns its shape; Rust reads it
//! whole, replaces it atomically, and looks up the one key the engine side needs
//! (`modelsDir`, see [`crate::catalog::models_dir`]). Ported from Sabitori (same author).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde_json::Value;

pub const SETTINGS_ENV: &str = "RUSTRVC_SETTINGS";

/// `settings.json` next to the executable, or `RUSTRVC_SETTINGS`.
pub fn path() -> Result<PathBuf> {
    match std::env::var_os(SETTINGS_ENV) {
        Some(p) => Ok(PathBuf::from(p)),
        None => Ok(crate::catalog::exe_dir()?.join("settings.json")),
    }
}

/// The saved settings; `None` when the file does not exist yet.
pub fn load(path: &Path) -> Result<Option<Value>> {
    match std::fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).map(Some).with_context(|| format!("{}: not valid JSON", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
    }
}

/// Writes `settings` to a temporary file beside `path`, then renames it over
/// `path`: a crash leaves the old or the new file, never a partial one. Callers that
/// save from several threads run one save at a time (the temporary file is shared).
pub fn save(path: &Path, settings: &Value) -> Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    let json = serde_json::to_vec_pretty(settings)?;
    std::fs::write(&tmp, json).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("replacing {}", path.display()))
}

/// A trimmed, non-empty string setting.
pub fn string<'a>(settings: &'a Value, key: &str) -> Option<&'a str> {
    settings.get(key).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_round_trip() {
        let dir = std::env::temp_dir().join(format!("rustrvc_settings_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("settings.json");
        assert_eq!(load(&path).unwrap(), None, "a missing file is no settings");
        let first = serde_json::json!({ "backend": "directml", "pitch": 12, "voice": "Alto", "indexRate": 0.75 });
        save(&path, &first).unwrap();
        assert_eq!(load(&path).unwrap(), Some(first));
        let second = serde_json::json!({ "backend": "cpu", "outDir": "/mock/out ü" });
        save(&path, &second).unwrap();
        assert_eq!(load(&path).unwrap(), Some(second), "a save replaces the file");
        assert!(!dir.join("settings.json.tmp").exists(), "the temporary file is renamed away");
        std::fs::write(&path, "{ broken").unwrap();
        assert!(load(&path).is_err(), "a corrupt file is an error, not silently empty");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn string_settings_are_trimmed() {
        let v = serde_json::json!({ "modelsDir": "  voices  ", "blank": "  ", "n": 3 });
        assert_eq!(string(&v, "modelsDir"), Some("voices"));
        assert_eq!(string(&v, "blank"), None);
        assert_eq!(string(&v, "n"), None);
        assert_eq!(string(&v, "missing"), None);
    }
}
