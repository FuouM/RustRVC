//! How commands fail: one error type that the UI receives as the message string
//! (`anyhow`'s `{:#}`, causes joined by ": "), so commands can use `?` on anything
//! `anyhow` takes.

use serde::{Serialize, Serializer};

#[derive(Debug)]
pub struct CmdError(String);

pub type CmdResult<T> = Result<T, CmdError>;

impl From<anyhow::Error> for CmdError {
    fn from(e: anyhow::Error) -> Self {
        CmdError(format!("{e:#}"))
    }
}

impl From<tauri::Error> for CmdError {
    fn from(e: tauri::Error) -> Self {
        CmdError(e.to_string())
    }
}

impl Serialize for CmdError {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.0)
    }
}

/// Runs `f` on Tauri's blocking pool: file and model work stays off the async runtime.
pub async fn blocking<T: Send + 'static>(f: impl FnOnce() -> anyhow::Result<T> + Send + 'static) -> CmdResult<T> {
    Ok(tauri::async_runtime::spawn_blocking(f).await??)
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context;

    #[test]
    fn errors_reach_the_ui_as_one_line() {
        let e: CmdError = Err::<(), _>(anyhow::anyhow!("no such file")).context("reading voice.json").unwrap_err().into();
        assert_eq!(serde_json::to_string(&e).unwrap(), r#""reading voice.json: no such file""#);
    }
}
