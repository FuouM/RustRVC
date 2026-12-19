//! The models folder and what the converter (`converter/convert.py`) writes into it:
//!
//! ```text
//! <models>/base/   hubert_v1.onnx, hubert_v2.onnx, rmvpe.onnx, base.json
//! <models>/voices/<name>/   model.onnx, voice.json[, its added_*.index]
//! ```
//!
//! RustRVC is portable: the folder is `RUSTRVC_MODELS_DIR`, else the settings file's
//! `modelsDir` (relative to the executable's folder), else `models/` next to the
//! executable. The settings file is `settings.json` next to the executable
//! (`RUSTRVC_SETTINGS` overrides it).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

pub const MODELS_DIR_ENV: &str = "RUSTRVC_MODELS_DIR";
pub const SETTINGS_ENV: &str = "RUSTRVC_SETTINGS";
/// The settings file key naming the models folder.
pub const MODELS_DIR_SETTING: &str = "modelsDir";

/// `base.json` formats this build reads.
pub const BASE_FORMATS: [u32; 1] = [1];
/// `voice.json` formats this build reads.
pub const VOICE_FORMATS: [u32; 1] = [1];

/// The folder of the running executable.
pub fn exe_dir() -> Result<PathBuf> {
    let exe = std::env::current_exe().context("locating the executable")?;
    Ok(exe.parent().context("the executable has no folder")?.to_path_buf())
}

/// `settings.json` next to the executable, or `RUSTRVC_SETTINGS`.
pub fn settings_path() -> Result<PathBuf> {
    match std::env::var_os(SETTINGS_ENV) {
        Some(p) => Ok(PathBuf::from(p)),
        None => Ok(exe_dir()?.join("settings.json")),
    }
}

pub fn models_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os(MODELS_DIR_ENV) {
        return Ok(PathBuf::from(dir));
    }
    let exe_dir = exe_dir()?;
    let settings = settings_path()?;
    let configured = match std::fs::read(&settings) {
        Ok(bytes) => {
            let v: serde_json::Value = serde_json::from_slice(&bytes).with_context(|| format!("{}: not valid JSON", settings.display()))?;
            v.get(MODELS_DIR_SETTING).and_then(serde_json::Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(PathBuf::from)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e).with_context(|| format!("reading {}", settings.display())),
    };
    Ok(match configured {
        Some(dir) => exe_dir.join(dir),
        None => exe_dir.join("models"),
    })
}

/// ONNX Runtime's optimized-graph cache for GPU sessions: `<models>/.ortcache`. Safe to delete.
pub fn ort_cache_dir(models: &Path) -> PathBuf {
    models.join(".ortcache")
}

/// The GPU safety ledger (yojin): `<models>/.gpu-safety.json`.
pub fn ledger_path(models: &Path) -> PathBuf {
    models.join(".gpu-safety.json")
}

/// HuBERT feature sets: v1 (layer 9 through `final_proj`, 256-d), v2 (layer 12, 768-d).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Version {
    V1,
    V2,
}

impl Version {
    pub fn feature_dim(self) -> usize {
        match self {
            Version::V1 => 256,
            Version::V2 => 768,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OnnxFile {
    pub onnx: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HuBertFiles {
    pub v1: OnnxFile,
    pub v2: OnnxFile,
}

/// `<models>/base/base.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BaseManifest {
    pub format: u32,
    pub hubert: HuBertFiles,
    pub rmvpe: OnnxFile,
    #[serde(skip)]
    pub dir: PathBuf,
}

impl BaseManifest {
    pub fn read(dir: &Path) -> Result<Self> {
        let path = dir.join("base.json");
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("{}: the base models are missing; run converter/convert.py base", path.display()))?;
        let mut m: BaseManifest = serde_json::from_str(&text).with_context(|| format!("reading {}", path.display()))?;
        ensure!(
            BASE_FORMATS.contains(&m.format),
            "{}: format {} (this build reads {:?}); re-run the converter",
            path.display(),
            m.format,
            BASE_FORMATS
        );
        m.dir = dir.to_path_buf();
        Ok(m)
    }

    pub fn hubert(&self, version: Version) -> PathBuf {
        self.dir.join(match version {
            Version::V1 => &self.hubert.v1.onnx,
            Version::V2 => &self.hubert.v2.onnx,
        })
    }

    pub fn rmvpe(&self) -> PathBuf {
        self.dir.join(&self.rmvpe.onnx)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Speaker {
    pub id: i64,
    pub name: String,
}

/// `<models>/voices/<name>/voice.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceManifest {
    pub format: u32,
    pub name: String,
    pub onnx: String,
    pub version: Version,
    pub f0: bool,
    pub sample_rate: u32,
    /// Output samples per 10 ms feature frame (the generator's upsampling).
    pub hop: usize,
    pub feature_dim: usize,
    pub inter_channels: usize,
    pub speakers: i64,
    #[serde(default)]
    pub speaker_info: Vec<Speaker>,
    /// File name of the voice's faiss index beside the manifest, if it has one.
    #[serde(default)]
    pub index: Option<String>,
    #[serde(skip)]
    pub dir: PathBuf,
}

impl VoiceManifest {
    pub fn read(dir: &Path) -> Result<Self> {
        let path = dir.join("voice.json");
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let mut m: VoiceManifest = serde_json::from_str(&text).with_context(|| format!("reading {}", path.display()))?;
        ensure!(
            VOICE_FORMATS.contains(&m.format),
            "{}: format {} (this build reads {:?}); re-run the converter",
            path.display(),
            m.format,
            VOICE_FORMATS
        );
        ensure!(
            m.feature_dim == m.version.feature_dim(),
            "{}: feature size {} does not match {:?}",
            path.display(),
            m.feature_dim,
            m.version
        );
        ensure!(m.hop > 0 && m.sample_rate > 0 && m.speakers > 0, "{}: incomplete voice", path.display());
        ensure!(
            m.hop * 100 == m.sample_rate as usize,
            "{}: hop {} does not make 10 ms frames at {} Hz",
            path.display(),
            m.hop,
            m.sample_rate
        );
        m.dir = dir.to_path_buf();
        Ok(m)
    }

    pub fn onnx_path(&self) -> PathBuf {
        self.dir.join(&self.onnx)
    }

    pub fn index_path(&self) -> Option<PathBuf> {
        self.index.as_ref().map(|i| self.dir.join(i))
    }

    /// The speaker a conversion uses by default: the lowest named one, else 0 (`VC.get_vc`).
    pub fn default_speaker(&self) -> i64 {
        self.speaker_info.iter().map(|s| s.id).min().unwrap_or(0)
    }

    pub fn check_speaker(&self, id: i64) -> Result<()> {
        if !(0..self.speakers).contains(&id) {
            bail!("speaker {id} is out of range: {} has speakers 0..{}", self.name, self.speakers - 1);
        }
        Ok(())
    }
}

/// Every voice under `<models>/voices`, sorted by name; unreadable ones are returned as errors beside them.
pub fn voices(models: &Path) -> Vec<(PathBuf, Result<VoiceManifest>)> {
    let dir = models.join("voices");
    let Ok(entries) = std::fs::read_dir(&dir) else { return Vec::new() };
    let mut out: Vec<(PathBuf, Result<VoiceManifest>)> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.join("voice.json").is_file())
        .map(|p| {
            let m = VoiceManifest::read(&p);
            (p, m)
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// A voice by folder name, or by a path to its folder.
pub fn find_voice(models: &Path, name: &str) -> Result<VoiceManifest> {
    let as_path = Path::new(name);
    if as_path.join("voice.json").is_file() {
        return VoiceManifest::read(as_path);
    }
    let dir = models.join("voices").join(name);
    if dir.join("voice.json").is_file() {
        return VoiceManifest::read(&dir);
    }
    let known: Vec<String> =
        voices(models).into_iter().filter_map(|(p, _)| p.file_name().map(|n| n.to_string_lossy().into_owned())).collect();
    bail!(
        "no voice {name:?} in {}; converted voices: {}",
        models.join("voices").display(),
        if known.is_empty() { "none".into() } else { known.join(", ") }
    )
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn voice_json(name: &str, version: &str, f0: bool, sr: u32, hop: usize, dim: usize) -> String {
        format!(
            r#"{{"format":1,"kind":"rvcVoice","converter":"0.1.0","opset":17,"name":"{name}","onnx":"model.onnx","version":"{version}","f0":{f0},"sampleRate":{sr},"hop":{hop},"featureDim":{dim},"interChannels":192,"speakers":109,"speakerInfo":[{{"id":3,"name":"Alto"}},{{"id":1,"name":"Bass"}}],"index":"added_IVF8_Flat.index"}}"#
        )
    }

    #[test]
    fn reads_a_voice_manifest() {
        let dir = std::env::temp_dir().join(format!("rustrvc_voice_{}", std::process::id()));
        let voice = dir.join("voices").join("alto");
        std::fs::create_dir_all(&voice).unwrap();
        std::fs::write(voice.join("voice.json"), voice_json("alto", "v2", true, 40_000, 400, 768)).unwrap();
        let v = find_voice(&dir, "alto").unwrap();
        assert_eq!((v.version, v.f0, v.sample_rate, v.hop), (Version::V2, true, 40_000, 400));
        assert_eq!(v.default_speaker(), 1);
        assert!(v.check_speaker(108).is_ok() && v.check_speaker(109).is_err());
        assert_eq!(v.index_path().unwrap(), voice.join("added_IVF8_Flat.index"));
        assert_eq!(voices(&dir).len(), 1);
        assert!(find_voice(&dir, "missing").is_err());
        // A v1 voice must carry 256-d features.
        std::fs::write(voice.join("voice.json"), voice_json("alto", "v1", true, 40_000, 400, 768)).unwrap();
        assert!(VoiceManifest::read(&voice).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
