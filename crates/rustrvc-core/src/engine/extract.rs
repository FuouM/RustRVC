//! Training's feature extraction: `train/dataset/extract_f0.py` (RMVPE) and
//! `train/dataset/extract_hubert_feature.py`, on the same ONNX networks conversion uses.
//! Both read a whole 16 kHz training clip; neither filters nor pads it first.

use std::{path::Path, sync::Arc};

use anyhow::{Context, Result, ensure};
use yojin::{
    guard::MemoryGuard,
    runtime::{Model, Runtime},
};

use super::{EngineConfig, nets, session_config, start_guard};
use crate::{
    catalog::{BaseManifest, Version},
    f0::{self, Pitch},
    mel::{MelConfig, MelSpectrogram},
};

/// HuBERT (and RMVPE when the voice follows pitch) for one feature version.
pub struct Extractor {
    cfg: EngineConfig,
    version: Version,
    hubert: Model,
    rmvpe: Option<Model>,
    mel: MelSpectrogram,
}

impl Extractor {
    /// Loads `models/base`'s HuBERT for `version`, and RMVPE when `pitch` is set.
    pub fn new(runtime: Arc<Runtime>, models: &Path, cfg: EngineConfig, version: Version, pitch: bool) -> Result<Self> {
        let base = BaseManifest::read(&models.join("base"))?;
        let session = session_config(models, &cfg);
        let mut graphs = vec![(base.hubert(version), session.clone())];
        if pitch {
            graphs.push((base.rmvpe(), session));
        }
        for (path, _) in &graphs {
            ensure!(path.is_file(), "{} is missing; re-run the converter", path.display());
        }
        let guard = start_guard(&cfg)?;
        let threads = (yojin::runtime::default_cpu_threads() / 2).max(1);
        let mut sessions = runtime.sessions(&graphs, threads, &|| guard.check())?.into_iter();
        let hubert = sessions.next().expect("hubert");
        Ok(Self { cfg, version, hubert, rmvpe: sessions.next(), mel: MelSpectrogram::new(MelConfig::RMVPE) })
    }

    /// A memory guard for one batch of clips on this extractor's backend.
    pub fn guard(&self) -> Result<MemoryGuard> {
        start_guard(&self.cfg)
    }

    pub fn version(&self) -> Version {
        self.version
    }

    /// `FeatureInput.compute_f0` with RMVPE and `coarse_f0`: one frame per 160 samples,
    /// unvoiced frames filled by `np.interp`, the coarse curve on the mel scale. `None`
    /// when no frame is voiced (`np.interp` raises there and the clip is skipped).
    pub fn pitch(&mut self, audio: &[f32], guard: &MemoryGuard) -> Result<Option<Pitch>> {
        let rmvpe = self.rmvpe.as_mut().context("this extractor was opened without RMVPE")?;
        let decoded = nets::rmvpe_curve(rmvpe, &self.mel, audio, guard)?;
        if decoded.iter().all(|&f| f == 0.0) {
            return Ok(None);
        }
        Ok(Some(f0::post_process(&decoded, 0.0)))
    }

    /// `extract_hubert_features` on one clip: `[frames][dim]` row-major and the frame count.
    pub fn features(&mut self, audio: &[f32], guard: &MemoryGuard) -> Result<(Vec<f32>, usize)> {
        nets::hubert_features(&mut self.hubert, audio, self.version.feature_dim(), guard)
    }
}
