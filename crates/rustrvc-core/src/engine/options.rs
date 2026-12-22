//! What a conversion takes and gives back: its settings ([`Options`]), where the
//! sessions run ([`EngineConfig`]), progress, timings and the output.

use std::path::PathBuf;

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};
use yojin::runtime::Backend;

use crate::segment::Segmenting;

/// Pitch extractors. RMVPE is the WebUI's default; PM and FCPE come later (PLAN.md).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum F0Method {
    #[default]
    Rmvpe,
}

impl std::str::FromStr for F0Method {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "rmvpe" => Ok(F0Method::Rmvpe),
            "pm" | "fcpe" | "harvest" | "crepe" => bail!("pitch method {s:?} is not in RustRVC yet; use rmvpe"),
            _ => bail!("unknown pitch method {s:?}; use rmvpe"),
        }
    }
}

/// One conversion's settings, as `infer/cli.py` and the WebUI name them.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Options {
    /// Pitch shift in semitones (`f0_up_key`).
    pub pitch: f64,
    pub f0_method: F0Method,
    /// Share of retrieved features (0 = index off).
    pub index_rate: f32,
    /// How much of the unretrieved features unvoiced frames keep (0.5 = off).
    pub protect: f32,
    /// 1 = the output keeps its own loudness envelope; 0 = it takes the input's.
    pub rms_mix_rate: f32,
    /// Output rate; 0 (or below 16 kHz) keeps the voice's rate.
    pub resample_rate: u32,
    /// `None`: the voice's default speaker.
    pub speaker: Option<i64>,
    pub segmenting: Segmenting,
    /// Seed of the synthesiser's noise; the same seed gives the same output.
    pub seed: u64,
}

impl Default for Options {
    /// `infer/cli.py`'s defaults.
    fn default() -> Self {
        Self {
            pitch: 0.0,
            f0_method: F0Method::Rmvpe,
            index_rate: 0.75,
            protect: 0.33,
            rms_mix_rate: 1.0,
            resample_rate: 0,
            speaker: None,
            segmenting: Segmenting::default(),
            seed: 0,
        }
    }
}

impl Options {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.pitch.is_finite() && self.pitch.abs() <= 48.0, "pitch shift {} is out of range (±48 semitones)", self.pitch);
        ensure!((0.0..=1.0).contains(&self.index_rate), "index rate {} is out of range (0 to 1)", self.index_rate);
        ensure!((0.0..=0.5).contains(&self.protect), "protect {} is out of range (0 to 0.5)", self.protect);
        ensure!((0.0..=1.0).contains(&self.rms_mix_rate), "RMS mix rate {} is out of range (0 to 1)", self.rms_mix_rate);
        let s = &self.segmenting;
        ensure!(s.center > s.query && s.max >= s.center && s.pad > 0, "inconsistent segmenting {s:?}");
        Ok(())
    }

    /// The output rate when it differs from the voice's (`resample_sr >= 16000` in `vc_single`).
    pub(super) fn resample_to(&self, voice_rate: u32) -> Option<u32> {
        (self.resample_rate >= 16_000 && self.resample_rate != voice_rate).then_some(self.resample_rate)
    }
}

/// Where the sessions run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct EngineConfig {
    pub backend: Backend,
    pub adapter: u32,
    /// 0 = every logical core.
    pub cpu_threads: usize,
    /// GPU backends: a VRAM limit in bytes below the OS budget (Windows); `None` = the default headroom.
    pub vram_cap: Option<u64>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self { backend: Backend::Cpu, adapter: 0, cpu_threads: 0, vram_cap: None }
    }
}

/// Progress of one conversion.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "stage", rename_all = "camelCase")]
pub enum Progress {
    Pitch,
    /// `done` of `total` pieces converted.
    Piece {
        done: usize,
        total: usize,
    },
}

/// Seconds spent per stage (`times` in `vc_single`).
#[derive(Debug, Clone, Copy, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Timings {
    pub features: f64,
    pub pitch: f64,
    pub synthesis: f64,
}

/// A conversion's result: mono at `sample_rate`.
#[derive(Debug, Clone)]
pub struct Output {
    pub audio: Vec<f32>,
    pub sample_rate: u32,
    pub index_used: Option<PathBuf>,
    pub timings: Timings,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_are_checked() {
        assert!(Options::default().validate().is_ok());
        assert!(Options { index_rate: 1.5, ..Default::default() }.validate().is_err());
        assert!(Options { protect: 0.6, ..Default::default() }.validate().is_err());
        assert!("pm".parse::<F0Method>().is_err());
        assert_eq!("RMVPE".parse::<F0Method>().unwrap(), F0Method::Rmvpe);
    }

    #[test]
    fn resampling_follows_vc_single() {
        let at = |rate| Options { resample_rate: rate, ..Default::default() }.resample_to(40_000);
        assert_eq!(at(0), None);
        assert_eq!(at(8_000), None, "below 16 kHz keeps the voice's rate");
        assert_eq!(at(40_000), None);
        assert_eq!(at(48_000), Some(48_000));
    }
}
