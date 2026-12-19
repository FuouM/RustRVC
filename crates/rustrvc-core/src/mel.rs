//! RMVPE's front end (`infer/rmvpe.py` `MelSpectrogram`): a centred STFT magnitude
//! (`torch.stft`, periodic Hann, reflect padding) through librosa's HTK mel filters
//! with Slaney normalisation, then `log(max(mel, 1e-5))`.

use std::sync::Arc;

use realfft::{RealFftPlanner, RealToComplex};

use crate::dsp::pad_reflect;

/// RMVPE's mel settings: `MelSpectrogram(is_half, 128, 16000, 1024, 160, None, 30, 8000)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MelConfig {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop: usize,
    pub n_mels: usize,
    pub fmin: f64,
    pub fmax: f64,
    pub clamp: f32,
}

impl MelConfig {
    pub const RMVPE: MelConfig =
        MelConfig { sample_rate: 16_000, n_fft: 1024, hop: 160, n_mels: 128, fmin: 30.0, fmax: 8000.0, clamp: 1e-5 };

    pub fn bins(&self) -> usize {
        self.n_fft / 2 + 1
    }

    /// Frames of a centred STFT: `1 + len / hop`.
    pub fn frames(&self, samples: usize) -> usize {
        1 + samples / self.hop
    }
}

fn hz_to_mel_htk(f: f64) -> f64 {
    2595.0 * (1.0 + f / 700.0).log10()
}

fn mel_to_hz_htk(m: f64) -> f64 {
    700.0 * (10f64.powf(m / 2595.0) - 1.0)
}

/// `librosa.filters.mel(sr, n_fft, n_mels, fmin, fmax, htk=True)` (`norm="slaney"`),
/// row-major `[n_mels][n_fft / 2 + 1]`, computed in f64 and stored as f32 as librosa does.
pub fn mel_filters(cfg: &MelConfig) -> Vec<f32> {
    let bins = cfg.bins();
    let sr = cfg.sample_rate as f64;
    let fft_freqs: Vec<f64> = (0..bins).map(|k| k as f64 * (sr / 2.0) / (bins - 1) as f64).collect();
    let (mel_min, mel_max) = (hz_to_mel_htk(cfg.fmin), hz_to_mel_htk(cfg.fmax));
    let n_pts = cfg.n_mels + 2;
    let mel_f: Vec<f64> = (0..n_pts).map(|i| mel_to_hz_htk(mel_min + (mel_max - mel_min) * i as f64 / (n_pts - 1) as f64)).collect();
    let mut w = vec![0.0f32; cfg.n_mels * bins];
    for i in 0..cfg.n_mels {
        let (lo, mid, hi) = (mel_f[i], mel_f[i + 1], mel_f[i + 2]);
        let enorm = 2.0 / (hi - lo);
        for (k, &f) in fft_freqs.iter().enumerate() {
            let lower = (f - lo) / (mid - lo);
            let upper = (hi - f) / (hi - mid);
            w[i * bins + k] = (lower.min(upper).max(0.0) * enorm) as f32;
        }
    }
    w
}

/// Log-mel spectrogram for RMVPE, reusing its FFT plan and filters.
pub struct MelSpectrogram {
    cfg: MelConfig,
    filters: Vec<f32>,
    window: Vec<f32>,
    fft: Arc<dyn RealToComplex<f32>>,
}

impl MelSpectrogram {
    pub fn new(cfg: MelConfig) -> Self {
        let n = cfg.n_fft;
        // torch.hann_window(n) is periodic.
        let window = (0..n).map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos()) as f32).collect();
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(n);
        Self { filters: mel_filters(&cfg), window, fft, cfg }
    }

    pub fn config(&self) -> &MelConfig {
        &self.cfg
    }

    /// `[n_mels][frames]` row-major log-mel of `audio` (16 kHz mono), `frames = 1 + len / hop`.
    pub fn compute(&self, audio: &[f32]) -> Vec<f32> {
        let cfg = &self.cfg;
        let n = cfg.n_fft;
        let bins = cfg.bins();
        let frames = cfg.frames(audio.len());
        let padded = pad_reflect(audio, n / 2, n / 2);
        let mut input = self.fft.make_input_vec();
        let mut spectrum = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();
        let mut mag = vec![0.0f32; bins];
        let mut out = vec![0.0f32; cfg.n_mels * frames];
        for f in 0..frames {
            let start = f * cfg.hop;
            for (i, v) in input.iter_mut().enumerate() {
                *v = padded[start + i] * self.window[i];
            }
            self.fft.process_with_scratch(&mut input, &mut spectrum, &mut scratch).expect("FFT sizes are fixed");
            for (m, c) in mag.iter_mut().zip(&spectrum) {
                *m = (c.re * c.re + c.im * c.im).sqrt();
            }
            for b in 0..cfg.n_mels {
                let row = &self.filters[b * bins..(b + 1) * bins];
                let v: f32 = row.iter().zip(&mag).map(|(w, m)| w * m).sum();
                out[b * frames + f] = v.max(cfg.clamp).ln();
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_follow_torch_stft_center() {
        let cfg = MelConfig::RMVPE;
        assert_eq!(cfg.frames(16_000), 101);
        let mel = MelSpectrogram::new(cfg).compute(&vec![0.0; 16_000]);
        assert_eq!(mel.len(), 128 * 101);
        // Silence sits at the clamp.
        assert!(mel.iter().all(|&v| (v - 1e-5f32.ln()).abs() < 1e-6));
    }

    #[test]
    fn a_tone_lights_its_own_band() {
        let cfg = MelConfig::RMVPE;
        let audio: Vec<f32> = (0..16_000).map(|i| (std::f32::consts::TAU * 1000.0 * i as f32 / 16_000.0).sin()).collect();
        let spec = MelSpectrogram::new(cfg);
        let mel = spec.compute(&audio);
        let frames = cfg.frames(audio.len());
        let f = frames / 2;
        let loudest = (0..cfg.n_mels).max_by(|&a, &b| mel[a * frames + f].total_cmp(&mel[b * frames + f])).unwrap();
        // The band whose centre is nearest 1 kHz.
        let filters = mel_filters(&cfg);
        let bin_1k = 1000 * cfg.n_fft / 16_000;
        let want = (0..cfg.n_mels).max_by(|&a, &b| filters[a * cfg.bins() + bin_1k].total_cmp(&filters[b * cfg.bins() + bin_1k])).unwrap();
        assert_eq!(loudest, want);
    }
}
