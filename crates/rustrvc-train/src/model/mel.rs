//! `train/mel_processing.py`: the linear spectrogram the posterior encoder reads
//! (`spectrogram_torch`, computed once per clip on the CPU), librosa's Slaney mel
//! filters, and the log-mel of real and generated audio for the mel loss — the generated
//! side as a convolution with windowed DFT rows, so gradients flow through it on every
//! backend.

use std::f64::consts::{PI, TAU};

use burn::{
    prelude::*,
    tensor::{module::conv1d, ops::ConvOptions, ops::PadMode},
};
use realfft::RealFftPlanner;

/// `spectrogram_torch`'s floor inside the square root.
const MAG_FLOOR: f64 = 2e-7;
/// `dynamic_range_compression_torch`'s clip.
const LOG_FLOOR: f64 = 2e-6;

/// The STFT settings of a config's `data` section.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StftSpec {
    pub n_fft: usize,
    pub hop: usize,
    pub win: usize,
}

impl StftSpec {
    pub fn bins(&self) -> usize {
        self.n_fft / 2 + 1
    }

    /// Reflect padding each side: `(n_fft - hop) / 2`.
    pub fn pad(&self) -> usize {
        (self.n_fft - self.hop) / 2
    }

    /// Frames of `samples` after padding, uncentred: `(len + 2 pad - n_fft) / hop + 1`.
    pub fn frames(&self, samples: usize) -> usize {
        (samples + 2 * self.pad()).saturating_sub(self.n_fft) / self.hop + 1
    }

    /// `torch.hann_window(win)` (periodic), centred in `n_fft` as `torch.stft` does.
    fn window(&self) -> Vec<f64> {
        let left = (self.n_fft - self.win) / 2;
        (0..self.n_fft)
            .map(|i| if i < left || i >= left + self.win { 0.0 } else { 0.5 - 0.5 * (TAU * (i - left) as f64 / self.win as f64).cos() })
            .collect()
    }
}

/// `spectrogram_torch(y, n_fft, sr, hop, win, center=False)` on the CPU: `[bins][frames]`
/// row-major, `sqrt(re² + im² + 2e-7)`.
pub fn spectrogram(y: &[f32], s: &StftSpec) -> Vec<f32> {
    let pad = s.pad();
    let x: Vec<f64> = rustrvc_core::dsp::pad_reflect(y, pad, pad).iter().map(|&v| v as f64).collect();
    let frames = s.frames(y.len());
    let bins = s.bins();
    let window = s.window();
    let fft = RealFftPlanner::<f64>::new().plan_fft_forward(s.n_fft);
    let (mut input, mut out) = (fft.make_input_vec(), fft.make_output_vec());
    let mut spec = vec![0f32; bins * frames];
    for f in 0..frames {
        let start = f * s.hop;
        input.iter_mut().zip(&x[start..start + s.n_fft]).zip(&window).for_each(|((i, &v), &w)| *i = v * w);
        fft.process(&mut input, &mut out).expect("FFT sizes are fixed");
        for (b, c) in out.iter().enumerate() {
            spec[b * frames + f] = (c.re * c.re + c.im * c.im + MAG_FLOOR).sqrt() as f32;
        }
    }
    spec
}

fn hz_to_mel_slaney(f: f64) -> f64 {
    let (f_sp, min_log_hz) = (200.0 / 3.0, 1000.0);
    let min_log_mel = min_log_hz / f_sp;
    if f >= min_log_hz { min_log_mel + (f / min_log_hz).ln() / (6.4f64.ln() / 27.0) } else { f / f_sp }
}

fn mel_to_hz_slaney(m: f64) -> f64 {
    let (f_sp, min_log_hz) = (200.0 / 3.0, 1000.0);
    let min_log_mel = min_log_hz / f_sp;
    if m >= min_log_mel { min_log_hz * ((6.4f64.ln() / 27.0) * (m - min_log_mel)).exp() } else { f_sp * m }
}

/// `librosa.filters.mel(sr, n_fft, n_mels, fmin, fmax)` (Slaney scale and norm):
/// `[n_mels][n_fft / 2 + 1]`, computed in f64 and stored as f32 as librosa does.
pub fn mel_filters(sr: u32, n_fft: usize, n_mels: usize, fmin: f64, fmax: Option<f64>) -> Vec<f32> {
    let bins = n_fft / 2 + 1;
    let sr = sr as f64;
    let fmax = fmax.unwrap_or(sr / 2.0);
    let fft_freqs: Vec<f64> = (0..bins).map(|k| k as f64 * (sr / 2.0) / (bins - 1) as f64).collect();
    let (lo, hi) = (hz_to_mel_slaney(fmin), hz_to_mel_slaney(fmax));
    let pts: Vec<f64> = (0..n_mels + 2).map(|i| mel_to_hz_slaney(lo + (hi - lo) * i as f64 / (n_mels + 1) as f64)).collect();
    let mut w = vec![0f32; n_mels * bins];
    for i in 0..n_mels {
        let (a, b, c) = (pts[i], pts[i + 1], pts[i + 2]);
        let enorm = 2.0 / (c - a);
        for (k, &f) in fft_freqs.iter().enumerate() {
            let v = ((f - a) / (b - a)).min((c - f) / (c - b)).max(0.0) as f32;
            w[i * bins + k] = (v as f64 * enorm) as f32;
        }
    }
    w
}

/// The mel loss's transforms on one device.
#[derive(Debug, Clone)]
pub struct MelLoss {
    stft: StftSpec,
    /// `[n_mels, bins]`.
    basis: Tensor<2>,
    /// `[2 * bins, 1, n_fft]`: windowed cosine rows, then windowed negative sine rows.
    dft: Tensor<3>,
}

impl MelLoss {
    pub fn new(stft: StftSpec, sr: u32, n_mels: usize, fmin: f64, fmax: Option<f64>, device: &Device) -> Self {
        let bins = stft.bins();
        let basis = Tensor::<1>::from_data(TensorData::new(mel_filters(sr, stft.n_fft, n_mels, fmin, fmax), [n_mels * bins]), device)
            .reshape([n_mels, bins]);
        let window = stft.window();
        let n = stft.n_fft;
        let mut rows = vec![0f32; 2 * bins * n];
        for k in 0..bins {
            for (i, &w) in window.iter().enumerate() {
                // (k * i) mod n keeps the angle small for accuracy.
                let angle = 2.0 * PI * ((k * i) % n) as f64 / n as f64;
                rows[k * n + i] = (w * angle.cos()) as f32;
                rows[(bins + k) * n + i] = (-w * angle.sin()) as f32;
            }
        }
        let dft = Tensor::<1>::from_data(TensorData::new(rows, [2 * bins * n]), device).reshape([2 * bins, 1, n]);
        Self { stft, basis, dft }
    }

    /// `spec_to_mel_torch`: `log(max(basis @ spec, 2e-6))` of `[b, bins, frames]`.
    pub fn spec_to_mel(&self, spec: Tensor<3>) -> Tensor<3> {
        let b = spec.dims()[0];
        let basis = self.basis.clone().unsqueeze_dim::<3>(0).repeat_dim(0, b);
        basis.matmul(spec).clamp_min(LOG_FLOOR).log()
    }

    /// `mel_spectrogram_torch` of `[b, 1, samples]` audio, differentiable.
    pub fn mel(&self, y: Tensor<3>) -> Tensor<3> {
        let pad = self.stft.pad();
        let y = y.pad([(pad, pad)], PadMode::Reflect);
        let ri = conv1d(y, self.dft.clone(), None, ConvOptions::new([self.stft.hop], [0], [1], 1));
        let bins = self.stft.bins();
        let (re, im) = (ri.clone().narrow(1, 0, bins), ri.narrow(1, bins, bins));
        let spec = (re.powi_scalar(2) + im.powi_scalar(2)).add_scalar(MAG_FLOOR).sqrt();
        self.spec_to_mel(spec)
    }
}
