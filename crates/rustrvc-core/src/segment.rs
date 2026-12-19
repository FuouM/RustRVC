//! How `Pipeline.pipeline` cuts long audio: every `x_center` seconds it looks
//! `x_query` seconds either side for the quietest point (the smallest sum of |x| over
//! one 10 ms window) and cuts there; each piece is converted with `x_pad` seconds of
//! context on both sides, which is trimmed off the output.

use serde::{Deserialize, Serialize};

use crate::dsp::pad_reflect;

/// Samples per feature frame at 16 kHz (`Pipeline.window`).
pub const WINDOW: usize = 160;

/// `x_pad`, `x_query`, `x_center`, `x_max` in seconds (`Config.device_config`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Segmenting {
    pub pad: u32,
    pub query: u32,
    pub center: u32,
    pub max: u32,
}

impl Segmenting {
    /// The 6 GB fp16 setting.
    pub const LARGE: Segmenting = Segmenting { pad: 3, query: 10, center: 60, max: 65 };
    /// The fp32 setting, RVC's choice without half precision.
    pub const MEDIUM: Segmenting = Segmenting { pad: 1, query: 6, center: 38, max: 41 };
    /// Cards with 4 GB or less.
    pub const SMALL: Segmenting = Segmenting { pad: 1, query: 5, center: 30, max: 32 };
}

impl Default for Segmenting {
    fn default() -> Self {
        Self::MEDIUM
    }
}

/// Cut points (16 kHz sample positions in the unpadded audio) of `audio`, the
/// high-passed input. Empty when the audio is short enough to run in one piece.
pub fn cut_points(audio: &[f64], seg: &Segmenting) -> Vec<usize> {
    let sr = crate::audio::FEATURE_RATE as usize;
    let (t_query, t_center, t_max) = (sr * seg.query as usize, sr * seg.center as usize, sr * seg.max as usize);
    let padded = pad_reflect(audio, WINDOW / 2, WINDOW / 2);
    if padded.len() <= t_max {
        return Vec::new();
    }
    // audio_sum[j] = sum over i of |padded[j + i]|, accumulated in the order NumPy does
    // (one window offset at a time), so ties and the argmin come out the same.
    let n = audio.len();
    let mut sum = vec![0.0f64; n];
    for i in 0..WINDOW {
        for (s, v) in sum.iter_mut().zip(&padded[i..i + n]) {
            *s += v.abs();
        }
    }
    let mut cuts = Vec::new();
    let mut t = t_center;
    while t < n {
        let lo = t.saturating_sub(t_query);
        let hi = (t + t_query).min(n);
        if lo < hi {
            let window = &sum[lo..hi];
            let min = window.iter().copied().fold(f64::INFINITY, f64::min);
            let at = window.iter().position(|&v| v == min).unwrap_or(0);
            cuts.push(lo + at);
        }
        t += t_center;
    }
    cuts
}

/// One piece of the conversion, in 16 kHz samples of the reflect-padded audio
/// (`x_pad` seconds each side) and feature frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Piece {
    /// Sample range in the padded audio.
    pub start: usize,
    pub end: usize,
    /// Frame range of the pitch curve (computed once over the padded audio).
    pub frame_start: usize,
    /// `None`: to the end of the curve.
    pub frame_end: Option<usize>,
}

/// The pieces `Pipeline.pipeline` converts for `cuts` over `padded_len` samples of
/// padded audio, `pad` being `x_pad * 16000`. Each piece keeps `pad` samples of context
/// both sides, which [`trim_output`] removes from its output.
pub fn pieces(cuts: &[usize], padded_len: usize, pad: usize) -> Vec<Piece> {
    let mut out = Vec::with_capacity(cuts.len() + 1);
    let mut s = 0;
    let mut last = None;
    for &t in cuts {
        let t = t / WINDOW * WINDOW;
        out.push(Piece {
            start: s,
            end: (t + 2 * pad + WINDOW).min(padded_len),
            frame_start: s / WINDOW,
            frame_end: Some((t + 2 * pad) / WINDOW),
        });
        s = t;
        last = Some(t);
    }
    let start = last.unwrap_or(0);
    out.push(Piece { start, end: padded_len, frame_start: start / WINDOW, frame_end: None });
    out
}

/// `audio_opt[t_pad_tgt : -t_pad_tgt]`: drops `pad` output samples from both ends
/// (empty when the piece is shorter than both pads, as the slice is in NumPy).
pub fn trim_output(out: &[f32], pad: usize) -> &[f32] {
    if out.len() <= 2 * pad { &[] } else { &out[pad..out.len() - pad] }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_audio_is_one_piece() {
        let audio = vec![0.1; 16_000 * 10];
        assert!(cut_points(&audio, &Segmenting::MEDIUM).is_empty());
        let p = pieces(&[], 16_000 * 12, 16_000);
        assert_eq!(p, vec![Piece { start: 0, end: 16_000 * 12, frame_start: 0, frame_end: None }]);
    }

    #[test]
    fn cuts_land_on_the_quietest_window() {
        let sr = 16_000;
        let seg = Segmenting::SMALL; // cut every 30 s, look 5 s either side, one piece up to 32 s
        let mut audio: Vec<f64> = (0..sr * 70).map(|i| ((i as f64) * 0.01).sin() * 0.5).collect();
        // A silent stretch 2 s after the 30 s mark.
        let quiet = sr * 32;
        audio[quiet..quiet + 4000].iter_mut().for_each(|v| *v = 0.0);
        let cuts = cut_points(&audio, &seg);
        assert_eq!(cuts.len(), 2);
        assert!(cuts[0] >= quiet && cuts[0] + WINDOW <= quiet + 4000, "cut at {}", cuts[0]);
        let p = pieces(&cuts, audio.len() + 2 * sr, sr);
        assert_eq!(p.len(), 3);
        assert_eq!(p[0].start, 0);
        assert_eq!(p[1].start, cuts[0] / WINDOW * WINDOW);
        assert_eq!(p[2].frame_end, None);
    }

    #[test]
    fn trim_follows_numpy_slicing() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(trim_output(&x, 1), &[2.0, 3.0, 4.0]);
        assert!(trim_output(&x, 3).is_empty());
    }
}
