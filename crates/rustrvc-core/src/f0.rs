//! Pitch: RMVPE's salience decode (`RMVPE.decode`), and what the pipeline does with
//! the curve (`Pipeline.get_f0`): fill unvoiced frames by linear interpolation, shift
//! by semitones, and quantise to the 1–255 coarse pitch the synthesiser embeds.

/// Salience bins of RMVPE's output.
pub const RMVPE_BINS: usize = 360;
/// RMVPE's voicing threshold in the offline pipeline (`infer_from_audio(x, thred=0.03)`).
pub const RMVPE_THRESHOLD: f32 = 0.03;
/// RMVPE's network needs a multiple of this many frames (`mel2hidden` zero-pads).
pub const RMVPE_FRAME_MULTIPLE: usize = 32;

const F0_MIN: f64 = 50.0;
/// The cents of RMVPE's bin 0, as RMVPE writes it.
#[allow(clippy::excessive_precision)]
const CENTS_BIN0: f64 = 1997.3794084376191;
const F0_MAX: f64 = 1100.0;

/// Frames after `mel2hidden`'s padding of `frames` to the next multiple of 32.
pub fn rmvpe_padded_frames(frames: usize) -> usize {
    frames.div_ceil(RMVPE_FRAME_MULTIPLE).max(1) * RMVPE_FRAME_MULTIPLE
}

/// `cents_mapping`: `20 * arange(360) + 1997.3794084376191`, padded by 4 zeros on both sides.
fn cents_mapping() -> [f64; RMVPE_BINS + 8] {
    let mut m = [0.0; RMVPE_BINS + 8];
    for (i, v) in m[4..4 + RMVPE_BINS].iter_mut().enumerate() {
        *v = 20.0 * i as f64 + CENTS_BIN0;
    }
    m
}

/// `RMVPE.decode(hidden, thred)`: `salience` is `[frames][360]` row-major; each frame's
/// pitch is the salience-weighted mean of the cents around its peak (9 bins), 0 Hz when
/// the peak is at or below `threshold`.
pub fn rmvpe_decode(salience: &[f32], threshold: f32) -> Vec<f32> {
    let mapping = cents_mapping();
    salience
        .as_chunks::<RMVPE_BINS>()
        .0
        .iter()
        .map(|row| {
            // np.argmax: the first maximum.
            let (center, &peak) = row.iter().enumerate().fold((0, &row[0]), |best, (i, v)| if *v > *best.1 { (i, v) } else { best });
            if peak <= threshold {
                return 0.0;
            }
            let center = center + 4;
            let (mut product, mut weight) = (0.0f64, 0.0f64);
            for k in center - 4..center + 5 {
                let s = if (4..4 + RMVPE_BINS).contains(&k) { row[k - 4] as f64 } else { 0.0 };
                product += s * mapping[k];
                weight += s;
            }
            let cents = product / weight;
            let f0 = 10.0 * 2f64.powf(cents / 1200.0);
            if f0 == 10.0 { 0.0 } else { f0 as f32 }
        })
        .collect()
}

/// Pitch curves for the synthesiser: `coarse` (1–255, its embedding index) and `hz`
/// (the shifted curve that drives the NSF source).
#[derive(Debug, Clone, PartialEq)]
pub struct Pitch {
    pub coarse: Vec<i64>,
    pub hz: Vec<f32>,
}

impl Pitch {
    /// Keeps the first `frames` frames.
    pub fn truncate(&mut self, frames: usize) {
        self.coarse.truncate(frames);
        self.hz.truncate(frames);
    }

    /// Frames `start..end` (`None`: to the end), clamped to the curve.
    pub fn frames(&self, start: usize, end: Option<usize>) -> Pitch {
        let end = end.unwrap_or(self.coarse.len()).min(self.coarse.len());
        let start = start.min(end);
        Pitch { coarse: self.coarse[start..end].to_vec(), hz: self.hz[start..end].to_vec() }
    }
}

/// `np.interp` over the unvoiced (0 Hz) frames: each takes the line between its voiced
/// neighbours, the edges take the nearest voiced value. With no voiced frame at all the
/// curve stays at 0 (NumPy raises there and the pipeline keeps the zeros).
pub fn fill_unvoiced(f0: &mut [f64]) {
    let voiced: Vec<usize> = (0..f0.len()).filter(|&i| f0[i] != 0.0).collect();
    let (Some(&first), Some(&last)) = (voiced.first(), voiced.last()) else { return };
    let mut next = 0;
    for i in 0..f0.len() {
        if f0[i] != 0.0 {
            continue;
        }
        f0[i] = if i < first {
            f0[first]
        } else if i > last {
            f0[last]
        } else {
            while voiced[next + 1] < i {
                next += 1;
            }
            let (a, b) = (voiced[next], voiced[next + 1]);
            let t = (i - a) as f64 / (b - a) as f64;
            f0[a] + t * (f0[b] - f0[a])
        };
    }
}

/// `Pipeline.get_f0`'s post-processing of a pitch curve: unvoiced filled, shifted by
/// `semitones`, quantised on the mel scale between 50 and 1100 Hz to 1–255.
pub fn post_process(f0: &[f32], semitones: f64) -> Pitch {
    let mut f0: Vec<f64> = f0.iter().map(|&v| v as f64).collect();
    fill_unvoiced(&mut f0);
    let factor = 2f64.powf(semitones / 12.0);
    f0.iter_mut().for_each(|v| *v *= factor);
    let mel = |f: f64| 1127.0 * (1.0 + f / 700.0).ln();
    let (mel_min, mel_max) = (mel(F0_MIN), mel(F0_MAX));
    let coarse = f0
        .iter()
        .map(|&f| {
            let mut m = mel(f);
            if m > 0.0 {
                m = (m - mel_min) * 254.0 / (mel_max - mel_min) + 1.0;
            }
            m = m.clamp(1.0, 255.0);
            // np.rint: round half to even.
            m.round_ties_even() as i64
        })
        .collect();
    Pitch { coarse, hz: f0.iter().map(|&v| v as f32).collect() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_reads_the_peak_bin() {
        let mut row = vec![0.0f32; RMVPE_BINS];
        row[100] = 0.9;
        let f0 = rmvpe_decode(&row, RMVPE_THRESHOLD);
        let cents = 20.0 * 100.0 + CENTS_BIN0;
        let want = 10.0 * 2f64.powf(cents / 1200.0);
        assert!((f0[0] as f64 - want).abs() < 1e-3, "{} vs {want}", f0[0]);
        // Below the threshold: unvoiced.
        row[100] = 0.02;
        assert_eq!(rmvpe_decode(&row, RMVPE_THRESHOLD), vec![0.0]);
    }

    #[test]
    fn decode_at_the_edge_bins_uses_the_zero_padding() {
        let mut row = vec![0.0f32; RMVPE_BINS];
        row[0] = 0.5;
        row[1] = 0.5;
        let f0 = rmvpe_decode(&row, RMVPE_THRESHOLD)[0] as f64;
        let cents = CENTS_BIN0 + 10.0;
        assert!((f0 - 10.0 * 2f64.powf(cents / 1200.0)).abs() < 1e-3);
    }

    #[test]
    fn unvoiced_frames_follow_np_interp() {
        let mut f0 = vec![0.0, 0.0, 100.0, 0.0, 0.0, 200.0, 0.0];
        fill_unvoiced(&mut f0);
        let want = [100.0, 100.0, 100.0, 133.33333333333334, 166.66666666666669, 200.0, 200.0];
        for (g, w) in f0.iter().zip(want) {
            assert!((g - w).abs() < 1e-9, "{f0:?}");
        }
        let mut silent = vec![0.0; 4];
        fill_unvoiced(&mut silent);
        assert_eq!(silent, vec![0.0; 4]);
    }

    #[test]
    fn coarse_pitch_spans_1_to_255() {
        let p = post_process(&[0.0, 50.0, 1100.0, 5000.0], 0.0);
        // All unvoiced but 50/1100/5000 Hz: the leading 0 takes 50 Hz.
        assert_eq!(p.coarse, vec![1, 1, 255, 255]);
        let p = post_process(&[220.0], 12.0);
        assert!((p.hz[0] - 440.0).abs() < 1e-4);
        assert!(p.coarse[0] > 1 && p.coarse[0] < 255);
    }

    #[test]
    fn frame_ranges_clamp_to_the_curve() {
        let p = Pitch { coarse: vec![1, 2, 3, 4], hz: vec![10.0, 20.0, 30.0, 40.0] };
        assert_eq!(p.frames(1, Some(3)), Pitch { coarse: vec![2, 3], hz: vec![20.0, 30.0] });
        assert_eq!(p.frames(2, None), Pitch { coarse: vec![3, 4], hz: vec![30.0, 40.0] });
        assert_eq!(p.frames(3, Some(9)).coarse, vec![4]);
        assert!(p.frames(6, Some(5)).coarse.is_empty());
        let mut q = p.clone();
        q.truncate(2);
        assert_eq!(q, Pitch { coarse: vec![1, 2], hz: vec![10.0, 20.0] });
    }

    #[test]
    fn padded_frames_round_up_to_32() {
        assert_eq!(rmvpe_padded_frames(1), 32);
        assert_eq!(rmvpe_padded_frames(32), 32);
        assert_eq!(rmvpe_padded_frames(33), 64);
    }
}
