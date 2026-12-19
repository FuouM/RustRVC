//! `train/dataset/slicer2.py`: cuts a recording at its silences. RMS over
//! `win_size`-sample frames every `hop_size` samples; a quiet run long enough becomes a
//! cut at its quietest frame, keeping at most `max_sil_kept` of the silence.

/// `Slicer(sr, threshold, min_length, min_interval, hop_size, max_sil_kept)` with the
/// arguments converted to frames as its constructor does.
#[derive(Debug, Clone, Copy)]
pub struct Slicer {
    threshold: f64,
    hop_size: usize,
    win_size: usize,
    min_length: usize,
    min_interval: usize,
    max_sil_kept: usize,
}

/// Python's `round` (half to even) on a non-negative value.
fn round(x: f64) -> usize {
    x.round_ties_even() as usize
}

impl Slicer {
    /// `threshold` in dB; lengths in milliseconds.
    pub fn new(sr: u32, threshold: f64, min_length: f64, min_interval: f64, hop_size: f64, max_sil_kept: f64) -> Self {
        assert!(min_length >= min_interval && min_interval >= hop_size, "min_length >= min_interval >= hop_size");
        assert!(max_sil_kept >= hop_size, "max_sil_kept >= hop_size");
        let sr = sr as f64;
        let min_interval = sr * min_interval / 1000.0;
        let hop = round(sr * hop_size / 1000.0);
        Self {
            threshold: 10f64.powf(threshold / 20.0),
            hop_size: hop,
            win_size: round(min_interval).min(4 * hop),
            min_length: round(sr * min_length / 1000.0 / hop as f64),
            min_interval: round(min_interval / hop as f64),
            max_sil_kept: round(sr * max_sil_kept / 1000.0 / hop as f64),
        }
    }

    /// `train/preprocess.py`'s slicer: -42 dB, 1.5 s clips, 400 ms gaps, 15 ms hop, 500 ms kept.
    pub fn training(sr: u32) -> Self {
        Self::new(sr, -42.0, 1500.0, 400.0, 15.0, 500.0)
    }

    /// `Slicer.slice`: the chunks as sample ranges of `x`.
    pub fn slice(&self, x: &[f64]) -> Vec<std::ops::Range<usize>> {
        let n = x.len();
        if n <= self.min_length {
            return std::iter::once(0..n).collect();
        }
        let rms = get_rms(x, self.win_size, self.hop_size);
        let argmin = |a: usize, b: usize| -> usize {
            // np.argmin over rms[a..b]: the first minimum.
            let mut best = a;
            for i in a..b.min(rms.len()) {
                if rms[i] < rms[best] {
                    best = i;
                }
            }
            best
        };
        let mut tags: Vec<(usize, usize)> = Vec::new();
        let mut silence_start: Option<usize> = None;
        let mut clip_start = 0usize;
        let msk = self.max_sil_kept;
        for (i, &r) in rms.iter().enumerate() {
            if r < self.threshold {
                silence_start.get_or_insert(i);
                continue;
            }
            let Some(ss) = silence_start else { continue };
            let is_leading_silence = ss == 0 && i > msk;
            let need_slice_middle = i - ss >= self.min_interval && i - clip_start >= self.min_length;
            if !is_leading_silence && !need_slice_middle {
                silence_start = None;
                continue;
            }
            if i - ss <= msk {
                let pos = argmin(ss, i + 1);
                tags.push(if ss == 0 { (0, pos) } else { (pos, pos) });
                clip_start = pos;
            } else if i - ss <= msk * 2 {
                let pos = argmin(i - msk, ss + msk + 1);
                let pos_l = argmin(ss, ss + msk + 1);
                let pos_r = argmin(i - msk, i + 1);
                if ss == 0 {
                    tags.push((0, pos_r));
                    clip_start = pos_r;
                } else {
                    tags.push((pos_l.min(pos), pos_r.max(pos)));
                    clip_start = pos_r.max(pos);
                }
            } else {
                let pos_l = argmin(ss, ss + msk + 1);
                let pos_r = argmin(i - msk, i + 1);
                tags.push(if ss == 0 { (0, pos_r) } else { (pos_l, pos_r) });
                clip_start = pos_r;
            }
            silence_start = None;
        }
        let total = rms.len();
        if let Some(ss) = silence_start
            && total - ss >= self.min_interval
        {
            let end = total.min(ss + msk);
            let pos = argmin(ss, end + 1);
            tags.push((pos, total + 1));
        }
        if tags.is_empty() {
            return std::iter::once(0..n).collect();
        }
        let hop = self.hop_size;
        let range = |b: usize, e: usize| (b * hop).min(n)..(e * hop).min(n);
        let mut chunks = Vec::new();
        if tags[0].0 > 0 {
            chunks.push(range(0, tags[0].0));
        }
        for w in tags.windows(2) {
            chunks.push(range(w[0].1, w[1].0));
        }
        if tags[tags.len() - 1].1 < total {
            chunks.push(range(tags[tags.len() - 1].1, total));
        }
        chunks
    }
}

/// `get_rms(y, frame_length, hop_length)` (librosa's form with zero padding).
pub fn get_rms(x: &[f64], frame_length: usize, hop_length: usize) -> Vec<f64> {
    let pad = frame_length / 2;
    let len = x.len() + 2 * pad;
    if len < frame_length {
        return Vec::new();
    }
    let frames = (len - frame_length) / hop_length + 1;
    let at = |i: usize| -> f64 { if i < pad || i >= pad + x.len() { 0.0 } else { x[i - pad] } };
    (0..frames)
        .map(|f| {
            let s = f * hop_length;
            let power: f64 = (s..s + frame_length).map(|i| at(i) * at(i)).sum::<f64>() / frame_length as f64;
            power.sqrt()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_input_is_one_chunk() {
        let s = Slicer::training(40000);
        assert_eq!(s.slice(&vec![0.5; 1000]), vec![0..1000]);
    }

    #[test]
    fn cuts_at_a_long_silence() {
        let sr = 16000;
        let tone = |n: usize| (0..n).map(|i| (i as f64 * 0.05).sin() * 0.5).collect::<Vec<_>>();
        let mut x = tone(sr * 2);
        x.extend(vec![0.0; sr]);
        x.extend(tone(sr * 2));
        let chunks = Slicer::training(sr as u32).slice(&x);
        // slicer2.py on the same signal: chunks of 32640 and 40160 samples, the middle of
        // the gap dropped.
        assert_eq!(chunks, vec![0..32640, 39840..80000]);
    }
}
