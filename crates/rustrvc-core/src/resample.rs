//! Band-limited resampling: resampy 0.2.2's Kaiser-windowed sinc (`kaiser_best` /
//! `kaiser_fast`), tabulated at 512 points per zero crossing and linearly
//! interpolated, padded to `ceil(len * to / from)` samples as librosa does.
//! Ported from Sabitori (`sabitori-core/src/resample.rs`, same author).
//!
//! RVC's Python pipeline resamples input to 16 kHz with FFmpeg and the output with
//! `librosa.resample` (soxr); this is the same class of filter, not those bits.

/// resampy 0.2.2's filters (its `data/<name>.npz` tables are this formula to 1e-10).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kaiser {
    Best,
    Fast,
}

impl Kaiser {
    /// (zero crossings, rolloff, β)
    fn params(self) -> (usize, f64, f64) {
        match self {
            Kaiser::Best => (64, 0.947_593_716_739_959_6, 14.769_656_459_379_492),
            Kaiser::Fast => (16, 0.85, 8.555_504_641_634_386),
        }
    }
}

/// resampy 0.2.2 `resample` for one channel, padded or trimmed to
/// `ceil(len * to / from)` as librosa does.
pub fn resampy(x: &[f32], from: u32, to: u32, filter: Kaiser) -> Vec<f32> {
    let ratio = to as f64 / from as f64;
    let table = KaiserTable::new(filter, ratio);
    resampy_with_table(x, ratio, &table, true)
}

/// resampy 0.2.2 `resample` for multiple channels sharing one [`KaiserTable`].
pub fn resampy_channels(channels: &[&[f32]], from: u32, to: u32, filter: Kaiser) -> Vec<Vec<f32>> {
    let ratio = to as f64 / from as f64;
    let table = &KaiserTable::new(filter, ratio);
    std::thread::scope(|s| {
        let jobs: Vec<_> = channels.iter().map(|&c| s.spawn(move || resampy_with_table(c, ratio, table, channels.len() == 1))).collect();
        jobs.into_iter().map(|j| j.join().expect("resample thread")).collect()
    })
}

fn resampy_with_table(x: &[f32], ratio: f64, table: &KaiserTable, full_threads: bool) -> Vec<f32> {
    // resampy produces int(len * ratio) samples; librosa's fix_length pads to the ceiling.
    let produced = (x.len() as f64 * ratio) as usize;
    let mut y = vec![0.0; (x.len() as f64 * ratio).ceil() as usize];
    let max_threads = if full_threads { (cpu_threads() / 2).max(1) } else { (cpu_threads() / 4).max(1) };
    table.apply(x, &mut y[..produced], ratio, max_threads);
    y
}

/// A resampy filter's half-window table and its forward differences.
struct KaiserTable {
    win: Vec<f64>,
    delta: Vec<f64>,
}

impl KaiserTable {
    /// Table entries per zero crossing.
    const TABLE: usize = 512;

    fn new(filter: Kaiser, ratio: f64) -> Self {
        let (zeros, rolloff, beta) = filter.params();
        let n = zeros * Self::TABLE;
        let i0_beta = bessel_i0(beta);
        // Downsampling scales the window by the ratio (resampy: `interp_win *= sample_ratio`).
        let gain = ratio.min(1.0);
        let win: Vec<f64> = (0..=n)
            .map(|k| {
                let x = rolloff * (k as f64 / Self::TABLE as f64);
                let sinc = if x == 0.0 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) };
                // Right half of a symmetric Kaiser window of 2n + 1 points.
                let u = k as f64 / n as f64;
                let taper = bessel_i0(beta * (1.0 - u * u).max(0.0).sqrt()) / i0_beta;
                rolloff * sinc * taper * gain
            })
            .collect();
        let mut delta = vec![0.0; win.len()];
        for k in 0..n {
            delta[k] = win[k + 1] - win[k];
        }
        Self { win, delta }
    }

    /// resampy 0.2 `resample_f`, one channel; accumulates in f32 like resampy on f32 input.
    fn apply(&self, x: &[f32], y: &mut [f32], ratio: f64, max_threads: usize) {
        if y.is_empty() {
            return;
        }
        let scale = ratio.min(1.0);
        let time_increment = 1.0 / ratio;
        let index_step = (scale * Self::TABLE as f64) as usize;
        let nwin = self.win.len();
        let n_orig = x.len();
        let parts = max_threads.clamp(1, y.len().div_ceil(PARALLEL_MIN).max(1));
        let len = y.len().div_ceil(parts).max(1);
        let run_chunk = |mut time_register: f64, part: &mut [f32]| {
            for out in part.iter_mut() {
                let n = time_register as usize;
                let mut acc = 0.0f32;
                // Left wing: x[n], x[n-1], ...
                let frac = scale * (time_register - n as f64);
                let index_frac = frac * Self::TABLE as f64;
                let offset = index_frac as usize;
                let eta = index_frac - offset as f64;
                let i_max = (n + 1).min((nwin - offset) / index_step);
                for i in 0..i_max {
                    let at = offset + i * index_step;
                    let weight = self.win[at] + eta * self.delta[at];
                    acc = (acc as f64 + weight * x[n - i] as f64) as f32;
                }
                // Right wing: x[n+1], x[n+2], ...
                let frac = scale - frac;
                let index_frac = frac * Self::TABLE as f64;
                let offset = index_frac as usize;
                let eta = index_frac - offset as f64;
                let k_max = (n_orig - n - 1).min((nwin - offset) / index_step);
                for k in 0..k_max {
                    let at = offset + k * index_step;
                    let weight = self.win[at] + eta * self.delta[at];
                    acc = (acc as f64 + weight * x[n + k + 1] as f64) as f32;
                }
                *out = acc;
                time_register += time_increment;
            }
        };
        if parts == 1 {
            run_chunk(0.0, y);
        } else {
            // resampy advances the time register by repeated addition; a chunk must start from that running sum
            // (not `start * time_increment`, which rounds differently), so replay the additions serially.
            let mut starts = Vec::with_capacity(parts);
            let mut time_register = 0.0f64;
            for i in 0..y.len() {
                if i % len == 0 {
                    starts.push(time_register);
                }
                time_register += time_increment;
            }
            std::thread::scope(|s| {
                for (part, &start) in y.chunks_mut(len).zip(&starts) {
                    s.spawn(move || run_chunk(start, part));
                }
            });
        }
    }
}

/// Output samples per thread below which a channel stays on one thread.
const PARALLEL_MIN: usize = 1 << 16;

fn cpu_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// Modified Bessel function of the first kind, order 0 (power series).
fn bessel_i0(x: f64) -> f64 {
    let q = x * x / 4.0;
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    while term > sum * 1e-17 {
        term *= q / (k * k);
        sum += term;
        k += 1.0;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(rate: u32, hz: f32, secs: f32) -> Vec<f32> {
        (0..(rate as f32 * secs) as usize).map(|i| (std::f32::consts::TAU * hz * i as f32 / rate as f32).sin() * 0.5).collect()
    }

    /// Splitting resampy across threads keeps resampy's running time register: bit-identical to one thread.
    #[test]
    fn resampy_threads_match_one_thread_exactly() {
        let x: Vec<f32> = (0..400_000).map(|i| ((i as f32 * 0.013).sin() + (i as f32 * 0.0007).cos()) * 0.5).collect();
        let ratio = 16_000.0 / 44_100.0;
        let table = KaiserTable::new(Kaiser::Best, ratio);
        let n = (x.len() as f64 * ratio) as usize;
        let (mut one, mut many) = (vec![0.0; n], vec![0.0; n]);
        table.apply(&x, &mut one, ratio, 1);
        table.apply(&x, &mut many, ratio, 7);
        assert!(one.iter().zip(&many).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    /// The rates RVC uses keep a 1 kHz tone (level and phase) away from the edges, at librosa's output length.
    #[test]
    fn resampy_keeps_a_tone() {
        for (from, to) in [(44_100, 16_000), (48_000, 16_000), (40_000, 44_100), (32_000, 48_000), (16_000, 40_000)] {
            let x = sine(from, 1000.0, 1.0);
            let want = sine(to, 1000.0, 1.0);
            for filter in [Kaiser::Best, Kaiser::Fast] {
                let y = resampy(&x, from, to, filter);
                assert_eq!(y.len(), to as usize, "{filter:?} {from}->{to}");
                let edge = to as usize / 20;
                let err = (edge..to as usize - edge).map(|i| (y[i] - want[i]).abs()).fold(0.0f32, f32::max);
                assert!(err < 2e-3, "{filter:?} {from}->{to}: max error {err}");
            }
        }
    }
}
