//! The synthesiser's noise, made reproducible: RVC draws `randn_like` for the flow's
//! prior (`z_p`) and the NSF source in every piece; RustRVC's exports take both as
//! inputs and this module fills them from a seed. Counter-based (SplitMix64 per sample,
//! Box–Muller), so any tool can rebuild the same noise with 64-bit integer arithmetic
//! (`converter/golden.py` does it in NumPy).

/// SplitMix64's output function.
pub fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Which noise of a piece.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stream {
    /// The flow prior, `[1, inter_channels, frames]`.
    Prior = 0,
    /// The NSF sine source, `[1, frames * hop, 1]`.
    Source = 1,
}

/// `n` standard normal samples for `stream` of piece `piece` under `seed`.
pub fn gaussian(seed: u64, piece: u64, stream: Stream, n: usize) -> Vec<f32> {
    let key =
        splitmix64(splitmix64(seed) ^ piece.wrapping_mul(0xD1B5_4A32_D192_ED03) ^ (stream as u64).wrapping_mul(0x8CB9_2BA7_2F3D_8DD7));
    (0..n as u64)
        .map(|i| {
            let a = splitmix64(key.wrapping_add(2 * i));
            let b = splitmix64(key.wrapping_add(2 * i + 1));
            // u1 in (0, 1], u2 in [0, 1).
            let u1 = ((a >> 11) + 1) as f64 / (1u64 << 53) as f64;
            let u2 = (b >> 11) as f64 / (1u64 << 53) as f64;
            ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
        })
        .collect()
}

/// A small deterministic generator (splitmix64 over a counter).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        splitmix64(self.0)
    }

    /// Uniform in `0..n`.
    pub fn below(&mut self, n: usize) -> usize {
        (((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64) * n as f64) as usize % n.max(1)
    }

    /// The first `take` entries of a random permutation of `0..n` (partial Fisher–Yates).
    pub fn sample(&mut self, n: usize, take: usize) -> Vec<usize> {
        let mut perm: Vec<usize> = (0..n).collect();
        self.partial_shuffle(&mut perm, take);
        perm.truncate(take.min(n));
        perm
    }

    /// Fisher–Yates over the whole slice.
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        self.partial_shuffle(v, v.len());
    }

    fn partial_shuffle<T>(&mut self, v: &mut [T], take: usize) {
        let n = v.len();
        for i in 0..take.min(n) {
            let j = i + self.below(n - i);
            v.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_reproducible_and_standard_normal() {
        let a = gaussian(7, 2, Stream::Prior, 200_000);
        assert_eq!(a, gaussian(7, 2, Stream::Prior, 200_000));
        assert_ne!(a[..100], gaussian(7, 2, Stream::Source, 100)[..]);
        assert_ne!(a[..100], gaussian(7, 3, Stream::Prior, 100)[..]);
        let n = a.len() as f64;
        let mean = a.iter().map(|&v| v as f64).sum::<f64>() / n;
        let var = a.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
        assert!(mean.abs() < 0.01 && (var - 1.0).abs() < 0.01, "mean {mean} var {var}");
    }

    #[test]
    fn splitmix_reference_values() {
        // SplitMix64 from state 0: the first outputs of the reference generator.
        assert_eq!(splitmix64(0), 0xE220_A839_7B1D_CDAF);
        assert_eq!(splitmix64(0x9E37_79B9_7F4A_7C15), 0x6E78_9E6A_A1B9_65F4);
    }

    #[test]
    fn shuffle_is_a_permutation() {
        let mut v: Vec<u32> = (0..50).collect();
        Rng::new(9).shuffle(&mut v);
        let mut s = v.clone();
        s.sort();
        assert_eq!(s, (0..50).collect::<Vec<_>>());
        assert_ne!(v, s);
        assert_eq!(Rng::new(9).sample(50, 50), Rng::new(9).sample(50, 50));
    }
}
