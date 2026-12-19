//! k-means for training a retrieval index: faiss' `Clustering` as `IndexIVF::train`
//! runs it (`train/train_index.py`'s `index.train(big_npy)`), and scikit-learn's
//! `MiniBatchKMeans` that the script runs first on feature sets above 200 000 frames.
//!
//! Both follow the reference's procedure, not its random numbers: faiss and
//! scikit-learn seed their own generators, so the centroids differ from theirs while
//! the index built on them is the same kind of index.

use crate::noise::splitmix64;

/// faiss `ClusteringParameters` as `IndexIVF` uses them.
#[derive(Debug, Clone, Copy)]
pub struct Clustering {
    /// Lloyd iterations (`niter`, 25).
    pub iterations: usize,
    /// Training set cap per centroid (`max_points_per_centroid`, 256): larger sets are
    /// subsampled to `k * 256` vectors.
    pub max_points_per_centroid: usize,
    /// faiss' default seed.
    pub seed: u64,
}

impl Default for Clustering {
    fn default() -> Self {
        Self { iterations: 25, max_points_per_centroid: 256, seed: 1234 }
    }
}

/// A small deterministic generator (splitmix64 over a counter).
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        splitmix64(self.0)
    }

    /// Uniform in `0..n`.
    pub(crate) fn below(&mut self, n: usize) -> usize {
        (((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64) * n as f64) as usize % n.max(1)
    }

    /// The first `take` entries of a random permutation of `0..n` (partial Fisher–Yates).
    pub(crate) fn sample(&mut self, n: usize, take: usize) -> Vec<usize> {
        let mut perm: Vec<usize> = (0..n).collect();
        for i in 0..take.min(n) {
            let j = i + self.below(n - i);
            perm.swap(i, j);
        }
        perm.truncate(take.min(n));
        perm
    }
}

fn l2(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// The nearest centroid of `v` (ties keep the lower number, as faiss' flat search does).
pub fn nearest(centroids: &[f32], dim: usize, v: &[f32]) -> (usize, f32) {
    let mut best = (0, f32::INFINITY);
    for (i, c) in centroids.chunks_exact(dim).enumerate() {
        let d = l2(v, c);
        if d < best.1 {
            best = (i, d);
        }
    }
    best
}

/// [`nearest`] for every row of `x`, spread over the cores.
pub fn assign(centroids: &[f32], dim: usize, x: &[f32]) -> Vec<(usize, f32)> {
    let rows = x.len() / dim;
    let mut out = vec![(0usize, 0f32); rows];
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let per = rows.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (part, xs) in out.chunks_mut(per).zip(x.chunks(per * dim)) {
            s.spawn(move || {
                for (o, v) in part.iter_mut().zip(xs.chunks_exact(dim)) {
                    *o = nearest(centroids, dim, v);
                }
            });
        }
    });
    out
}

/// faiss `Clustering::train`: `k` centroids of the rows of `x` (`[n][dim]`). Starts from
/// `k` distinct random rows, runs Lloyd iterations, and splits the largest cluster into
/// any cluster that empties (faiss `split_clusters`). `x` must hold at least `k` rows.
pub fn kmeans(x: &[f32], dim: usize, k: usize, params: &Clustering) -> Vec<f32> {
    let n = x.len() / dim;
    assert!(k >= 1 && n >= k, "k-means needs at least {k} vectors, got {n}");
    let mut rng = Rng::new(params.seed);
    // Subsample as faiss does when the set is larger than k * max_points_per_centroid.
    let cap = k.saturating_mul(params.max_points_per_centroid);
    let sub: Vec<f32>;
    let x = if n > cap {
        let mut rows = rng.sample(n, cap);
        rows.sort_unstable();
        sub = rows.iter().flat_map(|&r| x[r * dim..(r + 1) * dim].iter().copied()).collect();
        &sub[..]
    } else {
        x
    };
    let n = x.len() / dim;
    let mut centroids: Vec<f32> = rng.sample(n, k).iter().flat_map(|&r| x[r * dim..(r + 1) * dim].iter().copied()).collect();
    for _ in 0..params.iterations {
        let assigned = assign(&centroids, dim, x);
        let mut sums = vec![0f64; k * dim];
        let mut counts = vec![0usize; k];
        for (v, &(c, _)) in x.chunks_exact(dim).zip(&assigned) {
            counts[c] += 1;
            sums[c * dim..(c + 1) * dim].iter_mut().zip(v).for_each(|(s, &x)| *s += x as f64);
        }
        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f64;
                centroids[c * dim..(c + 1) * dim].iter_mut().zip(&sums[c * dim..(c + 1) * dim]).for_each(|(m, s)| *m = (s * inv) as f32);
            }
        }
        split_empty(&mut centroids, &mut counts, dim);
    }
    centroids
}

/// faiss `split_clusters`: each empty cluster takes a copy of the largest one, and the two
/// move apart by a relative 1/1024 in alternating directions.
fn split_empty(centroids: &mut [f32], counts: &mut [usize], dim: usize) {
    const EPS: f32 = 1.0 / 1024.0;
    for empty in 0..counts.len() {
        if counts[empty] != 0 {
            continue;
        }
        let (big, _) = counts.iter().enumerate().max_by_key(|&(i, &c)| (c, std::cmp::Reverse(i))).expect("clusters");
        if counts[big] < 2 {
            return;
        }
        for j in 0..dim {
            let v = centroids[big * dim + j];
            let (a, b) = if j % 2 == 0 { (1.0 + EPS, 1.0 - EPS) } else { (1.0 - EPS, 1.0 + EPS) };
            centroids[empty * dim + j] = v * a;
            centroids[big * dim + j] = v * b;
        }
        counts[empty] = counts[big] / 2;
        counts[big] -= counts[empty];
    }
}

/// scikit-learn `MiniBatchKMeans(n_clusters=k, batch_size, init="random")`'s centres:
/// random rows to start, then per-centre running means over random mini-batches,
/// stopping when the smoothed batch inertia has not improved for 10 batches
/// (`max_no_improvement`) or after `max_iter` passes' worth of batches.
pub fn minibatch_kmeans(x: &[f32], dim: usize, k: usize, batch: usize, seed: u64) -> Vec<f32> {
    const MAX_ITER: usize = 100;
    const MAX_NO_IMPROVEMENT: usize = 10;
    let n = x.len() / dim;
    assert!(k >= 1 && n >= k, "k-means needs at least {k} vectors, got {n}");
    let batch = batch.clamp(1, n);
    let mut rng = Rng::new(seed);
    let mut centroids: Vec<f32> = rng.sample(n, k).iter().flat_map(|&r| x[r * dim..(r + 1) * dim].iter().copied()).collect();
    let mut weights = vec![0f64; k];
    let steps = (MAX_ITER * n).div_ceil(batch);
    let (mut ewa, mut best, mut stale) = (None::<f64>, f64::INFINITY, 0usize);
    let alpha = (2.0 * batch as f64 / (n as f64 + 1.0)).min(1.0);
    let mut rows = vec![0f32; batch * dim];
    for _ in 0..steps {
        for r in rows.chunks_exact_mut(dim) {
            let i = rng.below(n);
            r.copy_from_slice(&x[i * dim..(i + 1) * dim]);
        }
        let assigned = assign(&centroids, dim, &rows);
        let inertia = assigned.iter().map(|a| a.1 as f64).sum::<f64>() / batch as f64;
        for (v, &(c, _)) in rows.chunks_exact(dim).zip(&assigned) {
            weights[c] += 1.0;
            let eta = (1.0 / weights[c]) as f32;
            centroids[c * dim..(c + 1) * dim].iter_mut().zip(v).for_each(|(m, &x)| *m += eta * (x - *m));
        }
        let smoothed = ewa.map_or(inertia, |e| e * (1.0 - alpha) + inertia * alpha);
        ewa = Some(smoothed);
        if smoothed < best {
            best = smoothed;
            stale = 0;
        } else {
            stale += 1;
            if stale >= MAX_NO_IMPROVEMENT {
                break;
            }
        }
    }
    centroids
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three well-separated blobs in 2-d.
    fn blobs() -> Vec<f32> {
        let mut rng = Rng::new(7);
        let mut x = Vec::new();
        for (cx, cy) in [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)] {
            for _ in 0..200 {
                let jitter = |r: &mut Rng| (r.below(1000) as f32 / 1000.0 - 0.5) * 0.5;
                x.extend([cx + jitter(&mut rng), cy + jitter(&mut rng)]);
            }
        }
        x
    }

    fn sorted_centres(c: &[f32]) -> Vec<(i32, i32)> {
        let mut v: Vec<(i32, i32)> = c.as_chunks::<2>().0.iter().map(|p| (p[0].round() as i32, p[1].round() as i32)).collect();
        v.sort();
        v
    }

    #[test]
    fn kmeans_finds_the_blobs() {
        let c = kmeans(&blobs(), 2, 3, &Clustering::default());
        assert_eq!(sorted_centres(&c), vec![(0, 0), (0, 10), (10, 0)]);
    }

    #[test]
    fn minibatch_finds_the_blobs() {
        let c = minibatch_kmeans(&blobs(), 2, 3, 64, 3);
        assert_eq!(sorted_centres(&c), vec![(0, 0), (0, 10), (10, 0)]);
    }

    #[test]
    fn empty_clusters_are_split() {
        // Two identical points and k = 2: one cluster empties after the first step.
        let x = [1.0f32, 1.0, 1.0, 1.0, 5.0, 5.0];
        let c = kmeans(&x, 2, 3, &Clustering { iterations: 3, ..Clustering::default() });
        assert!(c.iter().all(|v| v.is_finite()));
    }
}
