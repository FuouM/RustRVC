//! Feature retrieval: RVC's `added_*.index` files are faiss `IndexIVFFlat` (L2)
//! indexes, written by `faiss.write_index`. This reads them without faiss and runs the
//! same search (`index.search(feats, k=8)` with the stored `nprobe`), then blends the
//! neighbours as `Pipeline.vc` does: weights `1 / distance²`, normalised per frame.
//!
//! Format (faiss `impl/index_write.cpp`): `"IwFl"`, the index header, `nlist`,
//! `nprobe`, the coarse quantizer (an `"IxF2"` flat index), the direct map, then the
//! inverted lists (`"ilar"`, full or sparse sizes, each list's codes then ids).
//!
//! Training writes the same format: [`IvfFlat::train`] and [`IvfFlat::add`] are
//! `train/train_index.py`'s `index.train` and `index.add`, [`IvfFlat::write`] its
//! `faiss.write_index`.

use std::{
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
};

use anyhow::{Context, Result, bail, ensure};

use crate::kmeans::{self, Clustering};

/// Neighbours RVC blends per frame.
pub const NEIGHBOURS: usize = 8;

/// An IVF-Flat index held in memory.
#[derive(Debug, Clone)]
pub struct IvfFlat {
    pub dim: usize,
    pub nprobe: usize,
    /// `[nlist][dim]` coarse centroids.
    centroids: Vec<f32>,
    /// Per list: vectors `[n][dim]` and their ids.
    lists: Vec<(Vec<f32>, Vec<i64>)>,
    ntotal: usize,
}

struct Reader<R: Read> {
    r: R,
}

impl<R: Read> Reader<R> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0u8; N];
        self.r.read_exact(&mut b).context("the index file ends early")?;
        Ok(b)
    }
    fn fourcc(&mut self) -> Result<[u8; 4]> {
        self.bytes::<4>()
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes::<1>()?[0])
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.bytes()?))
    }
    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn len(&mut self, what: &str, limit: u64) -> Result<usize> {
        let n = self.u64()?;
        ensure!(n <= limit, "implausible {what} count {n} in the index file");
        Ok(n as usize)
    }
    fn f32s(&mut self, n: usize) -> Result<Vec<f32>> {
        let mut raw = vec![0u8; n * 4];
        self.r.read_exact(&mut raw).context("the index file ends early")?;
        Ok(raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
    }
    fn i64s(&mut self, n: usize) -> Result<Vec<i64>> {
        let mut raw = vec![0u8; n * 8];
        self.r.read_exact(&mut raw).context("the index file ends early")?;
        Ok(raw.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)).collect())
    }
    fn skip(&mut self, n: usize) -> Result<()> {
        std::io::copy(&mut (&mut self.r).take(n as u64), &mut std::io::sink()).context("the index file ends early")?;
        Ok(())
    }

    /// `read_index_header`: (d, ntotal, metric).
    fn header(&mut self) -> Result<(usize, usize, i32)> {
        let d = self.i32()?;
        let ntotal = self.i64()?;
        ensure!((1..=1 << 20).contains(&d) && ntotal >= 0, "corrupt index header (d {d}, ntotal {ntotal})");
        self.i64()?;
        self.i64()?;
        self.u8()?; // is_trained
        let metric = self.i32()?;
        if metric > 1 {
            self.bytes::<4>()?; // metric_arg
        }
        Ok((d as usize, ntotal as usize, metric))
    }
}

/// `train/train_index.py`'s list count for `n` vectors:
/// `max(1, min(int(16 * sqrt(n)), n // 39))`.
pub fn ivf_lists(n: usize) -> usize {
    ((16.0 * (n as f64).sqrt()) as usize).min(n / 39).max(1)
}

/// Feature sets above this many frames are first reduced to [`REDUCED_CENTRES`]
/// mini-batch k-means centres (`train/train_index.py`).
pub const REDUCE_ABOVE: usize = 200_000;
/// See [`REDUCE_ABOVE`].
pub const REDUCED_CENTRES: usize = 10_000;

/// faiss' placeholder for the two unused header fields.
const HEADER_DUMMY: i64 = 1 << 20;

/// Upper bound for counts read from a file (vectors, list entries): 2^34.
const COUNT_LIMIT: u64 = 1 << 34;

impl IvfFlat {
    pub fn read(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        Self::read_from(BufReader::with_capacity(1 << 20, file)).with_context(|| format!("reading the faiss index {}", path.display()))
    }

    pub fn read_from(r: impl Read) -> Result<Self> {
        let mut r = Reader { r };
        let h = r.fourcc()?;
        match &h {
            b"IwFl" => {}
            b"IxF2" | b"IxFI" | b"IxFl" => bail!("a flat (non-IVF) index; RVC's added_*.index files are IVF-Flat"),
            other => {
                bail!("unsupported index type {:?}; RVC's added_*.index files are IVF-Flat (\"IwFl\")", String::from_utf8_lossy(other))
            }
        }
        let (dim, ntotal, metric) = r.header()?;
        ensure!(metric == 1, "the index uses metric {metric}; RVC indexes use L2");
        let nlist = r.len("list", COUNT_LIMIT)?;
        let nprobe = r.len("nprobe", COUNT_LIMIT)?.max(1);

        // Coarse quantizer: a flat L2 index of nlist centroids.
        let q = r.fourcc()?;
        ensure!(&q == b"IxF2", "unsupported coarse quantizer {:?}", String::from_utf8_lossy(&q));
        let (qd, qn, _) = r.header()?;
        ensure!(qd == dim && qn == nlist, "quantizer has {qn} x {qd} centroids, expected {nlist} x {dim}");
        let n_floats = r.len("centroid", COUNT_LIMIT)?;
        ensure!(n_floats == nlist * dim, "quantizer stores {n_floats} floats, expected {}", nlist * dim);
        let centroids = r.f32s(n_floats)?;

        // Direct map: type byte, an id array, and for type 2 (hashtable) a pair array.
        let dm_type = r.u8()?;
        let dm_len = r.len("direct map", COUNT_LIMIT)?;
        r.skip(dm_len * 8)?;
        if dm_type == 2 {
            let pairs = r.len("direct map", COUNT_LIMIT)?;
            r.skip(pairs * 16)?;
        }

        // Inverted lists.
        let il = r.fourcc()?;
        ensure!(&il == b"ilar", "unsupported inverted lists {:?}", String::from_utf8_lossy(&il));
        let il_nlist = r.len("list", COUNT_LIMIT)?;
        let code_size = r.len("code size", 1 << 24)?;
        ensure!(il_nlist == nlist, "inverted lists hold {il_nlist} lists, expected {nlist}");
        ensure!(code_size == dim * 4, "code size {code_size} is not {dim} f32s; not an IVF-Flat index");
        let list_type = r.fourcc()?;
        let mut sizes = vec![0usize; nlist];
        match &list_type {
            b"full" => {
                let n = r.len("list", COUNT_LIMIT)?;
                ensure!(n == nlist, "{n} list sizes for {nlist} lists");
                for s in &mut sizes {
                    *s = r.u64()? as usize;
                }
            }
            b"sprs" => {
                let n = r.len("list", COUNT_LIMIT)?;
                ensure!(n.is_multiple_of(2), "odd sparse size table");
                for _ in 0..n / 2 {
                    let (i, s) = (r.u64()? as usize, r.u64()? as usize);
                    ensure!(i < nlist, "sparse list number {i} out of range");
                    sizes[i] = s;
                }
            }
            other => bail!("unknown list layout {:?}", String::from_utf8_lossy(other)),
        }
        ensure!(sizes.iter().sum::<usize>() == ntotal, "lists hold {} vectors, the header says {ntotal}", sizes.iter().sum::<usize>());
        let mut lists = Vec::with_capacity(nlist);
        for &n in &sizes {
            if n == 0 {
                lists.push((Vec::new(), Vec::new()));
                continue;
            }
            let codes = r.f32s(n * dim)?;
            let ids = r.i64s(n)?;
            lists.push((codes, ids));
        }
        Ok(Self { dim, nprobe, centroids, lists, ntotal })
    }

    pub fn len(&self) -> usize {
        self.ntotal
    }

    /// `faiss.index_factory(dim, "IVF{nlist},Flat")` with `nprobe = 1`, trained on the
    /// rows of `x` (`[n][dim]`) by faiss' k-means ([`kmeans::kmeans`]); no vectors yet.
    pub fn train(dim: usize, nlist: usize, x: &[f32]) -> Result<Self> {
        ensure!(dim > 0 && x.len().is_multiple_of(dim), "{} values are not rows of {dim}", x.len());
        let n = x.len() / dim;
        ensure!(nlist >= 1 && n >= nlist, "{n} vectors cannot train {nlist} lists");
        let centroids = kmeans::kmeans(x, dim, nlist, &Clustering::default());
        Ok(Self { dim, nprobe: 1, centroids, lists: vec![(Vec::new(), Vec::new()); nlist], ntotal: 0 })
    }

    /// faiss `add`: each row of `x` joins its nearest centroid's list, with the next id.
    pub fn add(&mut self, x: &[f32]) -> Result<()> {
        let d = self.dim;
        ensure!(x.len().is_multiple_of(d), "{} values are not rows of {d}", x.len());
        for (v, (list, _)) in x.chunks_exact(d).zip(kmeans::assign(&self.centroids, d, x)) {
            let (codes, ids) = &mut self.lists[list];
            codes.extend_from_slice(v);
            ids.push(self.ntotal as i64);
            self.ntotal += 1;
        }
        Ok(())
    }

    /// `faiss.write_index` to `path`.
    pub fn write(&self, path: &Path) -> Result<()> {
        let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
        let mut w = BufWriter::with_capacity(1 << 20, file);
        self.write_to(&mut w).and_then(|()| Ok(w.flush()?)).with_context(|| format!("writing the faiss index {}", path.display()))
    }

    /// `faiss.write_index` (`write_index` for `IndexIVFFlat`, list sizes in full).
    pub fn write_to(&self, mut w: impl Write) -> Result<()> {
        let header = |w: &mut dyn Write, ntotal: usize| -> std::io::Result<()> {
            w.write_all(&(self.dim as i32).to_le_bytes())?;
            w.write_all(&(ntotal as i64).to_le_bytes())?;
            w.write_all(&HEADER_DUMMY.to_le_bytes())?;
            w.write_all(&HEADER_DUMMY.to_le_bytes())?;
            w.write_all(&[1])?; // is_trained
            w.write_all(&1i32.to_le_bytes()) // METRIC_L2
        };
        let u64s = |w: &mut dyn Write, v: u64| w.write_all(&v.to_le_bytes());
        let nlist = self.nlist();
        w.write_all(b"IwFl")?;
        header(&mut w, self.ntotal)?;
        u64s(&mut w, nlist as u64)?;
        u64s(&mut w, self.nprobe as u64)?;
        w.write_all(b"IxF2")?;
        header(&mut w, nlist)?;
        u64s(&mut w, self.centroids.len() as u64)?;
        self.centroids.iter().try_for_each(|v| w.write_all(&v.to_le_bytes()))?;
        w.write_all(&[0])?; // direct map: none
        u64s(&mut w, 0)?;
        w.write_all(b"ilar")?;
        u64s(&mut w, nlist as u64)?;
        u64s(&mut w, (self.dim * 4) as u64)?;
        w.write_all(b"full")?;
        u64s(&mut w, nlist as u64)?;
        self.lists.iter().try_for_each(|(_, ids)| u64s(&mut w, ids.len() as u64))?;
        for (codes, ids) in &self.lists {
            codes.iter().try_for_each(|v| w.write_all(&v.to_le_bytes()))?;
            ids.iter().try_for_each(|id| w.write_all(&id.to_le_bytes()))?;
        }
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self.ntotal == 0
    }

    pub fn nlist(&self) -> usize {
        self.lists.len()
    }

    /// faiss `search(x, k)` for one query: up to `k` `(distance², vector)` pairs,
    /// nearest first, from the `nprobe` lists whose centroids are nearest.
    pub fn search(&self, x: &[f32], k: usize) -> Vec<(f32, &[f32])> {
        let d = self.dim;
        // Coarse step: nprobe nearest centroids (ties keep the lower list number, as faiss' heap does in practice).
        let mut coarse: Vec<(f32, usize)> = self.centroids.chunks_exact(d).enumerate().map(|(i, c)| (l2(x, c), i)).collect();
        let probe = self.nprobe.min(coarse.len());
        coarse.select_nth_unstable_by(probe.saturating_sub(1), |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        coarse.truncate(probe);
        coarse.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut best: Vec<(f32, i64, &[f32])> = Vec::with_capacity(k + 1);
        for &(_, list) in &coarse {
            let (codes, ids) = &self.lists[list];
            for (v, &id) in codes.chunks_exact(d).zip(ids) {
                let dist = l2(x, v);
                if best.len() == k && dist >= best[k - 1].0 {
                    continue;
                }
                let at = best.partition_point(|b| b.0 <= dist);
                best.insert(at, (dist, id, v));
                best.truncate(k);
            }
        }
        best.into_iter().map(|(dist, _, v)| (dist, v)).collect()
    }

    /// `Pipeline.vc`'s retrieval for `frames` (`[n][dim]`, row-major): each frame becomes
    /// `rate * blend + (1 - rate) * frame`, `blend` being its neighbours weighted by
    /// `1 / distance²` (normalised). A frame whose nearest neighbour is at distance 0
    /// takes that neighbour.
    pub fn retrieve(&self, frames: &mut [f32], rate: f32) -> Result<()> {
        let d = self.dim;
        ensure!(frames.len().is_multiple_of(d), "features are {} values, not a multiple of the index dimension {d}", frames.len());
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let per = frames.len().div_ceil(d).div_ceil(threads).max(1) * d;
        std::thread::scope(|s| {
            for part in frames.chunks_mut(per) {
                s.spawn(move || {
                    let mut blend = vec![0.0f64; d];
                    for frame in part.chunks_exact_mut(d) {
                        let hits = self.search(frame, NEIGHBOURS);
                        if hits.is_empty() {
                            continue;
                        }
                        blend.iter_mut().for_each(|v| *v = 0.0);
                        if hits[0].0 == 0.0 {
                            blend.iter_mut().zip(hits[0].1).for_each(|(b, &v)| *b = v as f64);
                        } else {
                            let weights: Vec<f64> = hits.iter().map(|h| (1.0 / h.0 as f64).powi(2)).collect();
                            let total: f64 = weights.iter().sum();
                            for (w, h) in weights.iter().zip(&hits) {
                                let w = w / total;
                                blend.iter_mut().zip(h.1).for_each(|(b, &v)| *b += w * v as f64);
                            }
                        }
                        let rate = rate as f64;
                        for (f, b) in frame.iter_mut().zip(&blend) {
                            *f = (b * rate + (1.0 - rate) * *f as f64) as f32;
                        }
                    }
                });
            }
        });
        Ok(())
    }
}

fn l2(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Writes an IVF-Flat index the way faiss does (for tests without faiss).
    pub(crate) fn write_ivf_flat(dim: usize, nprobe: usize, centroids: &[f32], lists: &[Vec<(i64, Vec<f32>)>], sparse: bool) -> Vec<u8> {
        let mut out = Vec::new();
        let nlist = lists.len();
        let ntotal: usize = lists.iter().map(Vec::len).sum();
        let header = |out: &mut Vec<u8>, ntotal: usize| {
            out.extend((dim as i32).to_le_bytes());
            out.extend((ntotal as i64).to_le_bytes());
            out.extend((1i64 << 20).to_le_bytes());
            out.extend((1i64 << 20).to_le_bytes());
            out.push(1);
            out.extend(1i32.to_le_bytes());
        };
        out.extend(b"IwFl");
        header(&mut out, ntotal);
        out.extend((nlist as u64).to_le_bytes());
        out.extend((nprobe as u64).to_le_bytes());
        out.extend(b"IxF2");
        header(&mut out, nlist);
        out.extend((centroids.len() as u64).to_le_bytes());
        centroids.iter().for_each(|v| out.extend(v.to_le_bytes()));
        out.push(0);
        out.extend(0u64.to_le_bytes());
        out.extend(b"ilar");
        out.extend((nlist as u64).to_le_bytes());
        out.extend(((dim * 4) as u64).to_le_bytes());
        if sparse {
            out.extend(b"sprs");
            let pairs: Vec<(u64, u64)> =
                lists.iter().enumerate().filter(|(_, l)| !l.is_empty()).map(|(i, l)| (i as u64, l.len() as u64)).collect();
            out.extend(((pairs.len() * 2) as u64).to_le_bytes());
            for (i, n) in pairs {
                out.extend(i.to_le_bytes());
                out.extend(n.to_le_bytes());
            }
        } else {
            out.extend(b"full");
            out.extend((nlist as u64).to_le_bytes());
            lists.iter().for_each(|l| out.extend((l.len() as u64).to_le_bytes()));
        }
        for l in lists {
            for (_, v) in l {
                v.iter().for_each(|x| out.extend(x.to_le_bytes()));
            }
            for (id, _) in l {
                out.extend(id.to_le_bytes());
            }
        }
        out
    }

    fn sample() -> Vec<u8> {
        let centroids = [0.0, 0.0, 10.0, 10.0];
        let lists =
            vec![vec![(0, vec![0.0, 1.0]), (1, vec![1.0, 0.0]), (2, vec![-2.0, 0.0])], vec![(3, vec![10.0, 11.0]), (4, vec![9.0, 10.0])]];
        write_ivf_flat(2, 1, &centroids, &lists, false)
    }

    #[test]
    fn reads_and_searches_the_nearest_list() {
        let idx = IvfFlat::read_from(sample().as_slice()).unwrap();
        assert_eq!((idx.dim, idx.nprobe, idx.nlist(), idx.len()), (2, 1, 2, 5));
        let hits = idx.search(&[0.5, 0.0], 8);
        // nprobe 1: only list 0, so three hits.
        let dists: Vec<f32> = hits.iter().map(|h| h.0).collect();
        assert_eq!(dists, vec![0.25, 1.25, 6.25]);
        assert_eq!(hits[0].1, &[1.0, 0.0]);
    }

    #[test]
    fn sparse_lists_read_the_same() {
        let centroids = [0.0, 0.0, 10.0, 10.0, 50.0, 50.0];
        let lists = vec![vec![(0, vec![0.0, 1.0])], vec![], vec![(1, vec![50.0, 49.0])]];
        let idx = IvfFlat::read_from(write_ivf_flat(2, 1, &centroids, &lists, true).as_slice()).unwrap();
        assert_eq!(idx.search(&[49.0, 49.0], 8)[0].1, &[50.0, 49.0]);
    }

    #[test]
    fn retrieval_blends_by_inverse_square_distance() {
        let idx = IvfFlat::read_from(sample().as_slice()).unwrap();
        let mut frame = vec![0.5, 0.0];
        idx.retrieve(&mut frame, 1.0).unwrap();
        let w: Vec<f64> = [0.25f64, 1.25, 6.25].iter().map(|d| 1.0 / (d * d)).collect();
        let t: f64 = w.iter().sum();
        let want0 = (w[0] * 1.0 + w[1] * 0.0 + w[2] * -2.0) / t;
        let want1 = (w[0] * 0.0 + w[1] * 1.0 + w[2] * 0.0) / t;
        assert!((frame[0] as f64 - want0).abs() < 1e-6 && (frame[1] as f64 - want1).abs() < 1e-6, "{frame:?}");
        // Rate 0 keeps the frame.
        let mut kept = vec![0.5, 0.0];
        idx.retrieve(&mut kept, 0.0).unwrap();
        assert_eq!(kept, vec![0.5, 0.0]);
    }

    #[test]
    fn rejects_other_files() {
        assert!(IvfFlat::read_from(b"IxF2....".as_slice()).is_err());
        assert!(IvfFlat::read_from(b"PK\x03\x04".as_slice()).is_err());
    }

    #[test]
    fn writes_what_it_reads() {
        let bytes = sample();
        let idx = IvfFlat::read_from(bytes.as_slice()).unwrap();
        let mut out = Vec::new();
        idx.write_to(&mut out).unwrap();
        assert_eq!(out, bytes);
    }

    #[test]
    fn trains_adds_and_searches() {
        // Two clusters of four points.
        let x: Vec<f32> = [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [0.1, 0.1], [9.0, 9.0], [9.1, 9.0], [9.0, 9.1], [9.1, 9.1]].concat();
        let mut idx = IvfFlat::train(2, 2, &x).unwrap();
        idx.add(&x).unwrap();
        assert_eq!((idx.len(), idx.nlist(), idx.nprobe), (8, 2, 1));
        let hits = idx.search(&[9.05, 9.05], 8);
        assert_eq!(hits.len(), 4, "nprobe 1 sees one cluster");
        let mut out = Vec::new();
        idx.write_to(&mut out).unwrap();
        let back = IvfFlat::read_from(out.as_slice()).unwrap();
        assert_eq!(back.search(&[0.0, 0.0], 1)[0].1, &[0.0, 0.0]);
    }

    #[test]
    fn list_count_follows_train_index() {
        assert_eq!(ivf_lists(10), 1);
        assert_eq!(ivf_lists(3900), 100);
        // min(16 * sqrt(200000) = 7155, 200000 // 39 = 5128).
        assert_eq!(ivf_lists(200_000), 5128);
        assert_eq!(ivf_lists(10_000), 256);
    }
}
