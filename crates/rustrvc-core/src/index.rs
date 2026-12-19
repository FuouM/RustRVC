//! Feature retrieval: RVC's `added_*.index` files are faiss `IndexIVFFlat` (L2)
//! indexes, written by `faiss.write_index`. This reads them without faiss and runs the
//! same search (`index.search(feats, k=8)` with the stored `nprobe`), then blends the
//! neighbours as `Pipeline.vc` does: weights `1 / distance²`, normalised per frame.
//!
//! Format (faiss `impl/index_write.cpp`): `"IwFl"`, the index header, `nlist`,
//! `nprobe`, the coarse quantizer (an `"IxF2"` flat index), the direct map, then the
//! inverted lists (`"ilar"`, full or sparse sizes, each list's codes then ids).

use std::{
    fs::File,
    io::{BufReader, Read},
    path::Path,
};

use anyhow::{Context, Result, bail, ensure};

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
        Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn i64s(&mut self, n: usize) -> Result<Vec<i64>> {
        let mut raw = vec![0u8; n * 8];
        self.r.read_exact(&mut raw).context("the index file ends early")?;
        Ok(raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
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
}
