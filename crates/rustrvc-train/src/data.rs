//! The training set (`train/data_utils.py`): items from `filelist.txt`, bucketed by
//! length and batched (`DistributedBucketSampler` for one process), padded into a
//! [`Batch`] (`TextAudioCollateMultiNSFsid` / `TextAudioCollate`).
//!
//! Spectrograms are computed once per clip and kept beside it as `<clip>.spec.npy`
//! (the WebUI keeps `.spec.pt`).

use std::path::Path;

use anyhow::{Context, Result, ensure};
use burn::prelude::*;
use rustrvc_core::{audio, noise::Rng};

use crate::{
    config::Config,
    filelist::Entry,
    model::{
        Batch,
        mel::{self, StftSpec},
    },
    npy,
};

/// `get_labels`'s cap: at most 900 frames of features per item.
const MAX_FRAMES: usize = 900;
/// The sampler's length buckets (`os.path.getsize(wav) // (3 * hop)`).
const BOUNDARIES: [usize; 9] = [100, 200, 300, 400, 500, 600, 700, 800, 900];

/// One loaded clip, trimmed so every part has the same frame count.
#[derive(Debug, Clone)]
pub struct Item {
    /// `[bins][frames]` row-major.
    pub spec: Vec<f32>,
    /// `frames * hop` samples.
    pub wave: Vec<f32>,
    /// `[frames][dim]` row-major (features repeated to 10 ms frames).
    pub phone: Vec<f32>,
    pub pitch: Option<(Vec<i64>, Vec<f32>)>,
    pub speaker: i64,
    pub frames: usize,
}

/// The file list and what loading needs.
pub struct Dataset {
    entries: Vec<Entry>,
    /// Per entry, the sampler's length (from the WAV file's size).
    lengths: Vec<usize>,
    stft: StftSpec,
    sample_rate: u32,
    dim: usize,
}

impl Dataset {
    /// `TextAudioLoaderMultiNSFsid` / `TextAudioLoader`: entries and their lengths.
    pub fn new(entries: Vec<Entry>, cfg: &Config, dim: usize) -> Result<Self> {
        let hop = cfg.data.hop_length;
        let lengths = entries
            .iter()
            .map(|e| Ok(std::fs::metadata(&e.wav).with_context(|| format!("reading {}", e.wav.display()))?.len() as usize / (3 * hop)))
            .collect::<Result<Vec<_>>>()?;
        let stft = StftSpec { n_fft: cfg.data.filter_length, hop, win: cfg.data.win_length };
        Ok(Self { entries, lengths, stft, sample_rate: cfg.data.sampling_rate, dim })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// `get_audio_text_pair`.
    pub fn load(&self, i: usize) -> Result<Item> {
        let e = &self.entries[i];
        let decoded = audio::decode(&e.wav)?;
        ensure!(
            decoded.sample_rate == self.sample_rate,
            "{} is {} Hz, the config trains at {}",
            e.wav.display(),
            decoded.sample_rate,
            self.sample_rate
        );
        let wave = decoded.mono();
        let spec_path = spec_path(&e.wav);
        let bins = self.stft.bins();
        let spec = match npy::read(&spec_path).ok().filter(|a| a.shape() == [bins, self.stft.frames(wave.len())]) {
            Some(a) => a.into_f32(),
            None => {
                let s = mel::spectrogram(&wave, &self.stft);
                npy::write_f32(&spec_path, &[bins, self.stft.frames(wave.len())], &s)?;
                s
            }
        };
        let spec_frames = self.stft.frames(wave.len());
        let feats = npy::read(&e.features)?;
        ensure!(
            feats.shape().len() == 2 && feats.shape()[1] == self.dim,
            "{} has shape {:?}, expected [frames, {}]",
            e.features.display(),
            feats.shape(),
            self.dim
        );
        let feats = feats.into_f32();
        // np.repeat(phone, 2, axis=0), then at most 900 frames.
        let phone: Vec<f32> = feats.chunks_exact(self.dim).flat_map(|r| r.iter().chain(r).copied()).collect();
        let pitch = match &e.pitch {
            Some((coarse, hz)) => Some((npy::read(coarse)?.into_i64()?, npy::read(hz)?.into_f32())),
            None => None,
        };
        let mut frames = (phone.len() / self.dim).min(MAX_FRAMES).min(spec_frames);
        if let Some((c, h)) = &pitch {
            frames = frames.min(c.len()).min(h.len());
        }
        let hop = self.stft.hop;
        ensure!(wave.len() >= frames * hop, "{} is shorter than its features", e.wav.display());
        let spec = (0..bins).flat_map(|b| spec[b * spec_frames..b * spec_frames + frames].iter().copied()).collect();
        Ok(Item {
            spec,
            wave: wave[..frames * hop].to_vec(),
            phone: phone[..frames * self.dim].to_vec(),
            pitch: pitch.map(|(c, h)| (c[..frames].to_vec(), h[..frames].to_vec())),
            speaker: e.speaker,
            frames,
        })
    }
}

/// `DistributedBucketSampler(dataset, batch_size, boundaries)` for one process: items
/// whose length falls in `(100, 900]`, grouped by bucket; each bucket padded to whole
/// batches by repeating its own items.
pub struct BucketSampler {
    buckets: Vec<Vec<usize>>,
    batch_size: usize,
}

impl BucketSampler {
    pub fn new(lengths: &[usize], batch_size: usize) -> Self {
        let mut buckets = vec![Vec::new(); BOUNDARIES.len() - 1];
        for (i, &l) in lengths.iter().enumerate() {
            if let Some(b) = BOUNDARIES.windows(2).position(|w| w[0] < l && l <= w[1]) {
                buckets[b].push(i);
            }
        }
        buckets.retain(|b| !b.is_empty());
        Self { buckets, batch_size: batch_size.max(1) }
    }

    pub fn for_dataset(ds: &Dataset, batch_size: usize) -> Self {
        Self::new(&ds.lengths, batch_size)
    }

    /// Batches per epoch.
    pub fn len(&self) -> usize {
        self.buckets.iter().map(|b| b.len().div_ceil(self.batch_size)).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.buckets.is_empty()
    }

    /// The epoch's batches (`__iter__` with `set_epoch(epoch)`): shuffled within each
    /// bucket, padded, cut into batches, then the batches shuffled.
    pub fn batches(&self, epoch: u64, seed: u64) -> Vec<Vec<usize>> {
        let mut rng = Rng::new(seed ^ epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut batches = Vec::new();
        for bucket in &self.buckets {
            let order = rng.sample(bucket.len(), bucket.len());
            let padded_len = bucket.len().div_ceil(self.batch_size) * self.batch_size;
            let ids: Vec<usize> = (0..padded_len).map(|k| order[k % bucket.len()]).collect();
            batches.extend(ids.chunks(self.batch_size).map(|c| c.iter().map(|&i| bucket[i]).collect::<Vec<_>>()));
        }
        let order = rng.sample(batches.len(), batches.len());
        order.into_iter().map(|i| batches[i].clone()).collect()
    }
}

/// `TextAudioCollate*`: items sorted by spectrogram length (longest first), zero-padded.
pub fn collate(mut items: Vec<Item>, dim: usize, hop: usize, device: &Device) -> Batch {
    items.sort_by_key(|it| std::cmp::Reverse(it.frames));
    let b = items.len();
    let t = items[0].frames;
    let bins = items[0].spec.len() / t;
    let mut phone = vec![0f32; b * t * dim];
    let mut spec = vec![0f32; b * bins * t];
    let mut wave = vec![0f32; b * t * hop];
    let f0 = items[0].pitch.is_some();
    let (mut coarse, mut hz) = (vec![0i64; b * t], vec![0f32; b * t]);
    for (i, it) in items.iter().enumerate() {
        let n = it.frames;
        phone[i * t * dim..i * t * dim + n * dim].copy_from_slice(&it.phone);
        for k in 0..bins {
            spec[(i * bins + k) * t..(i * bins + k) * t + n].copy_from_slice(&it.spec[k * n..(k + 1) * n]);
        }
        wave[i * t * hop..i * t * hop + n * hop].copy_from_slice(&it.wave);
        if let Some((c, h)) = &it.pitch {
            coarse[i * t..i * t + n].copy_from_slice(c);
            hz[i * t..i * t + n].copy_from_slice(h);
        }
    }
    let f = |data: Vec<f32>, shape: [usize; 3]| {
        Tensor::<1>::from_data(TensorData::new(data, [shape.iter().product::<usize>()]), device).reshape(shape)
    };
    let sid: Vec<i64> = items.iter().map(|it| it.speaker).collect();
    Batch {
        phone: f(phone, [b, t, dim]),
        pitch: f0.then(|| Tensor::<1, Int>::from_data(TensorData::new(coarse, [b * t]), device).reshape([b, t])),
        pitchf: f0.then_some(hz),
        spec: f(spec, [b, bins, t]),
        lengths: items.iter().map(|it| it.frames).collect(),
        wave: f(wave, [b, 1, t * hop]),
        sid: Tensor::<1, Int>::from_data(TensorData::new(sid, [b]), device).reshape([b, 1]),
    }
}

/// The spectrogram's file beside a clip.
pub fn spec_path(wav: &Path) -> std::path::PathBuf {
    wav.with_extension("spec.npy")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_drop_out_of_range_items_and_pad() {
        let lengths = [50, 150, 160, 170, 450, 950];
        let s = BucketSampler::new(&lengths, 2);
        // 50 and 950 fall outside (100, 900]; bucket (100, 200] has 3 items -> 2 batches.
        assert_eq!(s.len(), 3);
        let batches = s.batches(1, 0);
        assert_eq!(batches.len(), 3);
        let mut seen: Vec<usize> = batches.concat();
        seen.sort();
        seen.dedup();
        assert_eq!(seen, vec![1, 2, 3, 4]);
        assert!(batches.iter().all(|b| b.len() == 2));
        assert_ne!(s.batches(1, 0), s.batches(2, 0), "epochs shuffle differently");
    }
}
