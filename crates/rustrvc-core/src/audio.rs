//! Audio input: decode any common container/codec (Symphonia), then bring it to
//! the engine format RVC's feature extractors expect: mono f32 at 16 kHz.
//! Decoding is ported from Sabitori (`sabitori-core/src/audio.rs`, same author).
//! RVC's Python `load_audio(file, 16000)` does the same with FFmpeg (`-ac 1 -ar 16000`).

use std::{fs::File, path::Path};

use anyhow::{Context, Result, bail, ensure};
use symphonia::core::{
    audio::SampleBuffer, codecs::DecoderOptions, errors::Error as SymError, formats::FormatOptions, io::MediaSourceStream,
    meta::MetadataOptions, probe::Hint,
};

use crate::resample::{self, Kaiser};

/// Sample rate of HuBERT and RMVPE input.
pub const FEATURE_RATE: u32 = 16_000;

/// File extensions (lower case) of the audio RustRVC picks up from folders and drops.
/// The app's frontend keeps the same list (`src/api.ts`).
pub const EXTENSIONS: [&str; 9] = ["wav", "flac", "mp3", "m4a", "ogg", "aac", "aiff", "aif", "opus"];

/// Decoded audio as it was in the file.
#[derive(Debug, Clone)]
pub struct Decoded {
    pub sample_rate: u32,
    /// One vector per channel.
    pub channels: Vec<Vec<f32>>,
}

/// Decodes the default audio track of `path`.
pub fn decode(path: &Path) -> Result<Decoded> {
    let mut channels: Vec<Vec<f32>> = Vec::new();
    let sample_rate = decode_each_with_hint(path, |n_ch, planar, n_frames| {
        if channels.is_empty() {
            let cap = n_frames.filter(|&n| n <= (1 << 28)).unwrap_or(0) as usize;
            channels = (0..n_ch).map(|_| Vec::with_capacity(cap)).collect();
        }
        let frames = planar.len() / n_ch;
        for (c, ch) in channels.iter_mut().enumerate() {
            ch.extend_from_slice(&planar[c * frames..(c + 1) * frames]);
        }
    })?;
    Ok(Decoded { sample_rate, channels })
}

/// Decodes the default audio track of `path` one packet at a time without
/// holding the file: `each(channels, planar)` gets every packet's samples,
/// channel after channel. Returns the sample rate.
pub fn decode_each(path: &Path, mut each: impl FnMut(usize, &[f32])) -> Result<u32> {
    decode_each_with_hint(path, |n_ch, planar, _| each(n_ch, planar))
}

fn decode_each_with_hint(path: &Path, mut each: impl FnMut(usize, &[f32], Option<u64>)) -> Result<u32> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions { enable_gapless: true, ..Default::default() }, &MetadataOptions::default())
        .with_context(|| format!("{}: unsupported or unreadable audio", path.display()))?;
    let mut format = probed.format;
    let track = format.default_track().with_context(|| format!("{}: no audio track", path.display()))?;
    let track_id = track.id;
    let params = track.codec_params.clone();
    let sample_rate = params.sample_rate.with_context(|| format!("{}: unknown sample rate", path.display()))?;
    let mut decoder = symphonia::default::get_codecs()
        .make(&params, &DecoderOptions::default())
        .with_context(|| format!("{}: unsupported codec", path.display()))?;

    let mut n_ch = 0;
    let mut total = 0u64;
    let mut buf: Option<SampleBuffer<f32>> = None;
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymError::ResetRequired) => bail!("{}: stream parameters change mid-file", path.display()),
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            // A corrupt frame is skipped, as every player does; the length is kept by the next frames.
            Err(SymError::DecodeError(_)) => continue,
            Err(e) => return Err(e).with_context(|| format!("decoding {}", path.display())),
        };
        let spec = *decoded.spec();
        if n_ch == 0 {
            n_ch = spec.channels.count();
        }
        ensure!(spec.channels.count() == n_ch, "{}: channel count changes mid-file", path.display());
        let sb = match &mut buf {
            Some(b) if b.capacity() >= decoded.capacity() => b,
            _ => buf.insert(SampleBuffer::new(decoded.capacity() as u64, spec)),
        };
        sb.copy_planar_ref(decoded);
        total += (sb.len() / n_ch) as u64;
        each(n_ch, sb.samples(), params.n_frames);
    }
    ensure!(total > 0, "{}: no audio samples", path.display());
    Ok(sample_rate)
}

impl Decoded {
    /// The average of every channel (FFmpeg's `-ac 1` downmix of mono and stereo).
    pub fn mono(&self) -> Vec<f32> {
        match self.channels.as_slice() {
            [] => Vec::new(),
            [m] => m.clone(),
            chs => {
                let n = chs.len() as f32;
                (0..chs[0].len()).map(|i| chs.iter().map(|c| c[i]).sum::<f32>() / n).collect()
            }
        }
    }

    pub fn len(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Mono resampled to `rate` (resampy `kaiser_best`).
pub fn resample(x: &[f32], from: u32, to: u32) -> Result<Vec<f32>> {
    ensure!(from > 0 && to > 0, "sample rates must be positive");
    if from == to {
        return Ok(x.to_vec());
    }
    Ok(resample::resampy(x, from, to, Kaiser::Best))
}

/// `load_audio(path, 16000)` followed by `vc_single`'s input normalisation: decoded,
/// downmixed, resampled to 16 kHz, and scaled down when its peak is above 0.95.
pub fn load_input(path: &Path) -> Result<Vec<f32>> {
    let decoded = decode(path)?;
    if decoded.channels.len() > 2 {
        bail!("{}: {}-channel audio; RustRVC converts mono or stereo input", path.display(), decoded.channels.len());
    }
    let mut x = resample(&decoded.mono(), decoded.sample_rate, FEATURE_RATE)?;
    normalize_peak(&mut x, 0.95);
    Ok(x)
}

/// Divides by `peak / limit` when the peak is above `limit` (`vc_single`: `audio /= max(|audio|) / 0.95`).
pub fn normalize_peak(x: &mut [f32], limit: f32) {
    let max = x.iter().fold(0.0f32, |m, v| m.max(v.abs())) / limit;
    if max > 1.0 {
        x.iter_mut().for_each(|v| *v /= max);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stereo_downmix_is_the_mean() {
        let d = Decoded { sample_rate: 16_000, channels: vec![vec![1.0, 0.0, -1.0], vec![0.0, 0.5, -1.0]] };
        assert_eq!(d.mono(), vec![0.5, 0.25, -1.0]);
    }

    #[test]
    fn peak_is_limited_to_095() {
        let mut x = vec![0.1, -1.9, 0.5];
        normalize_peak(&mut x, 0.95);
        assert!((x[1] + 0.95).abs() < 1e-6);
        let mut quiet = vec![0.1, -0.2];
        normalize_peak(&mut quiet, 0.95);
        assert_eq!(quiet, vec![0.1, -0.2]);
    }

    #[test]
    fn wav_round_trip_through_decode() {
        let dir = std::env::temp_dir().join(format!("rustrvc_audio_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tone.wav");
        let x: Vec<f32> = (0..48_000).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        crate::encode::write_mono(&path, &x, 48_000, crate::encode::OutputFormat::Wav { bits: 32 }).unwrap();
        let d = decode(&path).unwrap();
        assert_eq!(d.sample_rate, 48_000);
        assert_eq!(d.channels.len(), 1);
        assert_eq!(d.channels[0], x);
        let y = load_input(&path).unwrap();
        assert_eq!(y.len(), 16_000);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
