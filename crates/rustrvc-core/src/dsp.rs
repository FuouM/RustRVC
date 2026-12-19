//! Time-domain DSP of RVC's offline pipeline (`infer/vc/pipeline.py`): the 48 Hz
//! high-pass, NumPy's reflect padding, and the RMS envelope mix (`change_rms`).

use anyhow::{Result, ensure};

/// `scipy.signal.butter(N=5, Wn=48, btype="high", fs=16000)`, numerator.
const HIGHPASS_B: [f64; 6] =
    [0.9699606451838447, -4.849803225919223, 9.699606451838447, -9.699606451838447, 4.849803225919223, -0.9699606451838447];
/// Denominator of the same filter.
const HIGHPASS_A: [f64; 6] = [1.0, -4.939001819168364, 9.757863526739543, -9.639544849413458, 4.761506797356209, -0.9408236532054606];
/// `scipy.signal.lfilter_zi(b, a)` of the same filter.
const HIGHPASS_ZI: [f64; 5] = [-0.9699607413707367, 3.879842959615721, -5.81976443080129, 3.879842948235015, -0.9699607356787477];

/// `filtfilt`'s default edge length: `3 * max(len(a), len(b))`.
const FILTFILT_PADLEN: usize = 3 * 6;

/// `scipy.signal.lfilter` (direct form II transposed) with initial state `zi`, in place.
fn lfilter(b: &[f64; 6], a: &[f64; 6], x: &mut [f64], mut z: [f64; 5]) {
    for v in x.iter_mut() {
        let xi = *v;
        let y = b[0] * xi + z[0];
        for k in 0..4 {
            z[k] = b[k + 1] * xi + z[k + 1] - a[k + 1] * y;
        }
        z[4] = b[5] * xi - a[5] * y;
        *v = y;
    }
}

/// `scipy.signal.filtfilt(bh, ah, audio)` with RVC's 5th-order 48 Hz Butterworth
/// high-pass at 16 kHz (`padtype="odd"`, `padlen=18`, `method="pad"`). The result is
/// f64, as SciPy returns it; the pipeline keeps it in f64 until HuBERT.
pub fn highpass_filtfilt(x: &[f32]) -> Result<Vec<f64>> {
    let n = x.len();
    let edge = FILTFILT_PADLEN;
    ensure!(n > edge, "the input is too short to filter: {n} samples at 16 kHz (more than {edge} are needed)");
    let x: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    // odd_ext: 2*x[0] - x[edge..0], x, 2*x[-1] - x[-2..-edge-2]
    let mut ext = Vec::with_capacity(n + 2 * edge);
    ext.extend((1..=edge).rev().map(|i| 2.0 * x[0] - x[i]));
    ext.extend_from_slice(&x);
    ext.extend((1..=edge).map(|i| 2.0 * x[n - 1] - x[n - 1 - i]));
    let x0 = ext[0];
    lfilter(&HIGHPASS_B, &HIGHPASS_A, &mut ext, HIGHPASS_ZI.map(|z| z * x0));
    ext.reverse();
    let y0 = ext[0];
    lfilter(&HIGHPASS_B, &HIGHPASS_A, &mut ext, HIGHPASS_ZI.map(|z| z * y0));
    ext.reverse();
    Ok(ext[edge..edge + n].to_vec())
}

/// `np.pad(x, (left, right), mode="reflect")`: mirrored without repeating the edge
/// sample; pads longer than the signal reflect again, as NumPy does.
pub fn pad_reflect<T: Copy>(x: &[T], left: usize, right: usize) -> Vec<T> {
    let n = x.len();
    assert!(n > 0, "cannot reflect-pad an empty signal");
    if n == 1 {
        return vec![x[0]; left + n + right];
    }
    let period = 2 * (n - 1) as isize;
    let at = |i: isize| -> T {
        let mut m = i.rem_euclid(period);
        if m >= n as isize {
            m = period - m;
        }
        x[m as usize]
    };
    (-(left as isize)..(n + right) as isize).map(at).collect()
}

/// `librosa.feature.rms(y=x, frame_length, hop_length)` (centred, zero padding): one
/// value per hop, `1 + len / hop` values.
pub fn rms(x: &[f32], frame_length: usize, hop_length: usize) -> Vec<f64> {
    let half = frame_length / 2;
    let n_frames = 1 + x.len() / hop_length;
    let sample = |i: isize| -> f64 { if i < 0 || i as usize >= x.len() { 0.0 } else { x[i as usize] as f64 } };
    (0..n_frames)
        .map(|f| {
            let start = (f * hop_length) as isize - half as isize;
            let power: f64 = (0..frame_length as isize).map(|k| sample(start + k).powi(2)).sum::<f64>() / frame_length as f64;
            power.sqrt()
        })
        .collect()
}

/// `torch.nn.functional.interpolate(x[None, None], size=len, mode="linear")`
/// (`align_corners=False`).
pub fn interpolate_linear(x: &[f64], len: usize) -> Vec<f64> {
    let n = x.len();
    if n == 0 || len == 0 {
        return vec![0.0; len];
    }
    let scale = n as f64 / len as f64;
    (0..len)
        .map(|i| {
            let src = ((i as f64 + 0.5) * scale - 0.5).max(0.0);
            let i0 = (src.floor() as usize).min(n - 1);
            let i1 = (i0 + 1).min(n - 1);
            let w = src - i0 as f64;
            x[i0] * (1.0 - w) + x[i1] * w
        })
        .collect()
}

/// `change_rms(input, 16000, output, out_rate, rate)`: scales `output` toward the
/// loudness envelope of `input` (half-second RMS frames), `rate` = 1 keeps the output's
/// own envelope, 0 imposes the input's.
pub fn change_rms(input: &[f32], input_rate: u32, output: &mut [f32], output_rate: u32, rate: f32) {
    let frame = |sr: u32| ((sr / 2 * 2) as usize, (sr / 2) as usize);
    let (fl1, hop1) = frame(input_rate);
    let (fl2, hop2) = frame(output_rate);
    let rms1 = interpolate_linear(&rms(input, fl1, hop1), output.len());
    let rms2 = interpolate_linear(&rms(output, fl2, hop2), output.len());
    let rate = rate as f64;
    for ((o, &r1), &r2) in output.iter_mut().zip(&rms1).zip(&rms2) {
        let r2 = r2.max(1e-6);
        *o = (*o as f64 * (r1.powf(1.0 - rate) * r2.powf(rate - 1.0))) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflect_matches_numpy() {
        let x = [1, 2, 3, 4];
        // np.pad([1,2,3,4], (5, 6), mode="reflect")
        assert_eq!(pad_reflect(&x, 5, 6), vec![2, 3, 4, 3, 2, 1, 2, 3, 4, 3, 2, 1, 2, 3, 4]);
        assert_eq!(pad_reflect(&x, 0, 0), x.to_vec());
    }

    #[test]
    fn interpolate_linear_matches_torch() {
        // torch.nn.functional.interpolate(torch.tensor([[[0., 1., 4.]]]), size=7, mode="linear")
        let want = [0.0, 0.1428571429, 0.5714285714, 1.0, 2.2857142857, 3.5714285714, 4.0];
        let got = interpolate_linear(&[0.0, 1.0, 4.0], 7);
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-7, "{got:?}");
        }
    }

    #[test]
    fn highpass_removes_dc_and_keeps_voice_band() {
        let n = 16_000;
        let x: Vec<f32> = (0..n).map(|i| 0.5 + 0.25 * (std::f32::consts::TAU * 440.0 * i as f32 / 16_000.0).sin()).collect();
        let y = highpass_filtfilt(&x).unwrap();
        let mid = &y[4000..12_000];
        let mean = mid.iter().sum::<f64>() / mid.len() as f64;
        let peak = mid.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(mean.abs() < 1e-3, "DC left: {mean}");
        assert!((peak - 0.25).abs() < 5e-3, "440 Hz level: {peak}");
    }
}
