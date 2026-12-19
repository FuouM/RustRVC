//! rustrvc-train's dataset preparation against the code the WebUI runs:
//! `tests/fixtures/reference.json` comes from `tests/fixtures/make_fixtures.py`
//! (`train/dataset/slicer2.py`, upstream `PreProcess.pipeline`, SciPy's `butter` and
//! `lfilter`).

use std::path::PathBuf;

use rustrvc_core::noise::splitmix64;
use rustrvc_train::{filter, preprocess, slicer};
use serde_json::Value;

fn reference() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/reference.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "lengths differ");
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

/// The fixture's `speech_like`: tones with a little noise between quiet noise.
fn speech_like(sr: u32, layout: &[Value]) -> Vec<f64> {
    let mut out = Vec::new();
    for (k, part) in layout.iter().enumerate() {
        let (seconds, loud) = (part[0].as_f64().unwrap(), part[1].as_bool().unwrap());
        let n = (seconds * sr as f64) as usize;
        for i in 0..n {
            let bits = splitmix64((k as u64).wrapping_add(i as u64));
            let noise = (bits >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
            out.push(if loud {
                0.4 * (2.0 * std::f64::consts::PI * 220.0 * i as f64 / sr as f64).sin() + 0.1 * noise
            } else {
                0.001 * noise
            });
        }
    }
    out
}

#[test]
fn butter_matches_scipy() {
    let r = reference();
    for (sr, want) in r["butter"].as_object().unwrap() {
        let (b, a) = filter::butter_highpass(5, 48.0, sr.parse().unwrap());
        // Poles near 1: compare relative to the coefficients' size.
        assert!(max_abs_diff(&b, &f64s(&want["b"])) < 1e-12, "b at {sr}");
        assert!(max_abs_diff(&a, &f64s(&want["a"])) < 1e-12, "a at {sr}");
    }
}

#[test]
fn lfilter_matches_scipy() {
    let r = &reference()["lfilter"];
    let x: Vec<f32> = f64s(&r["input"]).iter().map(|&v| v as f32).collect();
    let got = filter::highpass(&x, r["sr"].as_u64().unwrap() as u32);
    // Poles near 1 make the (b, a) form sensitive: SciPy's own coefficients, read back
    // through JSON one ulp off, already move the output by 2e-6 over these 4000 samples.
    let err = max_abs_diff(&got, &f64s(&r["output"]));
    assert!(err < 1e-5, "max error {err}");
}

#[test]
fn rms_matches_slicer2() {
    let r = &reference()["rms"];
    let got = slicer::get_rms(&f64s(&r["input"]), r["frame"].as_u64().unwrap() as usize, r["hop"].as_u64().unwrap() as usize);
    assert!(max_abs_diff(&got, &f64s(&r["output"])) < 1e-12);
}

#[test]
fn slices_and_clips_match_the_python() {
    for case in reference()["slicer"].as_array().unwrap() {
        let sr = case["sr"].as_u64().unwrap() as u32;
        let audio = speech_like(sr, case["layout"].as_array().unwrap());
        let s = slicer::Slicer::training(sr);
        let chunks: Vec<[usize; 2]> = s.slice(&audio).iter().map(|r| [r.start, r.end]).collect();
        let want: Vec<[usize; 2]> =
            case["chunks"].as_array().unwrap().iter().map(|c| [c[0].as_u64().unwrap() as usize, c[1].as_u64().unwrap() as usize]).collect();
        assert_eq!(chunks, want, "chunks at {sr}");
        let clips: Vec<[usize; 3]> =
            preprocess::clip_ranges(&audio, &preprocess::Settings::new(sr), &s).into_iter().map(|(n, r)| [n, r.start, r.end]).collect();
        let want: Vec<[usize; 3]> = case["clips"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| [c[0].as_u64().unwrap() as usize, c[1].as_u64().unwrap() as usize, c[2].as_u64().unwrap() as usize])
            .collect();
        assert_eq!(clips, want, "clips at {sr}");
    }
}
