//! rustrvc-core against the Python pipeline's libraries (SciPy, librosa, NumPy, faiss,
//! torch's STFT and interpolation): `tests/fixtures/reference.json` and the faiss index
//! beside it come from `tests/fixtures/make_fixtures.py`.

use std::path::PathBuf;

use rustrvc_core::{dsp, f0, index::IvfFlat, mel, segment};
use serde_json::Value;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn reference() -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixtures().join("reference.json")).unwrap()).unwrap()
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn f32s(v: &Value) -> Vec<f32> {
    f64s(v).into_iter().map(|x| x as f32).collect()
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "lengths differ");
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

#[test]
fn filtfilt_matches_scipy() {
    let r = &reference()["filtfilt"];
    let got = dsp::highpass_filtfilt(&f32s(&r["input"])).unwrap();
    let err = max_abs_diff(&got, &f64s(&r["output"]));
    // The 48 Hz high-pass in (b, a) form has poles near 1: SciPy 1.16 and 1.18 differ from each
    // other by 4e-8 on this input, so agreement is judged at that scale.
    assert!(err < 1e-7, "max error {err}");
}

#[test]
fn mel_filters_match_librosa() {
    let r = &reference()["mel"];
    let cfg = mel::MelConfig::RMVPE;
    let w = mel::mel_filters(&cfg);
    let bins = cfg.bins();
    let sums: Vec<f64> = w.chunks_exact(bins).map(|row| row.iter().map(|&v| v as f64).sum()).collect();
    assert!(max_abs_diff(&sums, &f64s(&r["filterRowSums"])) < 1e-6);
    let row40: Vec<f64> = w[40 * bins..41 * bins].iter().map(|&v| v as f64).collect();
    assert!(max_abs_diff(&row40, &f64s(&r["filterRow40"])) < 1e-8);
}

#[test]
fn log_mel_matches_torch_and_librosa() {
    let r = &reference()["mel"];
    let audio = f32s(&r["input"]);
    let spec = mel::MelSpectrogram::new(mel::MelConfig::RMVPE);
    let got = spec.compute(&audio);
    let want: Vec<f64> = r["logMel"].as_array().unwrap().iter().flat_map(f64s).collect();
    let got: Vec<f64> = got.iter().map(|&v| v as f64).collect();
    let err = max_abs_diff(&got, &want);
    // log of f32 sums: agreement to ~1e-4 in the log domain (mel bins near the clamp are the loosest).
    assert!(err < 2e-3, "max error {err}");
}

#[test]
fn rmvpe_decode_matches_numpy() {
    let r = &reference()["rmvpeDecode"];
    let salience: Vec<f32> = r["salience"].as_array().unwrap().iter().flat_map(f32s).collect();
    let got: Vec<f64> = f0::rmvpe_decode(&salience, f0::RMVPE_THRESHOLD).iter().map(|&v| v as f64).collect();
    let want = f64s(&r["f0"]);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).abs() <= 1e-4 * w.max(1.0), "frame {i}: {g} vs {w}");
    }
}

#[test]
fn f0_post_processing_matches_numpy() {
    let r = &reference()["f0Post"];
    let p = f0::post_process(&f32s(&r["f0"]), r["semitones"].as_f64().unwrap());
    let coarse: Vec<i64> = r["coarse"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
    assert_eq!(p.coarse, coarse);
    let hz: Vec<f64> = p.hz.iter().map(|&v| v as f64).collect();
    assert!(max_abs_diff(&hz, &f64s(&r["hz"])) < 1e-3);
}

#[test]
fn change_rms_matches_librosa_and_torch() {
    let r = &reference()["changeRms"];
    let (n1, n2) = (r["inputLen"].as_u64().unwrap() as usize, r["outputLen"].as_u64().unwrap() as usize);
    let input: Vec<f32> = (0..n1).map(|k| ((k as f64 * 0.05).sin() * (0.05 + 0.55 * k as f64 / n1 as f64)) as f32).collect();
    let mut output: Vec<f32> = (0..n2).map(|k| ((k as f64 * 0.031).sin() * 0.3 * (1.0 + 0.5 * (k as f64 * 0.0001).sin())) as f32).collect();
    dsp::change_rms(&input, 16_000, &mut output, 40_000, r["rate"].as_f64().unwrap() as f32);
    let every = r["every"].as_u64().unwrap() as usize;
    let got: Vec<f64> = output.iter().step_by(every).map(|&v| v as f64).collect();
    let err = max_abs_diff(&got, &f64s(&r["mixed"]));
    assert!(err < 1e-5, "max error {err}");
}

#[test]
fn cut_points_match_numpy() {
    let r = &reference()["cutPoints"];
    let n = r["samples"].as_u64().unwrap() as usize;
    let audio: Vec<f64> = (0..n).map(|i| (i as f64 * 0.01).sin() * 0.5 * (1.2 + (i as f64 * 0.00013).sin())).collect();
    let cuts = segment::cut_points(&audio, &segment::Segmenting::SMALL);
    let want: Vec<usize> = r["cuts"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    assert_eq!(cuts, want);
}

#[test]
fn faiss_index_reads_and_searches_like_faiss() {
    let r = &reference()["index"];
    let idx = IvfFlat::read(&fixtures().join("rvc_ivf_flat.index")).unwrap();
    let dim = r["dim"].as_u64().unwrap() as usize;
    assert_eq!(idx.dim, dim);
    assert_eq!(idx.len(), r["ntotal"].as_u64().unwrap() as usize);
    assert_eq!(idx.nlist(), r["nlist"].as_u64().unwrap() as usize);
    assert_eq!(idx.nprobe, 1);
    let queries: Vec<Vec<f32>> = r["queries"].as_array().unwrap().iter().map(f32s).collect();
    for (q, (dists, neighbours)) in queries.iter().zip(r["distances"].as_array().unwrap().iter().zip(r["neighbours"].as_array().unwrap())) {
        let hits = idx.search(q, 8);
        let want_d = f64s(dists);
        let got_d: Vec<f64> = hits.iter().map(|h| h.0 as f64).collect();
        assert!(max_abs_diff(&got_d, &want_d) < 1e-4, "{got_d:?} vs {want_d:?}");
        for (h, n) in hits.iter().zip(neighbours.as_array().unwrap()) {
            assert_eq!(h.1, f32s(n).as_slice());
        }
    }
    let mut feats: Vec<f32> = queries.concat();
    idx.retrieve(&mut feats, r["rate"].as_f64().unwrap() as f32).unwrap();
    let want: Vec<f64> = r["features"].as_array().unwrap().iter().flat_map(f64s).collect();
    let got: Vec<f64> = feats.iter().map(|&v| v as f64).collect();
    assert!(max_abs_diff(&got, &want) < 1e-5);
}
