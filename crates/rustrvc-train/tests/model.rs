//! rustrvc-train's networks against the repo's PyTorch modules:
//! `tests/fixtures/model.json` from `tests/fixtures/make_model_fixtures.py`. Weights and
//! inputs come from the same formula on both sides; the fixture holds sampled outputs.

use std::path::PathBuf;

use burn::{
    module::{Module, ModuleVisitor, Param},
    prelude::*,
    tensor::Gradients,
};
use rustrvc_core::{catalog::Version, noise::splitmix64};
use rustrvc_train::{
    config::{Config, Rate},
    model::{
        Batch, Synthesizer, TrainNoise,
        discriminator::MultiPeriodDiscriminator,
        loss,
        mel::{self, MelLoss, StftSpec},
        slice_segments,
        weights::{self, Named, StateDict},
    },
};
use serde_json::Value;

fn reference() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/model.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn fnv1a(name: &str) -> u64 {
    name.bytes().fold(0xCBF29CE484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001B3))
}

/// The fixture's `uniform(name, n)`.
fn uniform(name: &str, n: usize) -> Vec<f32> {
    let h = fnv1a(name);
    (0..n).map(|i| ((splitmix64(h.wrapping_add(i as u64)) >> 11) as f64 / (1u64 << 53) as f64 - 0.5) as f32).collect()
}

/// The fixture's `fill(name, shape)`.
fn fill(name: &str, shape: &[usize]) -> Vec<f32> {
    let n: usize = shape.iter().product();
    let u = uniform(name, n);
    if name.ends_with("weight_g") {
        return u.iter().map(|v| v + 0.75).collect();
    }
    let fan = if shape.len() > 1 { (n / shape[0]).max(1) } else { 1 };
    let scale = (2.0 / (fan as f64).sqrt()) as f32;
    u.iter().map(|v| v * scale).collect()
}

fn filled<M: Module>(m: M) -> M {
    let sd: StateDict = weights::shapes(&m).into_iter().map(|(k, shape)| (k.clone(), Named { data: fill(&k, &shape), shape })).collect();
    let (m, report) = weights::load(m, &sd).unwrap();
    assert!(report.missing.is_empty() && report.unused.is_empty(), "{report:?}");
    m
}

fn tensor<const D: usize>(data: Vec<f32>, shape: [usize; D], device: &Device) -> Tensor<D> {
    Tensor::<1>::from_data(TensorData::new(data, [shape.iter().product::<usize>()]), device).reshape(shape)
}

fn values(t: Tensor<3>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap()
}

/// Checks `got` against a fixture `sample(...)`: the sampled values relative to the
/// tensor's mean |x|, and the shape.
fn check(what: &str, got: &[f32], shape: &[usize], want: &Value, tol: f64) {
    let want_shape: Vec<usize> = want["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    assert_eq!(shape, want_shape.as_slice(), "{what}: shape");
    let scale = want["meanAbs"].as_f64().unwrap().max(1e-12);
    let mut worst = 0f64;
    for (i, v) in want["idx"].as_array().unwrap().iter().zip(want["values"].as_array().unwrap()) {
        let (i, v) = (i.as_u64().unwrap() as usize, v.as_f64().unwrap());
        worst = worst.max((got[i] as f64 - v).abs() / scale);
    }
    assert!(worst < tol, "{what}: worst sampled error {worst:.2e} of mean |x| {scale:.3e}");
}

fn check3(what: &str, t: Tensor<3>, want: &Value, tol: f64) {
    let shape = t.dims().to_vec();
    check(what, &values(t), &shape, want, tol);
}

fn scalar(t: Tensor<1>) -> f64 {
    t.into_scalar::<f32>() as f64
}

fn close(what: &str, got: f64, want: &Value, tol: f64) {
    let want = want.as_f64().unwrap();
    assert!((got - want).abs() <= tol * want.abs().max(1e-6), "{what}: {got} vs {want}");
}

/// Gradients by PyTorch name.
struct GradsByName<'a> {
    grads: &'a Gradients,
    path: Vec<String>,
    out: StateDict,
}

impl ModuleVisitor for GradsByName<'_> {
    fn enter_module(&mut self, name: &str, _: &str) {
        self.path.push(name.into());
    }
    fn exit_module(&mut self, _: &str, _: &str) {
        self.path.pop();
    }
    fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
        if let Some(g) = p.val().grad(self.grads) {
            let shape = g.dims().to_vec();
            self.out.insert(
                weights::torch_name(&self.path.join(".")),
                Named { shape, data: g.into_data().convert::<f32>().try_into_vec().unwrap() },
            );
        }
    }
}

#[test]
fn generator_step_matches_pytorch() {
    let r = reference();
    let r = &r["generatorStep"];
    let device = test_device().autodiff();
    let cfg = Config::default_for(Version::V1, Rate::K40);
    let net = filled(Synthesizer::new(&cfg, Version::V1, true, &device));
    let lengths: Vec<usize> = r["lengths"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    let starts: Vec<usize> = r["starts"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    let (b, t, dim, bins) = (lengths.len(), *lengths.iter().max().unwrap(), 256, cfg.spec_channels());
    let seg = net.segment_frames();
    let hop = cfg.data.hop_length;
    let pitch: Vec<i64> = (0..b * t).map(|i| (splitmix64(fnv1a("input.pitch").wrapping_add(i as u64)) % 255 + 1) as i64).collect();
    let mut pitchf: Vec<f32> = uniform("input.pitchf", b * t).iter().map(|u| u * 400.0 + 300.0).collect();
    pitchf.iter_mut().enumerate().filter(|(i, _)| i % 7 == 3).for_each(|(_, v)| *v = 0.0);
    let batch = Batch {
        phone: tensor(uniform("input.phone", b * t * dim).iter().map(|v| v * 2.0).collect(), [b, t, dim], &device),
        pitch: Some(Tensor::<1, Int>::from_data(TensorData::new(pitch, [b * t]), &device).reshape([b, t])),
        pitchf: Some(pitchf),
        spec: tensor(uniform("input.spec", b * bins * t).iter().map(|v| v + 0.6).collect(), [b, bins, t], &device),
        lengths,
        wave: Tensor::zeros([b, 1, t * hop], &device),
        sid: Tensor::<1, Int>::from_data(TensorData::new(vec![0i64, 3], [2]), &device).reshape([2, 1]),
    };
    let noise = TrainNoise {
        z: tensor(uniform("noise.z", b * 192 * t).iter().map(|v| v * 3.4).collect(), [b, 192, t], &device),
        starts: starts.clone(),
        sine: uniform("noise.sine", b * seg * hop).iter().map(|v| v * 3.4).collect(),
    };
    let out = net.forward(&batch, &noise);
    check3("y_hat", out.y_hat.clone(), &r["y_hat"], 2e-3);
    check3("z_p", out.z_p.clone(), &r["z_p"], 1e-3);
    check3("m_p", out.m_p.clone(), &r["m_p"], 1e-3);
    check3("logs_p", out.logs_p.clone(), &r["logs_p"], 1e-3);
    check3("logs_q", out.logs_q.clone(), &r["logs_q"], 1e-3);

    let d = &cfg.data;
    let stft = StftSpec { n_fft: d.filter_length, hop: d.hop_length, win: d.win_length };
    let mel = MelLoss::new(stft, d.sampling_rate, d.n_mel_channels, d.mel_fmin, d.mel_fmax, &device);
    let y_mel = slice_segments(mel.spec_to_mel(batch.spec.clone()), &starts, seg);
    let y_hat_mel = mel.mel(out.y_hat);
    check3("y_mel", y_mel.clone(), &r["y_mel"], 1e-4);
    check3("y_hat_mel", y_hat_mel.clone(), &r["y_hat_mel"], 2e-3);
    let loss_mel = loss::l1(y_mel, y_hat_mel) * cfg.train.c_mel;
    let loss_kl = loss::kl(out.z_p, out.logs_q, out.m_p, out.logs_p, out.mask) * cfg.train.c_kl;
    close("loss_mel", scalar(loss_mel.clone()), &r["loss_mel"], 1e-3);
    close("loss_kl", scalar(loss_kl.clone()), &r["loss_kl"], 1e-3);

    let grads = (loss_mel + loss_kl).backward();
    let mut g = GradsByName { grads: &grads, path: Vec::new(), out: StateDict::new() };
    net.visit(&mut g);
    for (name, want) in r["grads"].as_object().unwrap() {
        let got = g.out.get(name).unwrap_or_else(|| panic!("no gradient for {name}"));
        check(&format!("grad {name}"), &got.data, &got.shape, want, 5e-3);
    }
}

#[test]
fn flow_reverse_matches_pytorch() {
    // Runs the forward step's flow output back through the flow; checked in the step test
    // via `z_p`, here only that reverse inverts forward.
    let device = test_device();
    let cfg = Config::default_for(Version::V1, Rate::K40);
    let net = filled(Synthesizer::new(&cfg, Version::V1, true, &device));
    let (b, t) = (2, 9);
    let z = tensor(uniform("x", b * 192 * t), [b, 192, t], &device);
    let mask = rustrvc_train::model::layers::sequence_mask(&[9, 6], t, &device);
    let g = tensor(uniform("g", b * 256), [b, 256, 1], &device);
    let fwd = net.flow.forward(z.clone() * mask.clone(), mask.clone(), g.clone(), false);
    let back = net.flow.forward(fwd, mask.clone(), g, true);
    let err = values((back - z * mask).abs()).into_iter().fold(0f32, f32::max);
    assert!(err < 1e-4, "reverse(forward(z)) differs by {err}");
}

#[test]
fn decoder_and_encoder_v2_match_pytorch() {
    let r = reference();
    let device = test_device();
    let cfg = Config::default_for(Version::V2, Rate::K48);
    let net = filled(Synthesizer::new(&cfg, Version::V2, false, &device));
    let sid = Tensor::<1, Int>::from_data(TensorData::new(vec![1i64, 2], [2]), &device).reshape([2, 1]);
    let g = net.emb_g.forward(sid).swap_dims(1, 2);
    let z = tensor(uniform("input.zdec", 2 * 192 * 12), [2, 192, 12], &device);
    check3("decoder", net.dec.forward(z, g, None), &r["decoderNoPitch"]["y"], 2e-3);
    let phone = tensor(uniform("input.phone768", 2 * 15 * 768), [2, 15, 768], &device);
    let s = net.enc_p.forward(phone, None, &[15, 11]);
    check3("enc_p m", s.m, &r["textEncoderV2"]["m"], 1e-3);
    check3("enc_p logs", s.logs, &r["textEncoderV2"]["logs"], 1e-3);
}

fn discriminators(v2: bool) {
    let r = reference();
    let r = &r[if v2 { "discV2" } else { "discV1" }];
    let device = test_device().autodiff();
    let disc = filled(MultiPeriodDiscriminator::new(v2, &device));
    let y = tensor(uniform("input.y", 2 * 3000), [2, 1, 3000], &device);
    let yh = tensor(uniform("input.yhat", 2 * 3000).iter().map(|v| v * 0.8).collect(), [2, 1, 3000], &device).require_grad();
    let out = disc.forward(y, yh.clone());
    for (i, (real, fake)) in out.real.iter().zip(&out.fake).enumerate() {
        let (rs, fs) = (real.dims().to_vec(), fake.dims().to_vec());
        check(&format!("real {i}"), &real.clone().into_data().convert::<f32>().try_into_vec::<f32>().unwrap(), &rs, &r["real"][i], 1e-3);
        check(&format!("fake {i}"), &fake.clone().into_data().convert::<f32>().try_into_vec::<f32>().unwrap(), &fs, &r["fake"][i], 1e-3);
        for (j, f) in out.fmap_real[i].iter().enumerate() {
            let sum = scalar(f.clone().sum());
            close(&format!("fmap {i}.{j}"), sum, &r["fmapSums"][i][j], 1e-3);
        }
    }
    let (loss_d, _, _) = loss::discriminator(&out.real, &out.fake);
    let (loss_g, _) = loss::generator(&out.fake);
    let loss_fm = loss::feature(&out.fmap_real, &out.fmap_fake);
    close("loss_d", scalar(loss_d), &r["loss_d"], 1e-3);
    close("loss_g", scalar(loss_g.clone()), &r["loss_g"], 1e-3);
    close("loss_fm", scalar(loss_fm.clone()), &r["loss_fm"], 1e-3);
    let grads = (loss_g + loss_fm).backward();
    let gy = yh.grad(&grads).expect("gradient of the generated audio");
    check3("grad y_hat", gy, &r["grad_yhat"], 5e-3);
}

#[test]
fn discriminator_v1_matches_pytorch() {
    discriminators(false);
}

#[test]
fn discriminator_v2_matches_pytorch() {
    discriminators(true);
}

#[test]
fn spectrogram_matches_pytorch() {
    let r = reference();
    let r = &r["spectrogram"];
    let n = r["n"].as_u64().unwrap() as usize;
    let w: Vec<f32> = uniform("input.wave", n).iter().map(|v| v * 1.2).collect();
    let s = StftSpec { n_fft: 2048, hop: 400, win: 2048 };
    let spec = mel::spectrogram(&w, &s);
    check("spectrogram", &spec, &[s.bins(), s.frames(n)], &r["spec"], 1e-4);
}

/// `RUSTRVC_TEST_DEVICE` (`cpu` by default; `wgpu` with `--features wgpu`), so the same
/// checks run on a GPU backend.
fn test_device() -> Device {
    rustrvc_train::device(&std::env::var("RUSTRVC_TEST_DEVICE").unwrap_or_else(|_| "cpu".into())).unwrap()
}
