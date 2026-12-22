//! `MultiPeriodDiscriminator` (v1: periods 2, 3, 5, 7, 11, 17) and
//! `MultiPeriodDiscriminatorV2` (adds 23 and 37): one scale discriminator and one period
//! discriminator per period, all weight-normalised (`use_spectral_norm` is false in every
//! RVC config).

use burn::{module::Module, prelude::*, tensor::ops::PadMode};

use super::layers::{Conv1dSpec, WnConv1d, WnConv2d, leaky_relu};

const LRELU: f64 = 0.1;

/// `DiscriminatorS`.
#[derive(Module, Debug)]
pub struct ScaleDiscriminator {
    pub convs: Vec<WnConv1d>,
    pub conv_post: WnConv1d,
}

impl ScaleDiscriminator {
    fn new(device: &Device) -> Self {
        let c = |i, o, k, s, g, p| Conv1dSpec::new(i, o, k).stride(s).groups(g).padding(p).init_wn(device);
        Self {
            convs: vec![
                c(1, 16, 15, 1, 1, 7),
                c(16, 64, 41, 4, 4, 20),
                c(64, 256, 41, 4, 16, 20),
                c(256, 1024, 41, 4, 64, 20),
                c(1024, 1024, 41, 4, 256, 20),
                c(1024, 1024, 5, 1, 1, 2),
            ],
            conv_post: c(1024, 1, 3, 1, 1, 1),
        }
    }

    fn forward(&self, x: Tensor<3>, fmap: &mut Vec<Tensor<3>>) -> Tensor<2> {
        let mut x = x;
        for c in &self.convs {
            x = leaky_relu(c.forward(x), LRELU);
            fmap.push(x.clone());
        }
        let x = self.conv_post.forward(x);
        fmap.push(x.clone());
        x.flatten(1, 2)
    }
}

/// `DiscriminatorP(period)`: the waveform folded into `[t / period, period]` columns.
#[derive(Module, Debug)]
pub struct PeriodDiscriminator {
    pub convs: Vec<WnConv2d>,
    pub conv_post: WnConv2d,
    period: usize,
}

impl PeriodDiscriminator {
    fn new(period: usize, device: &Device) -> Self {
        let c = |i, o, s| WnConv2d::new(i, o, 5, s, 2, device);
        Self {
            convs: vec![c(1, 32, 3), c(32, 128, 3), c(128, 512, 3), c(512, 1024, 3), c(1024, 1024, 1)],
            conv_post: WnConv2d::new(1024, 1, 3, 1, 1, device),
            period,
        }
    }

    fn forward(&self, x: Tensor<3>, fmap: &mut Vec<Tensor<3>>) -> Tensor<2> {
        let [b, c, t] = x.dims();
        let p = self.period;
        let x = if !t.is_multiple_of(p) { x.pad([(0, p - t % p)], PadMode::Reflect) } else { x };
        let t = x.dims()[2];
        let mut x: Tensor<4> = x.reshape([b, c, t / p, p]);
        for conv in &self.convs {
            x = leaky_relu(conv.forward(x), LRELU);
            fmap.push(flat4(x.clone()));
        }
        let x = self.conv_post.forward(x);
        fmap.push(flat4(x.clone()));
        x.flatten(1, 3)
    }
}

/// Feature maps are compared elementwise only; keep them 3-d (`[b, c, h * w]`).
fn flat4(x: Tensor<4>) -> Tensor<3> {
    x.flatten(2, 3)
}

/// Every discriminator's logits and feature maps for the real and the generated batch.
pub struct DiscOutput {
    /// Per discriminator, `[b, n]` logits of the real audio.
    pub real: Vec<Tensor<2>>,
    pub fake: Vec<Tensor<2>>,
    /// Per discriminator, its layers' activations on the real audio.
    pub fmap_real: Vec<Vec<Tensor<3>>>,
    pub fmap_fake: Vec<Vec<Tensor<3>>>,
}

/// `MultiPeriodDiscriminator` / `MultiPeriodDiscriminatorV2`.
#[derive(Module, Debug)]
pub struct MultiPeriodDiscriminator {
    pub discriminators_s: ScaleDiscriminator,
    pub discriminators_p: Vec<PeriodDiscriminator>,
}

/// The period discriminators of v1 and v2.
pub fn periods(v2: bool) -> &'static [usize] {
    if v2 { &[2, 3, 5, 7, 11, 17, 23, 37] } else { &[2, 3, 5, 7, 11, 17] }
}

impl MultiPeriodDiscriminator {
    pub fn new(v2: bool, device: &Device) -> Self {
        Self {
            discriminators_s: ScaleDiscriminator::new(device),
            discriminators_p: periods(v2).iter().map(|&p| PeriodDiscriminator::new(p, device)).collect(),
        }
    }

    /// `net_d(y, y_hat)`: both batches go through each discriminator together.
    pub fn forward(&self, y: Tensor<3>, y_hat: Tensor<3>) -> DiscOutput {
        let b = y.dims()[0];
        let both = Tensor::cat(vec![y, y_hat], 0);
        let mut out = DiscOutput { real: Vec::new(), fake: Vec::new(), fmap_real: Vec::new(), fmap_fake: Vec::new() };
        let mut record = |logits: Tensor<2>, fmap: Vec<Tensor<3>>| {
            let halves = |t: Tensor<2>| (t.clone().narrow(0, 0, b), t.narrow(0, b, b));
            let (r, f) = halves(logits);
            out.real.push(r);
            out.fake.push(f);
            let (fr, ff): (Vec<_>, Vec<_>) = fmap.into_iter().map(|m| (m.clone().narrow(0, 0, b), m.narrow(0, b, b))).unzip();
            out.fmap_real.push(fr);
            out.fmap_fake.push(ff);
        };
        let mut fmap = Vec::new();
        let logits = self.discriminators_s.forward(both.clone(), &mut fmap);
        record(logits, fmap);
        for d in &self.discriminators_p {
            let mut fmap = Vec::new();
            let logits = d.forward(both.clone(), &mut fmap);
            record(logits, fmap);
        }
        out
    }
}
