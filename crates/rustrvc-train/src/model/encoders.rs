//! The synthesiser's encoders and flow (`infer/module/models.py`, `modules.py`):
//! `TextEncoder` (`enc_p`), `PosteriorEncoder` (`enc_q`), `WN`, and
//! `ResidualCouplingBlock` (`flow`, mean-only couplings with flips between them).

use burn::{
    module::Module,
    prelude::*,
    tensor::activation::{sigmoid, tanh},
};

use super::{
    attention::Encoder,
    layers::{Conv1d, Conv1dSpec, Embedding, Linear, WnConv1d, leaky_relu, sequence_mask},
};

/// `TextEncoder(in_channels, out_channels, hidden, filter, n_heads, n_layers, kernel, f0)`.
#[derive(Module, Debug)]
pub struct TextEncoder {
    pub emb_phone: Linear,
    pub emb_pitch: Option<Embedding>,
    pub encoder: Encoder,
    pub proj: Conv1d,
    hidden: usize,
    out_channels: usize,
}

/// `(m, logs, mask)`, each `[b, c, t]` (mask `[b, 1, t]`).
pub struct Stats {
    pub m: Tensor<3>,
    pub logs: Tensor<3>,
    pub mask: Tensor<3>,
}

/// The shared shape of `enc_p` and `enc_q`.
#[derive(Debug, Clone, Copy)]
pub struct EncoderSpec {
    pub inter: usize,
    pub hidden: usize,
    pub filter: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub kernel: usize,
    pub gin: usize,
}

impl TextEncoder {
    pub fn new(in_channels: usize, s: &EncoderSpec, f0: bool, device: &Device) -> Self {
        Self {
            emb_phone: Linear::new(in_channels, s.hidden, device),
            emb_pitch: f0.then(|| Embedding::new(256, s.hidden, device)),
            encoder: Encoder::new(s.hidden, s.filter, s.n_heads, s.n_layers, s.kernel, device),
            proj: Conv1dSpec::new(s.hidden, s.inter * 2, 1).init(device),
            hidden: s.hidden,
            out_channels: s.inter,
        }
    }

    /// `phone`: `[b, t, in]`; `pitch`: `[b, t]` coarse pitch.
    pub fn forward(&self, phone: Tensor<3>, pitch: Option<Tensor<2, Int>>, lengths: &[usize]) -> Stats {
        let mut x = self.emb_phone.forward(phone);
        if let (Some(emb), Some(p)) = (&self.emb_pitch, pitch) {
            x = x + emb.forward(p);
        }
        let x = leaky_relu(x * (self.hidden as f64).sqrt(), 0.1).swap_dims(1, 2);
        let [b, _, t] = x.dims();
        let mask = sequence_mask(lengths, t, &x.device());
        let x = self.encoder.forward(x * mask.clone(), mask.clone());
        let stats = self.proj.forward(x) * mask.clone();
        let c = self.out_channels;
        Stats { m: stats.clone().narrow(1, 0, c), logs: stats.narrow(1, c, c), mask: mask.reshape([b, 1, t]) }
    }
}

/// `modules.WN`: dilated, gated residual convolutions with a speaker condition.
#[derive(Module, Debug)]
pub struct Wn {
    pub in_layers: Vec<WnConv1d>,
    pub res_skip_layers: Vec<WnConv1d>,
    pub cond_layer: WnConv1d,
    hidden: usize,
}

impl Wn {
    pub fn new(hidden: usize, kernel: usize, dilation_rate: usize, n_layers: usize, gin: usize, device: &Device) -> Self {
        let in_layers = (0..n_layers)
            .map(|i| {
                let d = dilation_rate.pow(i as u32);
                Conv1dSpec::new(hidden, 2 * hidden, kernel).dilation(d).padding((kernel * d - d) / 2).init_wn(device)
            })
            .collect();
        let res_skip_layers =
            (0..n_layers).map(|i| Conv1dSpec::new(hidden, if i + 1 < n_layers { 2 * hidden } else { hidden }, 1).init_wn(device)).collect();
        Self { in_layers, res_skip_layers, cond_layer: Conv1dSpec::new(gin, 2 * hidden * n_layers, 1).init_wn(device), hidden }
    }

    /// `x`: `[b, hidden, t]`; `g`: `[b, gin, 1]`.
    pub fn forward(&self, x: Tensor<3>, mask: Tensor<3>, g: Tensor<3>) -> Tensor<3> {
        let h = self.hidden;
        let n = self.in_layers.len();
        let g = self.cond_layer.forward(g);
        let mut x = x;
        let mut output = x.zeros_like();
        for (i, (in_layer, res_skip)) in self.in_layers.iter().zip(&self.res_skip_layers).enumerate() {
            let x_in = in_layer.forward(x.clone()) + g.clone().narrow(1, i * 2 * h, 2 * h);
            let acts = tanh(x_in.clone().narrow(1, 0, h)) * sigmoid(x_in.narrow(1, h, h));
            let rs = res_skip.forward(acts);
            if i + 1 < n {
                x = (x + rs.clone().narrow(1, 0, h)) * mask.clone();
                output = output + rs.narrow(1, h, h);
            } else {
                output = output + rs;
            }
        }
        output * mask
    }
}

/// `PosteriorEncoder(spec_channels, inter, hidden, 5, 1, 16, gin)`: linear spectrogram to
/// the latent `z`.
#[derive(Module, Debug)]
pub struct PosteriorEncoder {
    pub pre: Conv1d,
    pub enc: Wn,
    pub proj: Conv1d,
    out_channels: usize,
}

/// `(z, m, logs, mask)`.
pub struct Posterior {
    pub z: Tensor<3>,
    pub m: Tensor<3>,
    pub logs: Tensor<3>,
    pub mask: Tensor<3>,
}

impl PosteriorEncoder {
    pub fn new(spec_channels: usize, s: &EncoderSpec, device: &Device) -> Self {
        Self {
            pre: Conv1dSpec::new(spec_channels, s.hidden, 1).init(device),
            enc: Wn::new(s.hidden, 5, 1, 16, s.gin, device),
            proj: Conv1dSpec::new(s.hidden, s.inter * 2, 1).init(device),
            out_channels: s.inter,
        }
    }

    /// `y`: `[b, spec_channels, t]`; `eps`: standard normal noise of `z`'s shape.
    pub fn forward(&self, y: Tensor<3>, lengths: &[usize], g: Tensor<3>, eps: Tensor<3>) -> Posterior {
        let t = y.dims()[2];
        let mask = sequence_mask(lengths, t, &y.device());
        let x = self.pre.forward(y) * mask.clone();
        let x = self.enc.forward(x, mask.clone(), g);
        let stats = self.proj.forward(x) * mask.clone();
        let c = self.out_channels;
        let (m, logs) = (stats.clone().narrow(1, 0, c), stats.narrow(1, c, c));
        let z = (m.clone() + eps * logs.clone().exp()) * mask.clone();
        Posterior { z, m, logs, mask }
    }
}

/// `ResidualCouplingLayer(..., mean_only=True)`.
#[derive(Module, Debug)]
pub struct CouplingLayer {
    pub pre: Conv1d,
    pub enc: Wn,
    pub post: Conv1d,
    half: usize,
}

impl CouplingLayer {
    fn new(channels: usize, hidden: usize, gin: usize, device: &Device) -> Self {
        let half = channels / 2;
        let mut post = Conv1dSpec::new(hidden, half, 1).init(device);
        // `post` starts at zero so each coupling starts as the identity.
        post.weight = post.weight.map(|w| w.zeros_like());
        post.bias = post.bias.map(|b| b.map(|b| b.zeros_like()));
        Self { pre: Conv1dSpec::new(half, hidden, 1).init(device), enc: Wn::new(hidden, 5, 1, 3, gin, device), post, half }
    }

    fn shift(&self, x0: Tensor<3>, mask: Tensor<3>, g: Tensor<3>) -> Tensor<3> {
        let h = self.pre.forward(x0) * mask.clone();
        let h = self.enc.forward(h, mask.clone(), g);
        self.post.forward(h) * mask
    }

    fn forward(&self, x: Tensor<3>, mask: Tensor<3>, g: Tensor<3>, reverse: bool) -> Tensor<3> {
        let (x0, x1) = (x.clone().narrow(1, 0, self.half), x.narrow(1, self.half, self.half));
        let m = self.shift(x0.clone(), mask.clone(), g);
        let x1 = if reverse { (x1 - m) * mask } else { m + x1 * mask };
        Tensor::cat(vec![x0, x1], 1)
    }
}

/// `ResidualCouplingBlock(inter, hidden, 5, 1, 3, n_flows=4, gin)`. PyTorch numbers the
/// couplings 0, 2, 4, 6 (`Flip` sits between them); [`super::names`] maps the indices.
#[derive(Module, Debug)]
pub struct Flow {
    pub flows: Vec<CouplingLayer>,
}

impl Flow {
    pub fn new(channels: usize, hidden: usize, gin: usize, device: &Device) -> Self {
        Self { flows: (0..4).map(|_| CouplingLayer::new(channels, hidden, gin, device)).collect() }
    }

    /// `flow(z, mask, g)`, or with `reverse` the inference direction.
    pub fn forward(&self, x: Tensor<3>, mask: Tensor<3>, g: Tensor<3>, reverse: bool) -> Tensor<3> {
        let mut x = x;
        if reverse {
            for layer in self.flows.iter().rev() {
                x = layer.forward(x.flip([1]), mask.clone(), g.clone(), true);
            }
        } else {
            for layer in &self.flows {
                x = layer.forward(x, mask.clone(), g.clone(), false).flip([1]);
            }
        }
        x
    }
}
