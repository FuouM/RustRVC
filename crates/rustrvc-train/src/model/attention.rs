//! `infer/module/attentions.py`'s `Encoder`: self-attention with relative position
//! embeddings (window 10, shared by the heads), a convolutional feed-forward network,
//! post-layer norms. Dropout is 0 in every RVC config and is left out.

use burn::{
    module::{Module, Param},
    prelude::*,
    tensor::{Distribution, activation::softmax, ops::PadMode},
};

use super::layers::{Conv1d, Conv1dSpec, LayerNorm};

/// Relative positions each side (`window_size`).
const WINDOW: usize = 10;

/// `MultiHeadAttention(channels, channels, n_heads, window_size=10)`.
#[derive(Module, Debug)]
pub struct MultiHeadAttention {
    pub conv_q: Conv1d,
    pub conv_k: Conv1d,
    pub conv_v: Conv1d,
    pub conv_o: Conv1d,
    /// `[1, 2 * WINDOW + 1, k_channels]`.
    pub emb_rel_k: Param<Tensor<3>>,
    pub emb_rel_v: Param<Tensor<3>>,
    n_heads: usize,
    k_channels: usize,
}

impl MultiHeadAttention {
    pub fn new(channels: usize, n_heads: usize, device: &Device) -> Self {
        let k_channels = channels / n_heads;
        let std = (k_channels as f64).powf(-0.5);
        let rel = || Param::from_tensor(Tensor::random([1, 2 * WINDOW + 1, k_channels], Distribution::Normal(0.0, std), device));
        let conv = || Conv1dSpec::new(channels, channels, 1).init(device);
        Self { conv_q: conv(), conv_k: conv(), conv_v: conv(), conv_o: conv(), emb_rel_k: rel(), emb_rel_v: rel(), n_heads, k_channels }
    }

    /// `forward(x, x, attn_mask)` for self-attention; `mask` is `[b, 1, t, t]` (1 = keep).
    pub fn forward(&self, x: Tensor<3>, mask: Tensor<4>) -> Tensor<3> {
        let [b, d, t] = x.dims();
        let (h, kc) = (self.n_heads, self.k_channels);
        let split = |y: Tensor<3>| y.reshape([b, h, kc, t]).swap_dims(2, 3);
        let q = split(self.conv_q.forward(x.clone())) / (kc as f64).sqrt();
        let k = split(self.conv_k.forward(x.clone()));
        let v = split(self.conv_v.forward(x));
        let mut scores = q.clone().matmul(k.swap_dims(2, 3));
        let rel_k = relative_embeddings(self.emb_rel_k.val(), t);
        let rel_logits = q.matmul(rel_k.swap_dims(1, 2).unsqueeze_dim::<4>(0));
        scores = scores + relative_to_absolute(rel_logits);
        let scores = scores.mask_fill(mask.equal_elem(0.0), -1e4);
        let p = softmax(scores, 3);
        let rel_v = relative_embeddings(self.emb_rel_v.val(), t);
        let out = p.clone().matmul(v) + absolute_to_relative(p).matmul(rel_v.unsqueeze_dim::<4>(0));
        self.conv_o.forward(out.swap_dims(2, 3).reshape([b, d, t]))
    }
}

/// `_get_relative_embeddings`: the `2t - 1` embeddings for offsets `-(t-1)..=t-1`,
/// zero-padded beyond the window.
fn relative_embeddings(emb: Tensor<3>, t: usize) -> Tensor<3> {
    let pad = t.saturating_sub(WINDOW + 1);
    let start = (WINDOW + 1).saturating_sub(t);
    let padded = if pad > 0 { emb.pad([(pad, pad), (0, 0)], PadMode::Constant(0.0)) } else { emb };
    padded.narrow(1, start, 2 * t - 1)
}

/// `_relative_position_to_absolute_position`: `[b, h, t, 2t-1]` to `[b, h, t, t]`.
fn relative_to_absolute(x: Tensor<4>) -> Tensor<4> {
    let [b, h, t, _] = x.dims();
    let x = x.pad([(0, 1)], PadMode::Constant(0.0)).reshape([b, h, t * 2 * t]);
    let x = x.pad([(0, t - 1)], PadMode::Constant(0.0));
    x.reshape([b, h, t + 1, 2 * t - 1]).slice([0..b, 0..h, 0..t, t - 1..2 * t - 1])
}

/// `_absolute_position_to_relative_position`: `[b, h, t, t]` to `[b, h, t, 2t-1]`.
fn absolute_to_relative(x: Tensor<4>) -> Tensor<4> {
    let [b, h, t, _] = x.dims();
    let x = x.pad([(0, t - 1)], PadMode::Constant(0.0)).reshape([b, h, t * t + t * (t - 1)]);
    let x = x.pad([(t, 0)], PadMode::Constant(0.0));
    x.reshape([b, h, t, 2 * t]).slice([0..b, 0..h, 0..t, 1..2 * t])
}

/// `FFN(channels, channels, filter_channels, kernel_size)`: same-padded conv, ReLU, conv.
#[derive(Module, Debug)]
pub struct Ffn {
    pub conv_1: Conv1d,
    pub conv_2: Conv1d,
    kernel: usize,
}

impl Ffn {
    pub fn new(channels: usize, filter_channels: usize, kernel: usize, device: &Device) -> Self {
        Self {
            conv_1: Conv1dSpec::new(channels, filter_channels, kernel).init(device),
            conv_2: Conv1dSpec::new(filter_channels, channels, kernel).init(device),
            kernel,
        }
    }

    fn same_pad(&self, x: Tensor<3>) -> Tensor<3> {
        if self.kernel == 1 {
            return x;
        }
        x.pad([(((self.kernel - 1) / 2), self.kernel / 2)], PadMode::Constant(0.0))
    }

    pub fn forward(&self, x: Tensor<3>, mask: Tensor<3>) -> Tensor<3> {
        let y = self.conv_1.forward(self.same_pad(x * mask.clone()));
        let y = burn::tensor::activation::relu(y);
        self.conv_2.forward(self.same_pad(y * mask.clone())) * mask
    }
}

/// `attentions.Encoder`.
#[derive(Module, Debug)]
pub struct Encoder {
    pub attn_layers: Vec<MultiHeadAttention>,
    pub norm_layers_1: Vec<LayerNorm>,
    pub ffn_layers: Vec<Ffn>,
    pub norm_layers_2: Vec<LayerNorm>,
}

impl Encoder {
    pub fn new(hidden: usize, filter: usize, n_heads: usize, n_layers: usize, kernel: usize, device: &Device) -> Self {
        Self {
            attn_layers: (0..n_layers).map(|_| MultiHeadAttention::new(hidden, n_heads, device)).collect(),
            norm_layers_1: (0..n_layers).map(|_| LayerNorm::new(hidden, device)).collect(),
            ffn_layers: (0..n_layers).map(|_| Ffn::new(hidden, filter, kernel, device)).collect(),
            norm_layers_2: (0..n_layers).map(|_| LayerNorm::new(hidden, device)).collect(),
        }
    }

    /// `x`: `[b, hidden, t]`; `mask`: `[b, 1, t]`.
    pub fn forward(&self, x: Tensor<3>, mask: Tensor<3>) -> Tensor<3> {
        // attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1): [b, 1, t, t].
        let attn_mask = mask.clone().unsqueeze_dim::<4>(2) * mask.clone().unsqueeze_dim::<4>(3);
        let mut x = x * mask.clone();
        for (((attn, n1), ffn), n2) in self.attn_layers.iter().zip(&self.norm_layers_1).zip(&self.ffn_layers).zip(&self.norm_layers_2) {
            let y = attn.forward(x.clone(), attn_mask.clone());
            x = n1.forward(x + y);
            let y = ffn.forward(x.clone(), mask.clone());
            x = n2.forward(x + y);
        }
        x * mask
    }
}
