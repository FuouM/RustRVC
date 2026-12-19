//! The layers RVC's networks are built from, with PyTorch's parameter names and layouts
//! so a `state_dict` maps onto them one to one: `Conv1d`/`Conv2d` (`weight`, `bias`),
//! the weight-normalised forms (`weight_g`, `weight_v`, `bias`, from
//! `torch.nn.utils.weight_norm`), `ConvTranspose1d`, `Linear`, `Embedding`, and the
//! channels-first `LayerNorm` of `infer/module/modules.py` (`gamma`, `beta`).
//!
//! Initial values follow PyTorch's defaults (uniform in ±1/√fan_in); training starts
//! from pretrained weights in practice.

use burn::{
    module::{Module, Param},
    prelude::*,
    tensor::{
        Distribution,
        module::{conv_transpose1d, conv1d, conv2d},
        ops::{ConvOptions, ConvTransposeOptions},
    },
};

/// `nn.init.kaiming_uniform_(a=√5)` and the bias rule: uniform in ±1/√fan_in.
fn uniform<const D: usize>(shape: [usize; D], fan_in: usize, device: &Device) -> Tensor<D> {
    let bound = 1.0 / (fan_in.max(1) as f64).sqrt();
    Tensor::random(shape, Distribution::Uniform(-bound, bound), device)
}

/// `weight_norm`'s `g` for `v`: the L2 norm over every dimension but the first.
fn norm_except_first<const D: usize>(v: Tensor<D>) -> Tensor<D> {
    let mut n = v.powi_scalar(2);
    for d in 1..D {
        n = n.sum_dim(d);
    }
    n.sqrt()
}

/// `torch._weight_norm(v, g, 0)`: `v * (g / ‖v‖)`, the norm over every dimension but the first.
pub fn weight_from_norm<const D: usize>(g: Tensor<D>, v: Tensor<D>) -> Tensor<D> {
    let n = norm_except_first(v.clone());
    v * (g / n)
}

/// `nn.Conv1d`.
#[derive(Module, Debug)]
pub struct Conv1d {
    pub weight: Param<Tensor<3>>,
    pub bias: Option<Param<Tensor<1>>>,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
}

/// Shape and placement of a 1-d convolution.
#[derive(Debug, Clone, Copy)]
pub struct Conv1dSpec {
    pub in_ch: usize,
    pub out_ch: usize,
    pub kernel: usize,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub groups: usize,
    pub bias: bool,
}

impl Conv1dSpec {
    pub fn new(in_ch: usize, out_ch: usize, kernel: usize) -> Self {
        Self { in_ch, out_ch, kernel, stride: 1, padding: 0, dilation: 1, groups: 1, bias: true }
    }
    pub fn stride(mut self, s: usize) -> Self {
        self.stride = s;
        self
    }
    pub fn padding(mut self, p: usize) -> Self {
        self.padding = p;
        self
    }
    pub fn dilation(mut self, d: usize) -> Self {
        self.dilation = d;
        self
    }
    pub fn groups(mut self, g: usize) -> Self {
        self.groups = g;
        self
    }
    pub fn no_bias(mut self) -> Self {
        self.bias = false;
        self
    }

    fn shape(&self) -> [usize; 3] {
        [self.out_ch, self.in_ch / self.groups, self.kernel]
    }

    fn fan_in(&self) -> usize {
        self.in_ch / self.groups * self.kernel
    }

    pub fn init(self, device: &Device) -> Conv1d {
        Conv1d {
            weight: Param::from_tensor(uniform(self.shape(), self.fan_in(), device)),
            bias: self.bias.then(|| Param::from_tensor(uniform([self.out_ch], self.fan_in(), device))),
            stride: self.stride,
            padding: self.padding,
            dilation: self.dilation,
            groups: self.groups,
        }
    }

    pub fn init_wn(self, device: &Device) -> WnConv1d {
        let v = uniform(self.shape(), self.fan_in(), device);
        WnConv1d {
            weight_g: Param::from_tensor(norm_except_first(v.clone())),
            weight_v: Param::from_tensor(v),
            bias: self.bias.then(|| Param::from_tensor(uniform([self.out_ch], self.fan_in(), device))),
            stride: self.stride,
            padding: self.padding,
            dilation: self.dilation,
            groups: self.groups,
        }
    }
}

impl Conv1d {
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        conv1d(
            x,
            self.weight.val(),
            self.bias.as_ref().map(|b| b.val()),
            ConvOptions::new([self.stride], [self.padding], [self.dilation], self.groups),
        )
    }
}

/// `weight_norm(nn.Conv1d(...))`.
#[derive(Module, Debug)]
pub struct WnConv1d {
    pub weight_g: Param<Tensor<3>>,
    pub weight_v: Param<Tensor<3>>,
    pub bias: Option<Param<Tensor<1>>>,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
}

impl WnConv1d {
    pub fn weight(&self) -> Tensor<3> {
        weight_from_norm(self.weight_g.val(), self.weight_v.val())
    }

    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let opts = ConvOptions::new([self.stride], [self.padding], [self.dilation], self.groups);
        conv1d(x, self.weight(), self.bias.as_ref().map(|b| b.val()), opts)
    }
}

/// `weight_norm(nn.ConvTranspose1d(in, out, k, stride, padding))`: weight `[in, out, k]`,
/// `g` over the input channels (`weight_norm`'s `dim=0`).
#[derive(Module, Debug)]
pub struct WnConvTranspose1d {
    pub weight_g: Param<Tensor<3>>,
    pub weight_v: Param<Tensor<3>>,
    pub bias: Param<Tensor<1>>,
    stride: usize,
    padding: usize,
}

impl WnConvTranspose1d {
    pub fn new(in_ch: usize, out_ch: usize, kernel: usize, stride: usize, padding: usize, device: &Device) -> Self {
        // ConvTranspose's fan_in for the default init is computed from weight.shape[1] * k.
        let fan_in = out_ch * kernel;
        let v = uniform([in_ch, out_ch, kernel], fan_in, device);
        Self {
            weight_g: Param::from_tensor(norm_except_first(v.clone())),
            weight_v: Param::from_tensor(v),
            bias: Param::from_tensor(uniform([out_ch], fan_in, device)),
            stride,
            padding,
        }
    }

    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let w = weight_from_norm(self.weight_g.val(), self.weight_v.val());
        conv_transpose1d(x, w, Some(self.bias.val()), ConvTransposeOptions::new([self.stride], [self.padding], [0], [1], 1))
    }
}

/// `weight_norm(nn.Conv2d(in, out, (k, 1), (s, 1), padding=(p, 0)))`, the period
/// discriminator's layers.
#[derive(Module, Debug)]
pub struct WnConv2d {
    pub weight_g: Param<Tensor<4>>,
    pub weight_v: Param<Tensor<4>>,
    pub bias: Param<Tensor<1>>,
    stride: usize,
    padding: usize,
}

impl WnConv2d {
    pub fn new(in_ch: usize, out_ch: usize, kernel: usize, stride: usize, padding: usize, device: &Device) -> Self {
        let fan_in = in_ch * kernel;
        let v = uniform([out_ch, in_ch, kernel, 1], fan_in, device);
        Self {
            weight_g: Param::from_tensor(norm_except_first(v.clone())),
            weight_v: Param::from_tensor(v),
            bias: Param::from_tensor(uniform([out_ch], fan_in, device)),
            stride,
            padding,
        }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let w = weight_from_norm(self.weight_g.val(), self.weight_v.val());
        conv2d(x, w, Some(self.bias.val()), ConvOptions::new([self.stride, 1], [self.padding, 0], [1, 1], 1))
    }
}

/// `nn.Linear`: weight `[out, in]`.
#[derive(Module, Debug)]
pub struct Linear {
    pub weight: Param<Tensor<2>>,
    pub bias: Param<Tensor<1>>,
}

impl Linear {
    pub fn new(in_f: usize, out_f: usize, device: &Device) -> Self {
        Self { weight: Param::from_tensor(uniform([out_f, in_f], in_f, device)), bias: Param::from_tensor(uniform([out_f], in_f, device)) }
    }

    /// `x @ weight.T + bias` over the last dimension of `[b, t, in]`.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let w = self.weight.val().transpose().unsqueeze_dim::<3>(0);
        x.matmul(w) + self.bias.val().unsqueeze_dims::<3>(&[0, 1])
    }
}

/// `nn.Embedding`: rows `weight[index]`.
#[derive(Module, Debug)]
pub struct Embedding {
    pub weight: Param<Tensor<2>>,
}

impl Embedding {
    pub fn new(n: usize, dim: usize, device: &Device) -> Self {
        Self { weight: Param::from_tensor(Tensor::random([n, dim], Distribution::Normal(0.0, 1.0), device)) }
    }

    /// `[b, t]` indices to `[b, t, dim]`.
    pub fn forward(&self, idx: Tensor<2, Int>) -> Tensor<3> {
        burn::tensor::module::embedding(self.weight.val(), idx)
    }
}

/// `modules.LayerNorm`: layer norm over the channels of `[b, c, t]` (eps 1e-5).
#[derive(Module, Debug)]
pub struct LayerNorm {
    pub gamma: Param<Tensor<1>>,
    pub beta: Param<Tensor<1>>,
}

impl LayerNorm {
    pub fn new(channels: usize, device: &Device) -> Self {
        Self { gamma: Param::from_tensor(Tensor::ones([channels], device)), beta: Param::from_tensor(Tensor::zeros([channels], device)) }
    }

    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let mean = x.clone().mean_dim(1);
        let centred = x - mean;
        let var = centred.clone().powi_scalar(2).mean_dim(1);
        let normed = centred / (var + 1e-5).sqrt();
        normed * self.gamma.val().unsqueeze_dims::<3>(&[0, 2]) + self.beta.val().unsqueeze_dims::<3>(&[0, 2])
    }
}

/// `F.leaky_relu(x, slope)`.
pub fn leaky_relu<const D: usize>(x: Tensor<D>, slope: f64) -> Tensor<D> {
    burn::tensor::activation::leaky_relu(x, slope)
}

/// `commons.sequence_mask(lengths, max).unsqueeze(1)` as floats: `[b, 1, max]`.
pub fn sequence_mask(lengths: &[usize], max: usize, device: &Device) -> Tensor<3> {
    let data: Vec<f32> = lengths.iter().flat_map(|&l| (0..max).map(move |i| if i < l { 1.0 } else { 0.0 })).collect();
    Tensor::<1>::from_data(TensorData::new(data, [lengths.len() * max]), device).reshape([lengths.len(), 1, max])
}
