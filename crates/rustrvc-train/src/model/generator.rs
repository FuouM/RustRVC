//! The decoder (`dec`): `GeneratorNSF` for voices that follow pitch (HiFi-GAN with a
//! neural source-filter excitation) and `Generator` for those that do not.

use burn::{module::Module, prelude::*, tensor::activation::tanh};

use super::layers::{Conv1d, Conv1dSpec, Linear, WnConv1d, WnConvTranspose1d, leaky_relu};

/// `modules.LRELU_SLOPE`.
const LRELU: f64 = 0.1;

/// `ResBlock1`: three dilated convolutions, each followed by an undilated one. (Every RVC
/// config uses `resblock "1"`.)
#[derive(Module, Debug)]
pub struct ResBlock {
    pub convs1: Vec<WnConv1d>,
    pub convs2: Vec<WnConv1d>,
}

impl ResBlock {
    fn new(ch: usize, kernel: usize, dilations: &[usize], device: &Device) -> Self {
        let conv = |d: usize| Conv1dSpec::new(ch, ch, kernel).dilation(d).padding((kernel * d - d) / 2).init_wn(device);
        Self { convs1: dilations.iter().map(|&d| conv(d)).collect(), convs2: dilations.iter().map(|_| conv(1)).collect() }
    }

    fn forward(&self, mut x: Tensor<3>) -> Tensor<3> {
        for (c1, c2) in self.convs1.iter().zip(&self.convs2) {
            let xt = c1.forward(leaky_relu(x.clone(), LRELU));
            x = c2.forward(leaky_relu(xt, LRELU)) + x;
        }
        x
    }
}

/// `SourceModuleHnNSF`'s trainable part: one linear map of the sine excitation, then tanh.
#[derive(Module, Debug)]
pub struct SourceModule {
    pub l_linear: Linear,
}

/// The decoder's shape (`model` section of the config).
#[derive(Debug, Clone)]
pub struct GeneratorSpec {
    pub initial_channel: usize,
    pub resblock_kernel_sizes: Vec<usize>,
    pub resblock_dilation_sizes: Vec<Vec<usize>>,
    pub upsample_rates: Vec<usize>,
    pub upsample_initial_channel: usize,
    pub upsample_kernel_sizes: Vec<usize>,
    pub gin: usize,
}

/// `GeneratorNSF` (with `m_source` and `noise_convs`) or `Generator`.
#[derive(Module, Debug)]
pub struct Generator {
    pub conv_pre: Conv1d,
    pub ups: Vec<WnConvTranspose1d>,
    pub noise_convs: Vec<Conv1d>,
    pub resblocks: Vec<ResBlock>,
    pub conv_post: Conv1d,
    pub cond: Conv1d,
    pub m_source: Option<SourceModule>,
    num_kernels: usize,
}

impl Generator {
    pub fn new(s: &GeneratorSpec, nsf: bool, device: &Device) -> Self {
        let c0 = s.upsample_initial_channel;
        let n = s.upsample_rates.len();
        let mut ups = Vec::new();
        let mut noise_convs = Vec::new();
        let mut resblocks = Vec::new();
        for (i, (&u, &k)) in s.upsample_rates.iter().zip(&s.upsample_kernel_sizes).enumerate() {
            let (cin, cout) = (c0 >> i, c0 >> (i + 1));
            ups.push(WnConvTranspose1d::new(cin, cout, k, u, (k - u) / 2, device));
            if nsf {
                noise_convs.push(if i + 1 < n {
                    let stride: usize = s.upsample_rates[i + 1..].iter().product();
                    Conv1dSpec::new(1, cout, stride * 2).stride(stride).padding(stride / 2).init(device)
                } else {
                    Conv1dSpec::new(1, cout, 1).init(device)
                });
            }
            for (&rk, d) in s.resblock_kernel_sizes.iter().zip(&s.resblock_dilation_sizes) {
                resblocks.push(ResBlock::new(cout, rk, d, device));
            }
        }
        let ch = c0 >> n;
        Self {
            conv_pre: Conv1dSpec::new(s.initial_channel, c0, 7).padding(3).init(device),
            ups,
            noise_convs,
            resblocks,
            conv_post: Conv1dSpec::new(ch, 1, 7).padding(3).no_bias().init(device),
            cond: Conv1dSpec::new(s.gin, c0, 1).init(device),
            m_source: nsf.then(|| SourceModule { l_linear: Linear::new(1, 1, device) }),
            num_kernels: s.resblock_kernel_sizes.len(),
        }
    }

    /// `x`: `[b, inter, frames]`; `g`: `[b, gin, 1]`; `sine`: the NSF voices' excitation
    /// `[b, frames * upp, 1]` from [`sine_source`] (`None` for `Generator`).
    pub fn forward(&self, x: Tensor<3>, g: Tensor<3>, sine: Option<Tensor<3>>) -> Tensor<3> {
        let har = match (&self.m_source, sine) {
            (Some(src), Some(sine)) => Some(tanh(src.l_linear.forward(sine)).swap_dims(1, 2)),
            (None, None) => None,
            _ => panic!("the excitation and the decoder kind disagree"),
        };
        let mut x = self.conv_pre.forward(x) + self.cond.forward(g);
        for (i, up) in self.ups.iter().enumerate() {
            x = up.forward(leaky_relu(x, LRELU));
            if let Some(h) = &har {
                x = x + self.noise_convs[i].forward(h.clone());
            }
            let blocks = &self.resblocks[i * self.num_kernels..(i + 1) * self.num_kernels];
            let mut xs = blocks[0].forward(x.clone());
            for b in &blocks[1..] {
                xs = xs + b.forward(x.clone());
            }
            x = xs / self.num_kernels as f64;
        }
        tanh(self.conv_post.forward(leaky_relu(x, 0.01)))
    }
}

/// `SineGen(sr, harmonic_num=0)` (no gradient flows through it): the `[b, frames * upp]`
/// excitation for `f0` (`[b, frames]` Hz) and `noise` (standard normal, same length), in
/// PyTorch's order and precision: each frame's phase ramp `f0 / sr * k` (f32), plus the
/// wrapped running sum of the earlier frames' wrapped steps (`cumsum` accumulates in f64
/// on the CPU); voiced frames get a 0.1 sine plus 0.003 noise, unvoiced ones 0.1 / 3 noise.
pub fn sine_source(f0: &[f32], batch: usize, upp: usize, sr: u32, noise: &[f32]) -> Vec<f32> {
    const SINE_AMP: f32 = 0.1;
    const NOISE_STD: f32 = 0.003;
    let frames = f0.len() / batch;
    let unvoiced_amp = (0.1f64 / 3.0) as f32;
    let two_pi = 2.0 * std::f32::consts::PI;
    let mut out = vec![0f32; batch * frames * upp];
    for b in 0..batch {
        // rad_acc of the frames so far, before wrapping.
        let mut cum = 0f64;
        let mut offset = 0f32;
        for t in 0..frames {
            let hz = f0[b * frames + t];
            let step = hz / sr as f32;
            for k in 0..upp {
                let rad = step * (k + 1) as f32 + offset;
                let i = (b * frames + t) * upp + k;
                out[i] = if hz > 0.0 { (two_pi * rad).sin() * SINE_AMP + NOISE_STD * noise[i] } else { unvoiced_amp * noise[i] };
            }
            let rad2 = (step * upp as f32 + 0.5) % 1.0 - 0.5;
            cum += rad2 as f64;
            offset = (cum as f32) % 1.0;
        }
    }
    out
}
