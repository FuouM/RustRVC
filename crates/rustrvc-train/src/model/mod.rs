//! RVC's training networks on [burn](https://burn.dev): the synthesiser
//! (`SynthesizerTrnMs{256,768}NSFsid[_nono]`, `infer/module/models.py`) and the
//! multi-period discriminator, with PyTorch's parameter names ([`weights`]) so
//! pretrained `G`/`D` checkpoints load and trained voices save as RVC `.pth` files.
//!
//! Randomness is passed in ([`TrainNoise`]) so a step is reproducible and comparable
//! with PyTorch: the posterior's noise, the segment each batch item trains on, and the
//! NSF excitation's noise.

pub mod attention;
pub mod discriminator;
pub mod encoders;
pub mod generator;
pub mod layers;
pub mod loss;
pub mod mel;
pub mod weights;

use burn::{module::Module, prelude::*};
use rustrvc_core::catalog::Version;

use self::{
    encoders::{EncoderSpec, Flow, PosteriorEncoder, TextEncoder},
    generator::{Generator, GeneratorSpec, sine_source},
    layers::Embedding,
};
use crate::config::Config;

/// `SynthesizerTrnMs256NSFsid` / `...768NSFsid` (with pitch) and their `_nono` forms.
#[derive(Module, Debug)]
pub struct Synthesizer {
    pub enc_p: TextEncoder,
    pub dec: Generator,
    pub enc_q: PosteriorEncoder,
    pub flow: Flow,
    pub emb_g: Embedding,
    /// Frames of latent each batch item decodes (`segment_size // hop_length`).
    segment_frames: usize,
    /// Samples per frame (the upsampling product).
    upp: usize,
    sample_rate: u32,
    inter_channels: usize,
}

/// One training batch, padded to its longest item (`TextAudioCollate*`).
#[derive(Debug, Clone)]
pub struct Batch {
    /// HuBERT features repeated to 10 ms frames, `[b, frames, dim]`.
    pub phone: Tensor<3>,
    /// Coarse pitch `[b, frames]` (voices with pitch).
    pub pitch: Option<Tensor<2, Int>>,
    /// Pitch in Hz, `[b][frames]` row-major on the host (it drives the excitation).
    pub pitchf: Option<Vec<f32>>,
    /// Linear spectrogram `[b, bins, frames]`.
    pub spec: Tensor<3>,
    /// Frames per item; phone and spectrogram lengths agree after loading.
    pub lengths: Vec<usize>,
    /// Waveform `[b, 1, frames * hop]`.
    pub wave: Tensor<3>,
    /// Speaker ids `[b, 1]`.
    pub sid: Tensor<2, Int>,
}

/// The random parts of one generator step.
#[derive(Debug, Clone)]
pub struct TrainNoise {
    /// Standard normal noise of the posterior `z`: `[b, inter, frames]`.
    pub z: Tensor<3>,
    /// First frame of each item's training segment (`rand_slice_segments`).
    pub starts: Vec<usize>,
    /// Standard normal noise of the excitation, `[b][segment_frames * upp]` (pitch voices).
    pub sine: Vec<f32>,
}

/// `net_g(...)`'s outputs.
pub struct SynthOutput {
    /// Generated audio of the segments, `[b, 1, segment_frames * upp]`.
    pub y_hat: Tensor<3>,
    pub starts: Vec<usize>,
    /// `[b, 1, frames]`.
    pub mask: Tensor<3>,
    pub z_p: Tensor<3>,
    pub m_p: Tensor<3>,
    pub logs_p: Tensor<3>,
    pub logs_q: Tensor<3>,
}

impl Synthesizer {
    /// A synthesiser of `cfg`'s shape for `version` (256- or 768-d features), with or
    /// without pitch, freshly initialised.
    pub fn new(cfg: &Config, version: Version, f0: bool, device: &Device) -> Self {
        let m = &cfg.model;
        assert_eq!(m.resblock, "1", "RVC configs use resblock 1");
        let enc = EncoderSpec {
            inter: m.inter_channels,
            hidden: m.hidden_channels,
            filter: m.filter_channels,
            n_heads: m.n_heads,
            n_layers: m.n_layers,
            kernel: m.kernel_size,
            gin: m.gin_channels,
        };
        let gen_spec = GeneratorSpec {
            initial_channel: m.inter_channels,
            resblock_kernel_sizes: m.resblock_kernel_sizes.clone(),
            resblock_dilation_sizes: m.resblock_dilation_sizes.clone(),
            upsample_rates: m.upsample_rates.clone(),
            upsample_initial_channel: m.upsample_initial_channel,
            upsample_kernel_sizes: m.upsample_kernel_sizes.clone(),
            gin: m.gin_channels,
        };
        Self {
            enc_p: TextEncoder::new(version.feature_dim(), &enc, f0, device),
            dec: Generator::new(&gen_spec, f0, device),
            enc_q: PosteriorEncoder::new(cfg.spec_channels(), &enc, device),
            flow: Flow::new(m.inter_channels, m.hidden_channels, m.gin_channels, device),
            emb_g: Embedding::new(m.spk_embed_dim, m.gin_channels, device),
            segment_frames: cfg.train.segment_size / cfg.data.hop_length,
            upp: cfg.upsample_factor(),
            sample_rate: cfg.data.sampling_rate,
            inter_channels: m.inter_channels,
        }
    }

    pub fn f0(&self) -> bool {
        self.dec.m_source.is_some()
    }

    pub fn segment_frames(&self) -> usize {
        self.segment_frames
    }

    pub fn inter_channels(&self) -> usize {
        self.inter_channels
    }

    /// Samples per frame.
    pub fn upp(&self) -> usize {
        self.upp
    }

    /// The speaker condition `[b, gin, 1]`.
    fn speaker(&self, sid: Tensor<2, Int>) -> Tensor<3> {
        self.emb_g.forward(sid).swap_dims(1, 2)
    }

    /// `SynthesizerTrnMs*NSFsid.forward`: encodes the features (prior) and the
    /// spectrogram (posterior), runs the flow, and decodes one random segment per item.
    pub fn forward(&self, batch: &Batch, noise: &TrainNoise) -> SynthOutput {
        let g = self.speaker(batch.sid.clone());
        let prior = self.enc_p.forward(batch.phone.clone(), batch.pitch.clone(), &batch.lengths);
        let post = self.enc_q.forward(batch.spec.clone(), &batch.lengths, g.clone(), noise.z.clone());
        let z_p = self.flow.forward(post.z.clone(), post.mask.clone(), g.clone(), false);
        let seg = self.segment_frames;
        let z_slice = slice_segments(post.z, &noise.starts, seg);
        let sine = batch.pitchf.as_ref().map(|pitchf| {
            let b = batch.lengths.len();
            let frames = pitchf.len() / b;
            let mut sliced = Vec::with_capacity(b * seg);
            for (i, &s) in noise.starts.iter().enumerate() {
                sliced.extend_from_slice(&pitchf[i * frames + s..i * frames + s + seg]);
            }
            let x = sine_source(&sliced, b, self.upp, self.sample_rate, &noise.sine);
            Tensor::<1>::from_data(TensorData::new(x, [b * seg * self.upp]), &g.device()).reshape([b, seg * self.upp, 1])
        });
        let y_hat = self.dec.forward(z_slice, g, sine);
        SynthOutput { y_hat, starts: noise.starts.clone(), mask: post.mask, z_p, m_p: prior.m, logs_p: prior.logs, logs_q: post.logs }
    }
}

/// `commons.slice_segments(x, starts, len)` on the last dimension.
pub fn slice_segments(x: Tensor<3>, starts: &[usize], len: usize) -> Tensor<3> {
    let parts = starts.iter().enumerate().map(|(i, &s)| x.clone().narrow(0, i, 1).narrow(2, s, len)).collect();
    Tensor::cat(parts, 0)
}
