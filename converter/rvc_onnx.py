"""ONNX forms of RVC's networks, built on the repo's own torch modules (`infer/`).

Only what tracing cannot carry is rewritten, each rewrite exact against the original:

- `MultiHeadAttention`'s relative-position helpers take Python ints from the sequence
  length (`int(length)`, `max(...)`), which would freeze every graph at the traced
  length. They are replaced by forms built from traced sizes (`torch.cat` with zeros,
  slices), the same arithmetic.
- The synthesiser's three noise sources (`z_p`'s `randn_like`, the NSF sine source's
  `randn_like`, and `rand_ini`, which is all zero for RVC's single harmonic) become
  inputs, so RustRVC feeds seeded noise and a run can be reproduced and compared.
- The sine source's `F.pad(x, (0, 0, 1, -1))` (a negative pad) becomes a slice and a
  concatenation, which every execution provider runs.
"""

import contextlib
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from infer.module import attentions
from infer.module.models import (
    SynthesizerTrnMs256NSFsid,
    SynthesizerTrnMs256NSFsid_nono,
    SynthesizerTrnMs768NSFsid,
    SynthesizerTrnMs768NSFsid_nono,
)


def _get_relative_embeddings(self, relative_embeddings, length):
    """`MultiHeadAttention._get_relative_embeddings` for a traced `length`.

    The table covers relative positions -w..w at rows 0..2w. Padded by `length` rows
    both sides (never less than the original's pad), position p sits at row
    p + w + length, so positions -(length-1)..(length-1) are rows w+1 .. w+2*length-1.
    """
    w = self.window_size
    zeros = relative_embeddings.new_zeros(relative_embeddings.shape[0], length, relative_embeddings.shape[2])
    padded = torch.cat([zeros, relative_embeddings, zeros], dim=1)
    return padded[:, w + 1 : w + 2 * length]


def _relative_position_to_absolute_position(self, x):
    """[b, h, l, 2l-1] -> [b, h, l, l], as the original without Python ints."""
    b, h, l, _ = x.shape
    x = torch.cat([x, x.new_zeros(b, h, l, 1)], dim=3)
    x_flat = x.reshape(b, h, l * 2 * l)
    x_flat = torch.cat([x_flat, x_flat.new_zeros(b, h, l - 1)], dim=2)
    return x_flat.reshape(b, h, l + 1, 2 * l - 1)[:, :, :l, l - 1 :]


def _absolute_position_to_relative_position(self, x):
    """[b, h, l, l] -> [b, h, l, 2l-1], as the original without Python ints."""
    b, h, l, _ = x.shape
    x = torch.cat([x, x.new_zeros(b, h, l, l - 1)], dim=3)
    x_flat = x.reshape(b, h, l * l + l * (l - 1))
    x_flat = torch.cat([x_flat.new_zeros(b, h, l), x_flat], dim=2)
    return x_flat.reshape(b, h, l, 2 * l)[:, :, :, 1:]


@contextlib.contextmanager
def traceable_attention():
    """Swaps the length-dependent helpers for their traceable forms while exporting."""
    mha = attentions.MultiHeadAttention
    names = ("_get_relative_embeddings", "_relative_position_to_absolute_position", "_absolute_position_to_relative_position")
    saved = {n: getattr(mha, n) for n in names}
    mha._get_relative_embeddings = _get_relative_embeddings
    mha._relative_position_to_absolute_position = _relative_position_to_absolute_position
    mha._absolute_position_to_relative_position = _absolute_position_to_relative_position
    try:
        yield
    finally:
        for n, f in saved.items():
            setattr(mha, n, f)


SYNTHESIZERS = {
    ("v1", 1): SynthesizerTrnMs256NSFsid,
    ("v1", 0): SynthesizerTrnMs256NSFsid_nono,
    ("v2", 1): SynthesizerTrnMs768NSFsid,
    ("v2", 0): SynthesizerTrnMs768NSFsid_nono,
}


def build_synthesizer(cpt):
    """`VC.get_vc`: the network for a small-model checkpoint, weights loaded, `enc_q` dropped."""
    config = list(cpt["config"])
    config[-3] = cpt["weight"]["emb_g.weight"].shape[0]  # n_spk
    version = cpt.get("version", "v1")
    f0 = int(cpt.get("f0", 1))
    cls = SYNTHESIZERS.get((version, f0))
    if cls is None:
        raise ValueError(f"unsupported checkpoint: version {version!r}, f0 {f0!r}")
    net = cls(*config, is_half=False)
    del net.enc_q
    missing, _unexpected = net.load_state_dict(cpt["weight"], strict=False)
    missing = [k for k in missing if not k.startswith("enc_q.")]
    if missing:
        raise ValueError(f"checkpoint lacks weights: {missing[:5]}{' ...' if len(missing) > 5 else ''}")
    return net.eval().float(), version, f0, config


class NsfDecoder(nn.Module):
    """`GeneratorNSF.forward` (offline: no `n_res`) with the sine source's noise as an input."""

    def __init__(self, dec):
        super().__init__()
        self.dec = dec
        src = dec.m_source
        if src.l_sin_gen.harmonic_num != 0:
            raise ValueError("RVC's NSF source has one harmonic; this checkpoint differs")

    def sine_source(self, f0, noise):
        """`SourceModuleHnNSF(SineGen)`: f0 [b, t] -> excitation [b, t*upp, 1]."""
        gen = self.dec.m_source.l_sin_gen
        upp = self.dec.upp
        f0 = f0[:, None].transpose(1, 2)  # [b, t, 1]
        # SineGen._f02sine with rand_ini = 0 (dim 1: its only entry is zeroed).
        rad = f0 / gen.sampling_rate * torch.arange(1, upp + 1, device=f0.device)
        rad2 = torch.fmod(rad[..., -1:].float() + 0.5, 1.0) - 0.5
        rad_acc = rad2.cumsum(dim=1).fmod(1.0).to(f0)
        # F.pad(rad_acc, (0, 0, 1, -1)): shift one frame later, first frame zero.
        rad_acc = torch.cat([torch.zeros_like(rad_acc[:, :1]), rad_acc[:, :-1]], dim=1)
        rad = rad + rad_acc
        rad = rad.reshape(f0.shape[0], -1, 1)
        sine_waves = torch.sin(2 * math.pi * rad) * gen.sine_amp
        uv = (f0 > gen.voiced_threshold).to(f0)
        uv = F.interpolate(uv.transpose(2, 1), scale_factor=float(upp), mode="nearest").transpose(2, 1)
        noise_amp = uv * gen.noise_std + (1 - uv) * gen.sine_amp / 3
        sine_waves = sine_waves * uv + noise_amp * noise
        src = self.dec.m_source
        return src.l_tanh(src.l_linear(sine_waves))

    def forward(self, x, f0, g, noise):
        dec = self.dec
        har_source = self.sine_source(f0, noise).transpose(1, 2)
        x = dec.conv_pre(x)
        x = x + dec.cond(g)
        for i, (ups, noise_convs) in enumerate(zip(dec.ups, dec.noise_convs)):
            x = F.leaky_relu(x, dec.lrelu_slope)
            x = ups(x)
            x = x + noise_convs(har_source)
            xs = None
            for j in range(dec.num_kernels):
                r = dec.resblocks[i * dec.num_kernels + j](x)
                xs = r if xs is None else xs + r
            x = xs / dec.num_kernels
        x = F.leaky_relu(x)
        x = dec.conv_post(x)
        return torch.tanh(x)


class VoiceF0(nn.Module):
    """`SynthesizerTrnMs*NSFsid.infer` (offline) with its noise as inputs."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.decoder = NsfDecoder(net.dec)

    def forward(self, phone, phone_lengths, pitch, pitchf, sid, z_noise, sine_noise):
        net = self.net
        g = net.emb_g(sid).unsqueeze(-1)
        m_p, logs_p, x_mask = net.enc_p(phone, pitch, phone_lengths)
        z_p = (m_p + torch.exp(logs_p) * z_noise * 0.66666) * x_mask
        z = net.flow(z_p, x_mask, g=g, reverse=True)
        return self.decoder(z * x_mask, pitchf, g, sine_noise)


class VoiceNoF0(nn.Module):
    """`SynthesizerTrnMs*NSFsid_nono.infer` (offline) with its noise as an input."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, phone, phone_lengths, sid, z_noise):
        net = self.net
        g = net.emb_g(sid).unsqueeze(-1)
        m_p, logs_p, x_mask = net.enc_p(phone, None, phone_lengths)
        z_p = (m_p + torch.exp(logs_p) * z_noise * 0.66666) * x_mask
        z = net.flow(z_p, x_mask, g=g, reverse=True)
        return net.dec(z * x_mask, g=g)


def reference_f0(net, phone, phone_lengths, pitch, pitchf, sid, z_noise, sine_noise):
    """The unmodified modules run with the given noise (torch's own `randn_like` patched
    to hand it out), to check the export against."""
    queue = [z_noise, sine_noise]
    original = torch.randn_like

    def fixed(t, *a, **k):
        v = queue.pop(0)
        assert v.shape == t.shape, (v.shape, t.shape)
        return v

    torch.randn_like = fixed
    try:
        return net.infer(phone, phone_lengths, pitch, pitchf, sid)[0]
    finally:
        torch.randn_like = original


def reference_no_f0(net, phone, phone_lengths, sid, z_noise):
    original = torch.randn_like
    torch.randn_like = lambda t, *a, **k: z_noise
    try:
        return net.infer(phone, phone_lengths, sid)[0]
    finally:
        torch.randn_like = original
