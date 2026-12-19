"""Reference outputs for rustrvc-train's networks, from the repo's own PyTorch modules
(`infer/module/models.py`, `train/losses.py`, `train/mel_processing.py`).

Run from the repo root with the converter's environment:

    converter/.venv/bin/python crates/rustrvc-train/tests/fixtures/make_model_fixtures.py

Writes `model.json` next to this script. Weights and inputs are not stored: both sides
build them from the same formula (`fill`: splitmix64 of a name's FNV-1a hash plus the
element index), so the fixture holds only the outputs, sampled.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from infer.module import commons, models  # noqa: E402
from train import losses  # noqa: E402
from train.mel_processing import mel_spectrogram_torch, spec_to_mel_torch, spectrogram_torch  # noqa: E402

OUT = Path(__file__).resolve().parent
M64 = np.uint64(0xFFFFFFFFFFFFFFFF)
torch.set_num_threads(4)


def splitmix64(x):
    with np.errstate(over="ignore"):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        z = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def fnv1a(name):
    h = 0xCBF29CE484222325
    for b in name.encode():
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def uniform(name, n):
    """n values in [-0.5, 0.5) for `name`."""
    with np.errstate(over="ignore"):
        bits = splitmix64(np.uint64(fnv1a(name)) + np.arange(n, dtype=np.uint64))
    return ((bits >> np.uint64(11)).astype(np.float64) / float(1 << 53) - 0.5).astype(np.float32)


def fill(name, shape):
    """A parameter's value: weight_g in [0.25, 1.25), others ±1/sqrt(fan_in)."""
    n = int(np.prod(shape))
    u = uniform(name, n)
    if name.endswith("weight_g"):
        v = u + 0.75
    else:
        fan = max(1, n // shape[0]) if len(shape) > 1 else 1
        v = u * (2.0 / np.sqrt(fan))
    return torch.from_numpy(v.reshape(shape).copy())


def fill_module(m):
    with torch.no_grad():
        for name, p in m.named_parameters():
            p.copy_(fill(name, tuple(p.shape)))


def sample(t, count=64):
    """`count` evenly spaced values of a flattened tensor, its sum and its mean |x|."""
    flat = t.detach().reshape(-1).double().numpy()
    idx = np.linspace(0, len(flat) - 1, min(count, len(flat))).astype(int)
    return {"shape": list(t.shape), "idx": idx.tolist(), "values": flat[idx].tolist(), "sum": float(flat.sum()), "meanAbs": float(np.abs(flat).mean())}


def config(version, sr):
    return json.loads((ROOT / "configs" / version / f"{sr}.json").read_text())


def synth(version, sr, f0):
    c = config(version, sr)
    cls = {
        ("v1", 1): models.SynthesizerTrnMs256NSFsid,
        ("v1", 0): models.SynthesizerTrnMs256NSFsid_nono,
        ("v2", 1): models.SynthesizerTrnMs768NSFsid,
        ("v2", 0): models.SynthesizerTrnMs768NSFsid_nono,
    }[(version, f0)]
    kw = dict(c["model"])
    kw.pop("use_spectral_norm")
    net = cls(c["data"]["filter_length"] // 2 + 1, c["train"]["segment_size"] // c["data"]["hop_length"], **kw, is_half=False, sr=c["data"]["sampling_rate"])
    fill_module(net)
    return net, c


def inputs(c, dim, f0, lengths):
    """The batch both sides build: features, pitch, spectrogram, speaker ids."""
    b, t = len(lengths), max(lengths)
    bins = c["data"]["filter_length"] // 2 + 1
    phone = torch.from_numpy(uniform("input.phone", b * t * dim).reshape(b, t, dim) * 2)
    spec = torch.from_numpy(uniform("input.spec", b * bins * t).reshape(b, bins, t) + 0.6)
    pitch = torch.from_numpy((splitmix64(np.uint64(fnv1a("input.pitch")) + np.arange(b * t, dtype=np.uint64)) % np.uint64(255) + np.uint64(1)).astype(np.int64).reshape(b, t))
    hz = uniform("input.pitchf", b * t) * 400 + 300
    hz[np.arange(b * t) % 7 == 3] = 0.0
    pitchf = torch.from_numpy(hz.reshape(b, t))
    sid = torch.tensor([0, 3][:b])
    return phone, torch.tensor(lengths), pitch, pitchf, spec, sid


ref = {}

# --- Full generator step on v1 40k with pitch: outputs and gradients -----------------------
net, c = synth("v1", "40k", 1)
lengths = [40, 37]
phone, plen, pitch, pitchf, spec, sid = inputs(c, 256, True, lengths)
b, t = len(lengths), max(lengths)
seg = c["train"]["segment_size"] // c["data"]["hop_length"]
hop = c["data"]["hop_length"]
eps = torch.from_numpy(uniform("noise.z", b * 192 * t).reshape(b, 192, t) * 3.4)
starts = [3, 1]
sine_noise = torch.from_numpy(uniform("noise.sine", b * seg * hop).reshape(b, seg * hop, 1) * 3.4)

orig_randn_like = torch.randn_like


def fake_randn_like(x, *a, **k):
    if tuple(x.shape) == tuple(eps.shape):
        return eps.clone()
    if tuple(x.shape) == tuple(sine_noise.shape):
        return sine_noise.clone()
    raise AssertionError(f"unexpected randn_like {tuple(x.shape)}")


def fake_rand_slice(x, x_lengths=None, segment_size=4):
    ids = torch.tensor(starts)
    return commons.slice_segments(x, ids, segment_size), ids


torch.randn_like = fake_randn_like
commons.rand_slice_segments = fake_rand_slice
models.commons.rand_slice_segments = fake_rand_slice
net.train()
y_hat, ids, x_mask, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = net(phone, plen, pitch, pitchf, spec, plen, sid)
torch.randn_like = orig_randn_like

d = c["data"]
mel = spec_to_mel_torch(spec, d["filter_length"], d["n_mel_channels"], d["sampling_rate"], d["mel_fmin"], d["mel_fmax"])
y_mel = commons.slice_segments(mel, ids, seg)
y_hat_mel = mel_spectrogram_torch(y_hat.squeeze(1), d["filter_length"], d["n_mel_channels"], d["sampling_rate"], hop, d["win_length"], d["mel_fmin"], d["mel_fmax"])
loss_mel = torch.nn.functional.l1_loss(y_mel, y_hat_mel) * c["train"]["c_mel"]
loss_kl = losses.kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * c["train"]["c_kl"]
(loss_mel + loss_kl).backward()
grads = {}
for name in ["dec.conv_post.weight", "dec.m_source.l_linear.weight", "dec.ups.0.weight_v", "enc_p.emb_phone.weight", "enc_p.emb_pitch.weight",
             "enc_p.encoder.attn_layers.0.emb_rel_k", "enc_q.enc.in_layers.15.weight_g", "flow.flows.6.post.weight", "emb_g.weight", "dec.noise_convs.0.weight"]:
    grads[name] = sample(dict(net.named_parameters())[name].grad)
ref["generatorStep"] = {
    "lengths": lengths, "starts": starts,
    "y_hat": sample(y_hat, 256), "z_p": sample(z_p), "m_p": sample(m_p), "logs_p": sample(logs_p), "logs_q": sample(logs_q),
    "y_mel": sample(y_mel), "y_hat_mel": sample(y_hat_mel), "loss_mel": float(loss_mel), "loss_kl": float(loss_kl), "grads": grads,
}

# --- Inference direction of the flow, and the v2 decoder without pitch ------------------
with torch.no_grad():
    zr = net.flow(z_p, z_mask, g=net.emb_g(sid).unsqueeze(-1), reverse=True)
ref["flowReverse"] = {"z": sample(zr)}

net2, c2 = synth("v2", "48k", 0)
with torch.no_grad():
    zz = torch.from_numpy(uniform("input.zdec", 2 * 192 * 12).reshape(2, 192, 12))
    g2 = net2.emb_g(torch.tensor([1, 2])).unsqueeze(-1)
    ref["decoderNoPitch"] = {"y": sample(net2.dec(zz, g=g2), 256)}
    m2, l2, _ = net2.enc_p(torch.from_numpy(uniform("input.phone768", 2 * 15 * 768).reshape(2, 15, 768)), None, torch.tensor([15, 11]))
    ref["textEncoderV2"] = {"m": sample(m2), "logs": sample(l2)}

# --- Discriminators: logits, feature maps and losses on a short batch --------------------
for v2 in (False, True):
    disc = (models.MultiPeriodDiscriminatorV2 if v2 else models.MultiPeriodDiscriminator)(False)
    fill_module(disc)
    y = torch.from_numpy(uniform("input.y", 2 * 3000).reshape(2, 1, 3000))
    yh = torch.from_numpy(uniform("input.yhat", 2 * 3000).reshape(2, 1, 3000) * 0.8).requires_grad_()
    rs, gs, frs, fgs = disc(y, yh)
    loss_d, _, _ = losses.discriminator_loss(rs, gs)
    loss_g, _ = losses.generator_loss(gs)
    loss_fm = losses.feature_loss(frs, fgs)
    (loss_g + loss_fm).backward()
    key = "discV2" if v2 else "discV1"
    ref[key] = {
        "real": [sample(r) for r in rs], "fake": [sample(g) for g in gs],
        "fmapSums": [[float(f.detach().double().sum()) for f in fr] for fr in frs],
        "loss_d": float(loss_d), "loss_g": float(loss_g), "loss_fm": float(loss_fm), "grad_yhat": sample(yh.grad, 128),
    }

# --- Spectrogram (CPU path) ---------------------------------------------------------------
w = torch.from_numpy(uniform("input.wave", 9000) * 1.2)
sp = spectrogram_torch(w[None], 2048, 40000, 400, 2048, center=False).squeeze(0)
ref["spectrogram"] = {"n": 9000, "spec": sample(sp, 256)}

(OUT / "model.json").write_text(json.dumps(ref))
print("wrote", OUT / "model.json", (OUT / "model.json").stat().st_size, "bytes")
