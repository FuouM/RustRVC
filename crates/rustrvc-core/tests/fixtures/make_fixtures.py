"""Reference outputs for rustrvc-core's DSP, taken from the libraries the Python
pipeline uses (NumPy, SciPy, librosa, faiss; torch where it is installed).

Run from the repo root (any Python 3.12 with the packages below):

    uv run --no-project --python 3.12 --with "numpy<2" --with "scipy<2" --with "librosa>=0.10.2,<0.11" \
        --with "faiss-cpu>=1.13,<2" python crates/rustrvc-core/tests/fixtures/make_fixtures.py

Writes `reference.json` and `rvc_ivf_flat.index` next to this script. The code that
mirrors `infer/` is copied from it line for line; the inputs are seeded.
"""

import json
from pathlib import Path

import faiss
import librosa
import numpy as np
from scipy import signal

OUT = Path(__file__).resolve().parent
rng = np.random.default_rng(1234)

try:
    import torch
except ImportError:  # the NumPy forms below are what torch computes; torch cross-checks them when present
    torch = None


def torch_stft_magnitude(audio, n_fft, hop, win):
    """torch.stft(center=True, pad_mode="reflect", window=torch.hann_window(win)), magnitude."""
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win) / win)
    padded = np.pad(audio, (n_fft // 2, n_fft // 2), mode="reflect")
    frames = 1 + len(audio) // hop
    out = np.empty((n_fft // 2 + 1, frames), dtype=np.float32)
    for f in range(frames):
        spec = np.fft.rfft(padded[f * hop : f * hop + n_fft].astype(np.float64) * window)
        out[:, f] = np.abs(spec)
    if torch is not None:
        t = torch.stft(torch.from_numpy(audio), n_fft=n_fft, hop_length=hop, win_length=win,
                       window=torch.hann_window(win), center=True, return_complex=True).abs().numpy()
        assert np.allclose(t, out, atol=1e-4), "numpy STFT differs from torch"
    return out


def torch_interp_linear(x, size):
    """F.interpolate(x[None, None], size=size, mode="linear") (align_corners=False)."""
    n = len(x)
    scale = n / size
    src = np.maximum((np.arange(size) + 0.5) * scale - 0.5, 0)
    i0 = np.minimum(np.floor(src).astype(int), n - 1)
    i1 = np.minimum(i0 + 1, n - 1)
    w = src - i0
    out = x[i0] * (1 - w) + x[i1] * w
    if torch is not None:
        t = torch.nn.functional.interpolate(torch.from_numpy(x)[None, None], size=size, mode="linear").squeeze().numpy()
        assert np.allclose(t, out, atol=1e-6), "numpy interpolate differs from torch"
    return out


ref = {}

# --- infer/vc/pipeline.py: the 48 Hz high-pass ---------------------------------
bh, ah = signal.butter(N=5, Wn=48, btype="high", fs=16000)
x = (rng.standard_normal(3000) * 0.3 + 0.2).astype(np.float32)
ref["filtfilt"] = {"input": x.tolist(), "output": signal.filtfilt(bh, ah, x).tolist()}

# --- infer/rmvpe.py: MelSpectrogram(is_half, 128, 16000, 1024, 160, None, 30, 8000) ---
mel_basis = librosa.filters.mel(sr=16000, n_fft=1024, n_mels=128, fmin=30, fmax=8000, htk=True)
audio = (np.sin(2 * np.pi * 220 * np.arange(4000) / 16000) * 0.4 + rng.standard_normal(4000) * 0.05).astype(np.float32)
mag = torch_stft_magnitude(audio, 1024, 160, 1024)
log_mel = np.log(np.clip(mel_basis @ mag, 1e-5, None)).astype(np.float32)
ref["mel"] = {
    "input": audio.tolist(),
    "filterRowSums": mel_basis.sum(axis=1).astype(np.float64).tolist(),
    "filterRow40": mel_basis[40].astype(np.float64).tolist(),
    "logMel": log_mel.tolist(),
}

# --- infer/rmvpe.py: RMVPE.decode -----------------------------------------------
cents_mapping = np.pad(20 * np.arange(360) + 1997.3794084376191, (4, 4))


def to_local_average_cents(salience, thred=0.05):
    center = np.argmax(salience, axis=1)
    salience = np.pad(salience, ((0, 0), (4, 4)))
    center += 4
    todo_salience = []
    todo_cents_mapping = []
    starts = center - 4
    ends = center + 5
    for idx in range(salience.shape[0]):
        todo_salience.append(salience[:, starts[idx] : ends[idx]][idx])
        todo_cents_mapping.append(cents_mapping[starts[idx] : ends[idx]])
    todo_salience = np.array(todo_salience)
    todo_cents_mapping = np.array(todo_cents_mapping)
    product_sum = np.sum(todo_salience * todo_cents_mapping, 1)
    weight_sum = np.sum(todo_salience, 1)
    devided = product_sum / weight_sum
    maxx = np.max(salience, axis=1)
    devided[maxx <= thred] = 0
    return devided


def rmvpe_decode(hidden, thred=0.03):
    cents_pred = to_local_average_cents(hidden, thred=thred)
    f0 = 10 * (2 ** (cents_pred / 1200))
    f0[f0 == 10] = 0
    return f0


salience = (rng.random((64, 360)) ** 8 * 0.2).astype(np.float32)
for f in range(64):  # a pitch track with a few unvoiced frames and edge peaks
    if f % 9 == 4:
        continue
    peak = [0, 1, 358, 359][f % 4] if f % 13 == 0 else 40 + 3 * f
    salience[f, max(peak - 2, 0) : peak + 3] += np.array([0.1, 0.4, 0.9, 0.5, 0.2])[: min(peak + 3, 360) - max(peak - 2, 0)]
ref["rmvpeDecode"] = {"salience": salience.tolist(), "f0": rmvpe_decode(salience).tolist()}

# --- infer/vc/pipeline.py: Pipeline.get_f0 after the extractor --------------------


def get_f0_post(f0, f0_up_key):
    f0_min = 50
    f0_max = 1100
    f0_mel_min = 1127 * np.log(1 + f0_min / 700)
    f0_mel_max = 1127 * np.log(1 + f0_max / 700)
    uv = f0 == 0
    f0[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], f0[~uv])
    f0 *= pow(2, f0_up_key / 12)
    f0bak = f0.copy()
    f0_mel = 1127 * np.log(1 + f0 / 700)
    f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * 254 / (f0_mel_max - f0_mel_min) + 1
    f0_mel[f0_mel <= 1] = 1
    f0_mel[f0_mel > 255] = 255
    f0_coarse = np.rint(f0_mel).astype(np.int32)
    return f0_coarse, f0bak


f0 = rmvpe_decode(salience).astype(np.float32)
coarse, hz = get_f0_post(f0.astype(np.float64), 5)
ref["f0Post"] = {"f0": f0.tolist(), "semitones": 5, "coarse": coarse.tolist(), "hz": hz.astype(np.float32).tolist()}

# --- infer/vc/pipeline.py: change_rms ---------------------------------------------
# Formula inputs (computed in f64, stored as f32) so the fixture holds only a sample of the result.
n1, n2 = 16000 * 2 + 777, 40000 * 2 + 1234
k1, k2 = np.arange(n1, dtype=np.float64), np.arange(n2, dtype=np.float64)
data1 = (np.sin(k1 * 0.05) * (0.05 + 0.55 * k1 / n1)).astype(np.float32)
data2 = (np.sin(k2 * 0.031) * 0.3 * (1.0 + 0.5 * np.sin(k2 * 0.0001))).astype(np.float32)
rate = 0.25
rms1 = librosa.feature.rms(y=data1, frame_length=16000 // 2 * 2, hop_length=16000 // 2)[0]
rms2 = librosa.feature.rms(y=data2, frame_length=40000 // 2 * 2, hop_length=40000 // 2)[0]
rms1 = torch_interp_linear(rms1.astype(np.float32), data2.shape[0])
rms2 = np.maximum(torch_interp_linear(rms2.astype(np.float32), data2.shape[0]), 1e-6)
mixed = data2 * (np.power(rms1, 1 - rate) * np.power(rms2, rate - 1))
ref["changeRms"] = {"inputLen": n1, "outputLen": n2, "rate": rate, "every": 50, "mixed": mixed.astype(np.float32)[::50].tolist()}

# --- infer/vc/pipeline.py: cut points ------------------------------------------------
# The signal is a formula both sides compute; `audio` is f64 as after filtfilt.
n = 16000 * 70
i = np.arange(n, dtype=np.float64)
long_audio = np.sin(i * 0.01) * 0.5 * (1.2 + np.sin(i * 0.00013))
x_query, x_center, x_max, window = 5, 30, 32, 160  # Segmenting::SMALL
t_query, t_center, t_max = 16000 * x_query, 16000 * x_center, 16000 * x_max
audio_pad = np.pad(long_audio, (window // 2, window // 2), mode="reflect")
opt_ts = []
if audio_pad.shape[0] > t_max:
    audio_sum = np.zeros_like(long_audio)
    for k in range(window):
        audio_sum += np.abs(audio_pad[k : k - window])
    for t in range(t_center, long_audio.shape[0], t_center):
        opt_ts.append(
            t - t_query + np.where(audio_sum[t - t_query : t + t_query] == audio_sum[t - t_query : t + t_query].min())[0][0]
        )
ref["cutPoints"] = {"samples": n, "cuts": [int(t) for t in opt_ts]}

# --- train index: faiss IVF-Flat as RVC builds it, and Pipeline.vc's retrieval ----------
dim = 16
big_npy = rng.standard_normal((600, dim)).astype(np.float32)
index = faiss.index_factory(dim, "IVF8,Flat")
index_ivf = faiss.extract_index_ivf(index)
index_ivf.nprobe = 1
index.train(big_npy)
index.add(big_npy)
faiss.write_index(index, str(OUT / "rvc_ivf_flat.index"))

index = faiss.read_index(str(OUT / "rvc_ivf_flat.index"))
index_vectors = index.reconstruct_n(0, index.ntotal)
npy = rng.standard_normal((20, dim)).astype(np.float32)
score, ix = index.search(npy, k=8)
weight = np.square(1 / score)
weight /= weight.sum(axis=1, keepdims=True)
blended = np.sum(index_vectors[ix] * np.expand_dims(weight, axis=2), axis=1)
index_rate = 0.75
feats = blended * index_rate + (1 - index_rate) * npy
ref["index"] = {
    "dim": dim,
    "ntotal": int(index.ntotal),
    "nlist": 8,
    "queries": npy.tolist(),
    "distances": score.tolist(),
    "neighbours": [[index_vectors[j].tolist() for j in row] for row in ix],
    "rate": index_rate,
    "features": feats.astype(np.float32).tolist(),
}

(OUT / "reference.json").write_text(json.dumps(ref))
print("wrote", OUT / "reference.json", "torch cross-check:", torch is not None)
