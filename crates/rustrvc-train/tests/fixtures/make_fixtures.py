"""Reference outputs for rustrvc-train's dataset preparation, from the code the WebUI's
training tab runs (`train/preprocess.py`, `train/dataset/slicer2.py`) and the libraries
it calls (SciPy).

Run from the repo root (the converter's environment has the packages):

    converter/.venv/bin/python crates/rustrvc-train/tests/fixtures/make_fixtures.py

Writes `reference.json` next to this script. Inputs are seeded.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from train.dataset.slicer2 import Slicer, get_rms  # noqa: E402

OUT = Path(__file__).resolve().parent
rng = np.random.default_rng(4321)


def splitmix64(x):
    x = (x + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = x
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return z ^ (z >> np.uint64(31))


def uniform(seed, n):
    """splitmix64 of seed + i, top 53 bits, in [-0.5, 0.5): the Rust test builds the same."""
    with np.errstate(over="ignore"):
        bits = splitmix64(np.uint64(seed) + np.arange(n, dtype=np.uint64))
    return (bits >> np.uint64(11)).astype(np.float64) / float(1 << 53) - 0.5


def speech_like(sr, layout):
    """Tones with a little noise separated by quiet noise: [(seconds, loud)]. Rebuilt in
    the Rust test from the same formula, so the fixture holds no samples."""
    parts = []
    for k, (seconds, loud) in enumerate(layout):
        n = int(seconds * sr)
        noise = uniform(k, n)
        if loud:
            parts.append(0.4 * np.sin(2 * np.pi * 220 * np.arange(n) / sr) + 0.1 * noise)
        else:
            parts.append(0.001 * noise)
    return np.concatenate(parts)


def upstream_clips(audio, sr, per=3.7):
    """`PreProcess.pipeline`'s loop as upstream RVC writes it (`norm_write` inside the
    chunk loop): later writes of a name replace earlier ones."""
    slicer = Slicer(sr=sr, threshold=-42, min_length=1500, min_interval=400, hop_size=15, max_sil_kept=500)
    overlap, tail = 0.3, per + 0.3
    written = {}
    idx1 = 0
    offset = 0
    for chunk in slicer.slice(audio):
        # Chunks are views into `audio`; recover each one's start.
        start_of_chunk = int(chunk.__array_interface__["data"][0] - audio.__array_interface__["data"][0]) // audio.itemsize
        offset = start_of_chunk
        i = 0
        while 1:
            start = int(sr * (per - overlap) * i)
            i += 1
            if len(chunk[start:]) > tail * sr:
                tmp = chunk[start : start + int(per * sr)]
                written[idx1] = [offset + start, offset + start + len(tmp)]
                idx1 += 1
            else:
                tmp = chunk[start:]
                idx1 += 1
                break
        written[idx1] = [offset + start, offset + start + len(tmp)]
    return [[k] + written[k] for k in sorted(written)]


ref = {}

ref["butter"] = {}
for sr in (16000, 32000, 40000, 48000):
    b, a = signal.butter(N=5, Wn=48, btype="high", fs=sr)
    ref["butter"][str(sr)] = {"b": b.tolist(), "a": a.tolist()}

x = rng.standard_normal(4000).astype(np.float32) * 0.3
b, a = signal.butter(N=5, Wn=48, btype="high", fs=40000)
ref["lfilter"] = {"sr": 40000, "input": x.tolist(), "output": signal.lfilter(b, a, x).tolist()}

y = rng.standard_normal(3000)
ref["rms"] = {"input": y.tolist(), "frame": 256, "hop": 64, "output": get_rms(y, frame_length=256, hop_length=64).squeeze(0).tolist()}

ref["slicer"] = []
for sr, layout in [
    (40000, [(0.3, False), (2.0, True), (0.6, False), (1.0, True), (0.2, False), (5.0, True), (1.5, False), (2.5, True), (0.8, False)]),
    (32000, [(1.2, False), (9.5, True), (0.45, False), (0.7, True), (2.2, False), (12.0, True)]),
]:
    audio = speech_like(sr, layout)
    slicer = Slicer(sr=sr, threshold=-42, min_length=1500, min_interval=400, hop_size=15, max_sil_kept=500)
    chunks = slicer.slice(audio)
    bounds = []
    for c in chunks:
        s = int(c.__array_interface__["data"][0] - audio.__array_interface__["data"][0]) // audio.itemsize
        bounds.append([s, s + len(c)])
    ref["slicer"].append({"sr": sr, "layout": layout, "chunks": bounds, "clips": upstream_clips(audio, sr)})

(OUT / "reference.json").write_text(json.dumps(ref))
print("wrote", OUT / "reference.json")
