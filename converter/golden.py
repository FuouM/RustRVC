"""Golden check: the repo's own Python pipeline (`infer/vc/pipeline.py`, torch on the CPU)
against a file `rustrvc-cli convert` wrote, on the same 16 kHz input and the same noise.

    uv run --project converter python converter/golden.py --pth MODEL.pth --hubert DIR --rmvpe FILE \
        [--index FILE] --input IN_16K.wav --rust OUT.wav [--pitch N] [--index-rate R] [--protect P] \
        [--rms-mix-rate R] [--seed S] [--segment small|medium|large] [--speaker ID]

The input must be a 16 kHz mono file (resample it first) so both sides start from the same
samples: the WebUI decodes with FFmpeg and RustRVC with Symphonia. Write the Rust output
as `--format wav32f` with the same options. Prints the SNR of the Rust output against the
Python one; the Python output is int16, as the WebUI writes it.

The synthesiser's `randn_like` draws are replaced by RustRVC's counter-based noise
(`crates/rustrvc-core/src/noise.rs`), reproduced here in NumPy.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

MASK = (1 << 64) - 1
SEGMENTS = {"small": (1, 5, 30, 32), "medium": (1, 6, 38, 41), "large": (3, 10, 60, 65)}


def splitmix64(x):
    """Vectorised SplitMix64 on uint64 arrays (wrapping arithmetic)."""
    with np.errstate(over="ignore"):
        z = (x + np.uint64(0x9E3779B97F4A7C15)).astype(np.uint64)
        z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)).astype(np.uint64)
        z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)).astype(np.uint64)
        return z ^ (z >> np.uint64(31))


def gaussian(seed, piece, stream, n):
    """`noise::gaussian` of rustrvc-core."""
    s = int(splitmix64(np.array([seed], dtype=np.uint64))[0])
    key = (s ^ ((piece * 0xD1B54A32D192ED03) & MASK) ^ ((stream * 0x8CB92BA72F3D8DD7) & MASK)) & MASK
    key = int(splitmix64(np.array([key], dtype=np.uint64))[0])
    i = np.arange(n, dtype=np.uint64)
    with np.errstate(over="ignore"):
        a = splitmix64(np.uint64(key) + np.uint64(2) * i)
        b = splitmix64(np.uint64(key) + np.uint64(2) * i + np.uint64(1))
    u1 = ((a >> np.uint64(11)) + np.uint64(1)).astype(np.float64) / float(1 << 53)
    u2 = (b >> np.uint64(11)).astype(np.float64) / float(1 << 53)
    return (np.sqrt(-2.0 * np.log(u1)) * np.cos(2 * np.pi * u2)).astype(np.float32)


class NoiseFeed:
    """Hands out RustRVC's noise for each `randn_like` of the synthesiser: per piece, the
    flow prior (stream 0) and then, with pitch, the NSF source (stream 1)."""

    def __init__(self, seed, f0):
        self.seed, self.f0, self.calls = seed, f0, 0

    def __call__(self, t, *args, **kwargs):
        per_piece = 2 if self.f0 else 1
        piece, stream = divmod(self.calls, per_piece)
        self.calls += 1
        return torch.from_numpy(gaussian(self.seed, piece, stream, t.numel()).reshape(t.shape)).to(t.dtype)


def read_wav(path):
    import soundfile as sf

    x, rate = sf.read(str(path), dtype="float32", always_2d=True)
    return x.mean(axis=1), rate


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pth", required=True)
    p.add_argument("--hubert", required=True, help="Transformers HuBERT folder")
    p.add_argument("--rmvpe", required=True, help="rmvpe.pt")
    p.add_argument("--index")
    p.add_argument("--input", required=True, help="16 kHz mono WAV")
    p.add_argument("--rust", required=True, help="rustrvc-cli's output (wav32f)")
    p.add_argument("--pitch", type=int, default=0)
    p.add_argument("--index-rate", type=float, default=0.75)
    p.add_argument("--protect", type=float, default=0.33)
    p.add_argument("--rms-mix-rate", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--speaker", type=int)
    p.add_argument("--segment", choices=sorted(SEGMENTS), default="medium")
    p.add_argument("--save", help="also write the Python output here (16-bit WAV)")
    args = p.parse_args(argv)

    from infer.hubert import HubertModelWithFinalProj
    from infer.vc.pipeline import Pipeline

    import rvc_onnx

    torch.set_num_threads(min(6, os.cpu_count() or 1))
    audio, rate = read_wav(args.input)
    if rate != 16000:
        raise SystemExit(f"{args.input}: {rate} Hz; resample it to 16 kHz first")
    peak = np.abs(audio).max() / 0.95
    if peak > 1:
        audio /= peak

    cpt = torch.load(args.pth, map_location="cpu", weights_only=True)
    net, version, f0, config = rvc_onnx.build_synthesizer(cpt)
    tgt_sr = {"32k": 32000, "40k": 40000, "48k": 48000}.get(config[-1], config[-1])
    hubert = HubertModelWithFinalProj.from_pretrained(args.hubert, local_files_only=True, attn_implementation="eager").eval()
    os.environ["rmvpe_root"] = str(Path(args.rmvpe).parent)
    if Path(args.rmvpe).name != "rmvpe.pt":
        raise SystemExit("--rmvpe must be a file named rmvpe.pt (the pipeline loads <dir>/rmvpe.pt)")

    x_pad, x_query, x_center, x_max = SEGMENTS[args.segment]
    config_ns = argparse.Namespace(x_pad=x_pad, x_query=x_query, x_center=x_center, x_max=x_max, is_half=False, device="cpu")
    pipeline = Pipeline(tgt_sr, config_ns)
    speaker = args.speaker
    if speaker is None:
        ids = [int(s["id"]) for s in cpt.get("speaker_info", []) or []]
        speaker = min(ids) if ids else 0

    original = torch.randn_like
    torch.randn_like = NoiseFeed(args.seed, f0)
    try:
        with torch.no_grad():
            out = pipeline.pipeline(
                hubert, net, speaker, audio, [0, 0, 0], args.pitch, "rmvpe", args.index or "", args.index_rate,
                f0, tgt_sr, 0, args.rms_mix_rate, version, args.protect,
            )
    finally:
        torch.randn_like = original
    python = out.astype(np.float32) / 32768.0
    if args.save:
        import soundfile as sf

        sf.write(args.save, out, tgt_sr, subtype="PCM_16")

    rust, rust_rate = read_wav(args.rust)
    if rust_rate != tgt_sr:
        raise SystemExit(f"{args.rust}: {rust_rate} Hz, the voice writes {tgt_sr} Hz (leave --resample-sr at 0)")
    if len(rust) != len(python):
        raise SystemExit(f"length differs: Rust {len(rust)} samples, Python {len(python)}")
    err = rust.astype(np.float64) - python
    snr = 10 * np.log10(np.sum(python.astype(np.float64) ** 2) / max(np.sum(err**2), 1e-30))
    print(f"{len(rust)} samples at {tgt_sr} Hz; SNR of RustRVC vs the Python pipeline: {snr:.1f} dB (max |diff| {np.abs(err).max():.2e})")


if __name__ == "__main__":
    sys.exit(main())
