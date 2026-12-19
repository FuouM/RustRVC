"""Export RVC's networks to ONNX for RustRVC, and check each export against torch.

    uv run --project converter python converter/convert.py base [--hubert DIR] [--rmvpe FILE] [--models DIR]
    uv run --project converter python converter/convert.py voice MODEL.pth [--index FILE] [--name NAME] [--models DIR]
    uv run --project converter python converter/convert.py selftest [--keep DIR]

`base` writes `<models>/base/{hubert_v1.onnx, hubert_v2.onnx, rmvpe.onnx, base.json}`
from the WebUI's `assets/hubert_base` (Transformers format) and `assets/rmvpe/rmvpe.pt`.
`voice` writes `<models>/voices/<name>/{model.onnx, voice.json[, <index>]}` from a small
model (`assets/weights/*.pth`) and, if given, copies its `added_*.index`.
`selftest` makes randomly initialised sources of every kind in the WebUI's formats and
runs `base` and `voice` on them (no downloads; faiss, if installed, makes their indexes).

Every export is run on ONNX Runtime (CPU) at two lengths and compared with the torch
modules it came from; the export fails below the SNR bar. `<models>` is
`RUSTRVC_MODELS_DIR`, else `models/` at the repo root (where `rustrvc-cli` looks when
run from the repo).
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

import rvc_onnx
from rvc_onnx import REPO

CONVERTER_VERSION = "0.1.0"
# Manifest formats rustrvc-core reads (models.rs).
BASE_FORMAT = 1
VOICE_FORMAT = 1
OPSET = 17
# ORT CPU vs torch CPU, fp32 both sides.
SNR_BAR_DB = 60.0


def models_dir(arg):
    if arg:
        return Path(arg)
    env = os.environ.get("RUSTRVC_MODELS_DIR")
    return Path(env) if env else REPO / "models"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def snr_db(reference, test):
    reference = np.asarray(reference, dtype=np.float64)
    err = np.asarray(test, dtype=np.float64) - reference
    num, den = float(np.sum(reference**2)), float(np.sum(err**2))
    if den == 0.0:
        return float("inf")
    return 10.0 * np.log10(num / den)


def export(module, args, path, input_names, output_names, dynamic_axes):
    # A wrapper starts in training mode, and torch.onnx.export restores the mode it found,
    # which would leave the wrapped network training (dropout on) after the export.
    module.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            module,
            args,
            str(path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=OPSET,
            dynamo=False,
            do_constant_folding=True,
        )


def run_ort(path, feeds):
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    return sess.run(None, {k: v.numpy() if isinstance(v, torch.Tensor) else v for k, v in feeds.items()})[0]


def check(name, results):
    """`results`: (label, snr) pairs; raises below the bar."""
    worst = min(s for _, s in results)
    print(f"  {name}: " + ", ".join(f"{label} {s:.1f} dB" for label, s in results))
    if worst < SNR_BAR_DB:
        raise SystemExit(f"{name}: ONNX Runtime differs from torch ({worst:.1f} dB < {SNR_BAR_DB} dB)")
    return worst


# --- HuBERT / ContentVec ------------------------------------------------------------


class HubertV1(nn.Module):
    """RVC v1 features: hidden state 9 through `final_proj` (256-d)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, source):
        out = self.model(input_values=source, attention_mask=None, output_hidden_states=True, return_dict=True)
        return self.model.final_proj(out.hidden_states[9])


class HubertV2(nn.Module):
    """RVC v2 features: the last hidden state (768-d)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, source):
        return self.model(input_values=source, attention_mask=None, output_hidden_states=False, return_dict=True).last_hidden_state


def export_hubert(model, out_dir):
    """`extract_hubert_features` (no padding mask, as `Pipeline.vc` calls it) for v1 and v2."""
    model = model.eval().float()
    results = {}
    for name, wrapper in (("hubert_v1", HubertV1(model)), ("hubert_v2", HubertV2(model))):
        path = out_dir / f"{name}.onnx"
        export(wrapper, (torch.randn(1, 16000),), path, ["source"], ["features"], {"source": {1: "samples"}, "features": {1: "frames"}})
        snrs = []
        for n in (16000, 16000 * 3 + 777):
            x = torch.randn(1, n) * 0.3
            with torch.no_grad():
                ref = wrapper(x).numpy()
            got = run_ort(path, {"source": x})
            assert got.shape == ref.shape, (got.shape, ref.shape)
            snrs.append((f"{n} samples", snr_db(ref, got)))
        results[name] = check(name, snrs)
    return results


def load_hubert(directory):
    from infer.hubert import HubertModelWithFinalProj
    from transformers import HubertConfig

    directory = Path(directory)
    if not (directory / "config.json").is_file():
        raise SystemExit(f"{directory}: no Transformers HuBERT model (config.json) there")
    config = HubertConfig.from_pretrained(str(directory), local_files_only=True)
    if not hasattr(config, "classifier_proj_size"):
        raise SystemExit(f"{directory}: the config has no classifier_proj_size (final_proj), needed for v1 features")
    return HubertModelWithFinalProj.from_pretrained(str(directory), local_files_only=True, attn_implementation="eager")


# --- RMVPE --------------------------------------------------------------------------


def export_rmvpe(model, out_dir):
    """`RMVPE.mel2hidden`'s network: log-mel [1, 128, T] (T a multiple of 32) -> salience [1, T, 360]."""
    model = model.eval().float()
    path = out_dir / "rmvpe.onnx"
    export(model, (torch.randn(1, 128, 64),), path, ["mel"], ["hidden"], {"mel": {2: "frames"}, "hidden": {1: "frames"}})
    snrs = []
    for frames in (96, 320):
        mel = torch.randn(1, 128, frames) - 4.0
        with torch.no_grad():
            ref = model(mel).numpy()
        got = run_ort(path, {"mel": mel})
        snrs.append((f"{frames} frames", snr_db(ref, got)))
    return check("rmvpe", snrs)


def load_rmvpe(path):
    from infer.rmvpe import E2E

    model = E2E(4, 1, (2, 2))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


def write_base(out_dir, sources, snrs):
    manifest = {
        "format": BASE_FORMAT,
        "kind": "rvcBase",
        "converter": CONVERTER_VERSION,
        "opset": OPSET,
        "hubert": {"v1": {"onnx": "hubert_v1.onnx", "dim": 256}, "v2": {"onnx": "hubert_v2.onnx", "dim": 768}, "sampleRate": 16000},
        "rmvpe": {"onnx": "rmvpe.onnx", "frameMultiple": 32, "bins": 360},
        "sources": sources,
        "parityDb": snrs,
    }
    (out_dir / "base.json").write_text(json.dumps(manifest, indent=2))


def cmd_base(args):
    out_dir = models_dir(args.models) / "base"
    hubert_dir = Path(args.hubert or REPO / "assets" / "hubert_base")
    rmvpe_path = Path(args.rmvpe or REPO / "assets" / "rmvpe" / "rmvpe.pt")
    if not rmvpe_path.is_file():
        raise SystemExit(f"{rmvpe_path}: no RMVPE checkpoint there")
    print(f"HuBERT from {hubert_dir}")
    snrs = export_hubert(load_hubert(hubert_dir), out_dir)
    print(f"RMVPE from {rmvpe_path}")
    snrs["rmvpe"] = export_rmvpe(load_rmvpe(rmvpe_path), out_dir)
    weights = [p for p in hubert_dir.iterdir() if p.suffix in (".bin", ".safetensors")]
    sources = {"hubert": {"dir": hubert_dir.name, "files": {p.name: sha256(p) for p in weights}}, "rmvpe": {"file": rmvpe_path.name, "sha256": sha256(rmvpe_path)}}
    write_base(out_dir, sources, snrs)
    print(f"wrote {out_dir}")


# --- Voices ---------------------------------------------------------------------------


def voice_inputs(net, f0, frames, dim, hop, inter, seed):
    g = torch.Generator().manual_seed(seed)
    phone = torch.randn(1, frames, dim, generator=g)
    lengths = torch.tensor([frames], dtype=torch.long)
    sid = torch.tensor([0], dtype=torch.long)
    z_noise = torch.randn(1, inter, frames, generator=g)
    if not f0:
        return {"phone": phone, "phone_lengths": lengths, "sid": sid, "z_noise": z_noise}
    pitchf = 120 + 80 * torch.rand(1, frames, generator=g)
    pitchf[:, frames // 3 : frames // 2] = 0  # an unvoiced stretch
    mel = 1127 * torch.log(1 + pitchf / 700)
    mel_min, mel_max = 1127 * np.log(1 + 50 / 700), 1127 * np.log(1 + 1100 / 700)
    coarse = torch.where(mel > 0, (mel - mel_min) * 254 / (mel_max - mel_min) + 1, mel).clamp(1, 255).round().long()
    sine_noise = torch.randn(1, frames * hop, 1, generator=g)
    return {"phone": phone, "phone_lengths": lengths, "pitch": coarse, "pitchf": pitchf, "sid": sid, "z_noise": z_noise, "sine_noise": sine_noise}


def export_voice_net(net, version, f0, config, path):
    """Exports and checks one synthesiser; returns (manifest fields, worst SNR)."""
    dim = 768 if version == "v2" else 256
    hop = int(np.prod(config[12]))
    inter = int(config[2])
    sr = config[-1]
    sr = {"32k": 32000, "40k": 40000, "48k": 48000}.get(sr, sr)
    if f0:
        wrapper = rvc_onnx.VoiceF0(net)
        names = ["phone", "phone_lengths", "pitch", "pitchf", "sid", "z_noise", "sine_noise"]
        axes = {"phone": {1: "frames"}, "pitch": {1: "frames"}, "pitchf": {1: "frames"}, "z_noise": {2: "frames"}, "sine_noise": {1: "samples"}, "audio": {2: "samples"}}
    else:
        wrapper = rvc_onnx.VoiceNoF0(net)
        names = ["phone", "phone_lengths", "sid", "z_noise"]
        axes = {"phone": {1: "frames"}, "z_noise": {2: "frames"}, "audio": {2: "samples"}}
    # References first, with the unmodified attention.
    checks = []
    for frames, seed in ((50, 1), (233, 2)):
        feeds = voice_inputs(net, f0, frames, dim, hop, inter, seed)
        with torch.no_grad():
            if f0:
                ref = rvc_onnx.reference_f0(net, *[feeds[n] for n in names])
            else:
                ref = rvc_onnx.reference_no_f0(net, *[feeds[n] for n in names])
        checks.append((frames, feeds, ref.numpy()))
    with rvc_onnx.traceable_attention():
        example = voice_inputs(net, f0, 40, dim, hop, inter, 0)
        export(wrapper, tuple(example[n] for n in names), path, names, ["audio"], axes)
    snrs = []
    for frames, feeds, ref in checks:
        got = run_ort(path, feeds)
        assert got.shape == ref.shape, (got.shape, ref.shape)
        snrs.append((f"{frames} frames", snr_db(ref, got)))
    worst = check(path.parent.name, snrs)
    fields = {"version": version, "f0": bool(f0), "sampleRate": int(sr), "hop": hop, "featureDim": dim, "interChannels": inter, "speakers": int(config[-3])}
    return fields, worst


def cmd_voice(args):
    src = Path(args.model)
    cpt = torch.load(src, map_location="cpu", weights_only=True)
    if "weight" not in cpt or "config" not in cpt:
        raise SystemExit(f"{src}: not an RVC small model (no 'weight'/'config'); export the inference model from training first")
    net, version, f0, config = rvc_onnx.build_synthesizer(cpt)
    name = args.name or src.stem
    out_dir = models_dir(args.models) / "voices" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{src.name}: RVC {version}, {'with' if f0 else 'without'} pitch, {config[-1]}")
    fields, worst = export_voice_net(net, version, f0, config, out_dir / "model.onnx")
    speakers = []
    for item in cpt.get("speaker_info", []) or []:
        try:
            speakers.append({"id": int(item["id"]), "name": str(item["name"])})
        except (KeyError, TypeError, ValueError):
            continue
    index_name = None
    if args.index:
        index = Path(args.index)
        index_name = index.name
        shutil.copyfile(index, out_dir / index_name)
    manifest = {
        "format": VOICE_FORMAT,
        "kind": "rvcVoice",
        "converter": CONVERTER_VERSION,
        "opset": OPSET,
        "name": name,
        "onnx": "model.onnx",
        **fields,
        "speakerInfo": sorted(speakers, key=lambda s: s["id"]),
        "index": index_name,
        "source": {"file": src.name, "sha256": sha256(src), "info": str(cpt.get("info", ""))},
        "parityDb": worst,
    }
    (out_dir / "voice.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"wrote {out_dir}")


# --- Self-test --------------------------------------------------------------------------


def random_sources(root):
    """Randomly initialised sources in the formats the WebUI keeps: a Transformers HuBERT
    folder, `rmvpe.pt`, and RVC small models (`{"weight", "config", "version", "f0"}`)
    for v1 40k and v2 48k, with and without pitch. Seeded."""
    from infer.hubert import HubertModelWithFinalProj
    from infer.rmvpe import E2E
    from transformers import HubertConfig

    torch.manual_seed(0)
    cfg = HubertConfig(classifier_proj_size=256)
    HubertModelWithFinalProj(cfg).save_pretrained(str(root / "hubert_base"), safe_serialization=True)
    (root / "rmvpe").mkdir(parents=True, exist_ok=True)
    torch.save(E2E(4, 1, (2, 2)).state_dict(), root / "rmvpe" / "rmvpe.pt")
    voices = []
    for version, sr in (("v1", "40k"), ("v2", "48k")):
        spec = json.loads((REPO / "configs" / version / f"{sr}.json").read_text())
        model, data = spec["model"], spec["data"]
        config = [
            data["filter_length"] // 2 + 1, 32, model["inter_channels"], model["hidden_channels"], model["filter_channels"],
            model["n_heads"], model["n_layers"], model["kernel_size"], model["p_dropout"], model["resblock"],
            model["resblock_kernel_sizes"], model["resblock_dilation_sizes"], model["upsample_rates"],
            model["upsample_initial_channel"], model["upsample_kernel_sizes"], model["spk_embed_dim"],
            model["gin_channels"], data["sampling_rate"],
        ]
        for f0 in (1, 0):
            net = rvc_onnx.SYNTHESIZERS[(version, f0)](*config, is_half=False)
            weight = {k: v for k, v in net.state_dict().items() if not k.startswith("enc_q.")}
            path = root / "weights" / f"random_{version}_{sr}_{'f0' if f0 else 'nof0'}.pth"
            path.parent.mkdir(parents=True, exist_ok=True)
            info = "random weights (converter selftest)"
            speakers = [{"id": 0, "name": "Zero"}, {"id": 5, "name": "Five"}] if f0 else []
            torch.save({"weight": weight, "config": config, "info": info, "sr": sr, "f0": f0, "version": version, "speaker_info": speakers}, path)
            voices.append(path)
    return voices


def random_index(path, dim, seed):
    """An IVF-Flat index like the WebUI's `added_*.index` over random features (needs faiss)."""
    import faiss

    x = np.random.default_rng(seed).standard_normal((2000, dim)).astype(np.float32) * 0.1
    index = faiss.index_factory(dim, "IVF16,Flat")
    faiss.extract_index_ivf(index).nprobe = 1
    index.train(x)
    index.add(x)
    faiss.write_index(index, str(path))


def cmd_selftest(args):
    """Random sources of every kind, through `base` and `voice` as a user's would go."""
    root = Path(args.keep) if args.keep else Path(tempfile.mkdtemp(prefix="rustrvc-convert-"))
    try:
        sources = root / "sources"
        voices = random_sources(sources)
        models = root / "models"
        cmd_base(argparse.Namespace(hubert=str(sources / "hubert_base"), rmvpe=str(sources / "rmvpe" / "rmvpe.pt"), models=str(models)))
        for pth in voices:
            index = None
            try:
                index = sources / "weights" / f"added_IVF16_Flat_{pth.stem}.index"
                random_index(index, 768 if "_v2_" in pth.name else 256, len(pth.name))
            except ImportError:
                index = None
            cmd_voice(argparse.Namespace(model=str(pth), index=str(index) if index else None, name=pth.stem, models=str(models)))
        print(f"selftest passed{f'; sources and models in {root}' if args.keep else ''}")
    finally:
        if not args.keep:
            shutil.rmtree(root, ignore_errors=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("base", help="export HuBERT (v1, v2) and RMVPE")
    b.add_argument("--hubert", help="Transformers HuBERT folder (default assets/hubert_base)")
    b.add_argument("--rmvpe", help="rmvpe.pt (default assets/rmvpe/rmvpe.pt)")
    b.add_argument("--models", help="models folder (default RUSTRVC_MODELS_DIR or models/)")
    v = sub.add_parser("voice", help="export one voice (.pth small model)")
    v.add_argument("model", help="the .pth small model")
    v.add_argument("--index", help="its added_*.index, copied beside the export")
    v.add_argument("--name", help="voice name (default: the file name)")
    v.add_argument("--models", help="models folder (default RUSTRVC_MODELS_DIR or models/)")
    s = sub.add_parser("selftest", help="export random networks of every kind and check them")
    s.add_argument("--keep", help="keep the exports in this folder")
    args = p.parse_args(argv)
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    {"base": cmd_base, "voice": cmd_voice, "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
