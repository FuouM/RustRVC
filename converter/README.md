# RustRVC converter

A one-time export of RVC's networks to ONNX, so RustRVC runs them without Python. It
uses this repo's own torch modules (`infer/`) and checks every export against them on
ONNX Runtime (CPU) before writing it.

```powershell
# HuBERT (v1 and v2 features) and RMVPE, from the WebUI's assets/hubert_base and assets/rmvpe/rmvpe.pt
uv run --project converter python converter/convert.py base

# One voice: a small model from assets/weights, with its index
uv run --project converter python converter/convert.py voice assets/weights/Alto.pth --index assets/indices/added_IVF256_Flat_nprobe_1_Alto_v2.index
```

Exports go to `RUSTRVC_MODELS_DIR`, else `models/` at the repo root:
`models/base/` and `models/voices/<name>/` (see `crates/rustrvc-core/src/catalog.rs`).

- `convert.py selftest [--keep DIR]` builds random sources of every kind in the WebUI's
  formats (HuBERT folder, `rmvpe.pt`, v1/v2 small models with and without pitch, faiss
  indexes) and runs `base` and `voice` on them. No downloads.
- `golden.py` runs the WebUI's own `Pipeline.pipeline` on a 16 kHz input and compares it
  with a file `rustrvc-cli convert --format wav32f` wrote with the same options and seed.

The `.pth` files are read with `torch.load(weights_only=True)`: pickles that need code to
load are refused.
