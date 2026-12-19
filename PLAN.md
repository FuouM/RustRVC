# RustRVC — Plan

A Rust rewrite of this RVC WebUI fork: no Python at runtime, a native Tauri app with
the SoulWindow look, and the same results as the Python pipeline. Built the way
[Sabitori](https://github.com/FuouM/Sabitori) is: networks on ONNX Runtime through
[yojin](https://github.com/FuouM/yojin) (DirectML, WebGPU, CPU), DSP in Rust, a
headless CLI over the same engine, and a one-time Python converter for model weights.

The Python code in this repo (`infer/`, `train/`, `webui.py`, `realtime_gui.py`,
`tools/`) stays as the reference implementation until the Rust side covers it; parity
fixtures and the converter read from it.

## Decisions

| Topic | Choice |
|---|---|
| Network runtime | `ort` through yojin: DirectML, WebGPU plugin EP, CPU; memory guard and GPU hang safety as in Sabitori. |
| DSP | Rust on the CPU (`realfft`). Every step checked against the library the Python pipeline calls (SciPy, librosa, NumPy, faiss, torch). |
| Networks | HuBERT/ContentVec (v1: layer 9 + `final_proj`, 256-d; v2: layer 12, 768-d), RMVPE, and each voice's synthesiser, exported to ONNX once by `converter/` (uv project). |
| Pitch | RMVPE first (the WebUI's default and best). PM (Praat autocorrelation) and FCPE later. |
| Retrieval | `added_*.index` (faiss IVF-Flat) read natively in Rust (`index.rs`); no faiss, no conversion. |
| Voices | A voice's `.pth` is exported to ONNX by the converter (random noise as inputs, so runs are seeded and reproducible). Later: substitute `.pth` weights into a shared template graph in Rust, so importing a voice needs no Python. |
| CLI | `rustrvc-cli`: the scriptable surface (`convert`, `voices`, `speakers`, `index-info`, `devices`, `models-dir`), `--json`, non-zero exit on failure. `convert` mirrors `infer/cli.py`'s flags. |
| GPU safety | yojin's ledger in `<models>/.gpu-safety.json`. Voices are the user's own exports, so GPU sessions use `Policy::Prove`: a graph's first run on a GPU records its proof; a lost device still locks GPU work until it is cleared. |
| UI | Tauri v2 + Solid 2 + `soulwindow` (pinned tag), like Sabitori. |
| Portable | Models folder next to the executable (`models/`), or `RUSTRVC_MODELS_DIR`; settings next to the executable. Nothing in per-user folders. |

## Phases

1. **Core DSP (PR 1).** Workspace, audio decode/resample/encode, the 48 Hz high-pass
   (`filtfilt`), RMVPE's log-mel front end, RMVPE decode, pitch post-processing,
   `change_rms`, the long-audio cut points, faiss IVF-Flat reader and retrieval. CI:
   fmt, clippy, tests on Linux and Windows. Reference fixtures from the Python libraries.
2. **Engine, converter, CLI (PR 2).** `converter/` exports HuBERT, RMVPE and voice
   `.pth` files to ONNX with a manifest; the engine loads them through yojin and runs
   `Pipeline.pipeline` end to end; `rustrvc-cli convert`.
3. **App (PR 3).** Tauri + SoulWindow: queue of input files, voice picker, conversion
   settings (pitch, F0 method, index rate, protect, RMS mix, resample, speaker), output
   format and folder, backend and memory, progress.
4. **Realtime.** `infer/rtrvc.py` + `realtime_gui.py` in Rust: `cpal` audio I/O, the
   block/extra/crossfade buffers, SOLA, the streaming synthesiser graph (`skip_head`,
   `return_length`, formant resize), input/output noise gate. A second synthesiser
   export with those inputs.
5. **Model tools.** Checkpoint info, merge, extract small model, change speaker names
   (`train/process_ckpt.py`), on the `.pth` reader.
6. **More pitch methods.** PM (port Praat's `to_pitch_ac`), FCPE (ONNX).
7. **Training.** `crates/rustrvc-train`, stacked PRs: dataset preparation
   (preprocess, pitch and HuBERT extraction on the conversion networks, file list,
   retrieval index with faiss' k-means and IVF-Flat writer), then the synthesiser,
   discriminators and losses on [burn](https://burn.dev) (CUDA, Vulkan/DX12/Metal
   through wgpu, CPU), then the training loop, checkpoints and the voice export.
   Checked on CPU against PyTorch and with a full-size v2 40k run; not yet trained on
   a GPU or on real recordings. Left: fp16/autocast, multi-speaker manifests,
   `trained_*.index`, building the ONNX voice in Rust (so `convert.py voice` can go).
8. **Separation and VST.** Source separation is Sabitori's job (shared yojin);
   `RVCRealtimeVST`'s Python worker is replaced by the Rust realtime engine.

## Checks so far (no GPU)

- Converter, random weights in the WebUI's formats (`convert.py selftest`): ONNX Runtime
  CPU vs torch, HuBERT v1/v2 118–119 dB, RMVPE 142 dB, voices (v1 40k, v2 48k, with
  and without pitch) 119–129 dB, at lengths other than the traced one.
- End to end, `rustrvc-cli convert` (ONNX Runtime CPU) vs the WebUI's own
  `Pipeline.pipeline` (torch CPU) on the same random networks and noise
  (`converter/golden.py`): same length, 72–79 dB SNR against the WebUI's int16 output
  (7 s clips, v2 48k with pitch and v1 40k without; a 96 s clip cut in 3 pieces, v1 40k
  with pitch, index rate 0.5, protect 0.2).
- The app (`src-tauri` + `src/`, Linux under Xvfb, ONNX Runtime CPU): it lists the
  voices, queues a file from the file dialog and converts it; the output is bit-identical
  to `rustrvc-cli convert` with the same settings.
- Not yet: real voices by ear, the app on Windows, DirectML and WebGPU (RMVPE's GRU may need the RNN
  unrolling Sabitori does for the WebGPU EP).

## Reference facts

- **Input.** `load_audio(file, 16000)`: FFmpeg to mono 16 kHz; `vc_single` scales the
  input down when its peak is above 0.95.
- **Pipeline.** High-pass `butter(5, 48 Hz, "high", fs=16000)` + `filtfilt`; reflect
  pad `x_pad` s; pitch over the whole padded input once (RMVPE: log-mel 128 bands,
  n_fft 1024, hop 160, fmin 30, fmax 8000, HTK mel + Slaney norm, network padded to a
  multiple of 32 frames, threshold 0.03); unvoiced frames filled by `np.interp`; shift
  `2^(key/12)`; coarse pitch on the mel scale 50–1100 Hz to 1–255 (`np.rint`).
- **Cutting.** Audio longer than `x_max` s is cut every `x_center` s at the quietest
  10 ms window within `x_query` s (`Segmenting`: 3/10/60/65 for fp16 cards, 1/6/38/41
  fp32, 1/5/30/32 at 4 GB or less).
- **Per piece.** HuBERT features → faiss retrieval (k 8, the index's `nprobe`, weights
  `1/d²`) blended by `index_rate` → features repeated ×2 (nearest) to the 10 ms frame →
  `protect`: unvoiced frames keep `protect` of the retrieved features → synthesiser
  (`enc_p`, `z = m + exp(logs)·ε·0.66666`, reverse flow, NSF-HiFiGAN with a sine source
  plus noise) → trim `x_pad` s of output each side.
- **Output.** Pieces concatenated; `change_rms` when `rms_mix_rate ≠ 1` (half-second
  RMS envelopes, torch linear interpolation); `librosa.resample` to `resample_sr` when it
  differs and is ≥ 16 kHz; scaled to peak 0.99 when it would clip; int16.
- **faiss.** RVC indexes are `IVF{n},Flat`, L2, `nprobe` 1, written by
  `faiss.write_index`; ids are 0..n in insertion order, so a hit's stored vector is
  `reconstruct_n(0, ntotal)[id]`. A missing neighbour (fewer than 8 in the probed lists)
  has distance `FLT_MAX` and weight 0.
- **Precision.** The 48 Hz high-pass in (b, a) form has poles near 1: SciPy 1.16 and
  1.18 differ by 4e-8 on the same input; fixtures are judged at that scale.
