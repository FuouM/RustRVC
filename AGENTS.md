# RustRVC — agent notes

Rust rewrite of this RVC WebUI fork. Read `PLAN.md` first: phases, decisions,
reference facts. The Python code (`infer/`, `train/`, `webui.py`, `realtime_gui.py`,
`tools/`) is the reference implementation; port its behaviour, do not edit it.

## Layout

- `crates/rustrvc-core`: engine, no Tauri. `audio` (Symphonia decode, mono, resample to
  16 kHz, peak limit), `resample` (resampy `kaiser_best`/`kaiser_fast`), `encode` (mono
  WAV, FLAC, MP3), `dsp` (48 Hz high-pass `filtfilt`, reflect pad, RMS, torch-style linear
  interpolation, `change_rms`), `mel` (RMVPE's log-mel), `f0` (RMVPE decode, unvoiced
  fill, key shift, coarse pitch), `index` (faiss IVF-Flat reader, search, retrieval
  blend), `segment` (long-audio cut points and pieces).
- `crates/rustrvc-core`, the engine side: `catalog` (models folder, `base.json` and
  `voice.json` manifests), `settings` (`settings.json`: path, atomic save, the
  `modelsDir` lookup; the app and the CLI share it), `noise` (the synthesiser's seeded
  noise, counter-based so Python can rebuild it), `engine` (yojin sessions for HuBERT,
  RMVPE and one voice; `Engine::convert` is `Pipeline.pipeline`; `engine/options.rs` holds
  the request and result types, `engine/nets.rs` one run of each network).
- `crates/rustrvc-cli`: `rustrvc-cli`, the scriptable surface; `convert` mirrors
  `infer/cli.py`. The ONNX Runtime libraries come from yojin's `download_ort.ps1 -Dest .`
  (or `download_ort.sh .`) and are staged next to the executables when present;
  `RUSTRVC_RUNTIME_DIR` points elsewhere.
- `crates/rustrvc-train`: training, as the WebUI's training tab runs it, in an
  experiment folder laid out like `logs/<name>` (`experiment`). `preprocess`
  (`train/preprocess.py`: decode at the training rate, 48 Hz `lfilter` high-pass from
  `filter`, `slicer` = `slicer2.py`, 3.7 s clips, peak mix, 16 kHz copies), `extract`
  (pitch and HuBERT features through `rustrvc_core::engine::Extractor`, the conversion
  networks), `filelist` (`filelist.txt`, `config.json` from `config`, the silent `mute`
  clip), `retrieval` (`train_index.py`, on `rustrvc_core::index` + `kmeans`), `npy`.
  `model`: the synthesiser and the multi-period discriminator on burn (devices chosen
  at run time: CPU always, `cuda`/`wgpu` features), field names = PyTorch's so
  `model::weights` maps a `state_dict` (flow couplings 0/2/4/6, `discriminators.0` the
  scale one); randomness passed in (`TrainNoise`); `model::mel` (spectrogram, Slaney
  filters, the differentiable mel), `model::loss`. `pth`: reads state dicts (burn's
  PyTorch reader) and writes `torch.save`'s zip/pickle. `data` (`TextAudioLoaderMultiNSFsid`,
  the bucket sampler, collate), `trainer` (`train/train.py`: AdamW, the exponential
  learning rate, discriminator then generator step, `G_*.pth`/`D_*.pth` with the
  optimiser beside them as burn's `.optim`, resume, pretrained weights), `export`
  (`savee`: the f16 small model that `converter/convert.py voice` takes). Binary
  `rustrvc-train` (`preprocess`, `extract`, `filelist`, `index`, `train`, `export`);
  `rustrvc_train::device` parses `--device`. The model and training tests run on
  `RUSTRVC_TEST_DEVICE` (default `cpu`): `RUSTRVC_TEST_DEVICE=wgpu cargo test -p
  rustrvc-train --features wgpu` runs them on Vulkan, also on Mesa's software driver
  (`mesa-vulkan-drivers`) where there is no GPU. Fixtures from
  `tests/fixtures/make_fixtures.py` and `make_model_fixtures.py` (run with the
  converter's environment; weights and inputs come from a shared formula, the JSON
  holds sampled outputs).
- `src-tauri` (crate `rustrvc`): the Tauri app's commands (`lib.rs`; they return
  `error::CmdResult`, a string for the UI, and run file and model work through
  `error::blocking`), the conversion
  queue and its worker thread (`job.rs`: one engine kept between jobs while its settings
  and models folder stay the same; outputs `<input>_<voice>.<ext>`, never overwriting),
  the settings commands (`settings.rs`, over `rustrvc_core::settings`).
- `src/`: Solid 2 + `soulwindow` (pinned tag) frontend in Sabitori's DAW layout:
  `App.tsx` (state, menu, transport, banners; settings saved on each change),
  `Inspector.tsx`, `Queue.tsx`, `StatusBar.tsx`, `settings.ts` (the settings' shape,
  defaults and choices, and the `start_job` request they make), `api.ts` (command and
  event types; keep them in step with the Rust structs), `app.css` (`@layer app`, SoulWindow tokens only). `npm run dev` with
  `npm run tauri dev`; `src-tauri` embeds `dist/`, so `npm run build` comes before cargo.
- `converter/` (uv project): `convert.py base|voice|selftest` exports HuBERT, RMVPE and
  voices with the repo's own torch modules and checks each against torch;
  `rvc_onnx.py` holds the export forms (traceable relative attention, noise as inputs);
  `golden.py` runs the WebUI's `Pipeline.pipeline` against a `rustrvc-cli` output.
- `crates/rustrvc-core/tests/reference.rs`: parity with the Python pipeline's libraries;
  fixtures from `tests/fixtures/make_fixtures.py` (seeded; rerun it when a fixture's
  inputs change and commit `reference.json` and `rvc_ivf_flat.index`).
- `audio`, `encode` and `resample` are ported from Sabitori (same author); keep fixes in
  step where they apply to both.

## Rules

- Every step that mirrors Python names the function it mirrors in its doc comment and is
  checked against that library's output in `tests/reference.rs`, not only against
  hand-made values.
- No machine-specific paths in repo files; nothing written to per-user folders.
- A change to the converter's export forms must keep `convert.py selftest` passing and
  `golden.py` at the levels PLAN.md records; a manifest change bumps its format and the
  Rust side's `*_FORMATS`.
- Solid 2 rules as in Sabitori: `createEffect` takes two functions, props are read as
  values, no signal writes in an owned scope (event handlers, `onSettled`).
- Verify before every commit: `npm run build`, `cargo fmt --all --check`, `cargo clippy --workspace
  --all-targets -- -D warnings`, `cargo test --workspace`, `uvx ruff check converter`.
- Code changes go to `main` through pull requests.
