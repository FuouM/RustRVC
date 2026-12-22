# RustRVC — agent notes

Rust rewrite of this RVC WebUI fork. Read `PLAN.md` first: phases, decisions,
reference facts. The Python code (`infer/`, `train/`, `webui.py`, `realtime_gui.py`,
`tools/`) is the reference implementation; port its behaviour, do not edit it.

## Layout

- `crates/rustrvc-core`: engine, no Tauri. `audio` (Symphonia decode, mono, resample to
  16 kHz, peak limit), `resample` (resampy `kaiser_best`/`kaiser_fast`), `encode` (WAV,
  FLAC, MP3), `dsp` (48 Hz high-pass `filtfilt`, reflect pad, RMS, torch-style linear
  interpolation, `change_rms`), `mel` (RMVPE's log-mel), `f0` (RMVPE decode, unvoiced
  fill, key shift, coarse pitch), `index` (faiss IVF-Flat reader, search, retrieval
  blend), `segment` (long-audio cut points and pieces).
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
- Verify before every commit: `cargo fmt --all --check`, `cargo clippy --workspace
  --all-targets -- -D warnings`, `cargo test --workspace`.
- Code changes go to `main` through pull requests.
