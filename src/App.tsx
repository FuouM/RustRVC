import { createMemo, createSignal, createStore, onSettled, Show, snapshot } from "solid-js";
import { open } from "@tauri-apps/plugin-dialog";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { Banner, Button, GroupBox, Icon, IconText, NumericUpDown, ProgressBar, SegmentedSwitch, Select, type SelectOption } from "soulwindow/solid";
import { MenuBar } from "soulwindow/solid/pro";
import {
  api,
  AUDIO_EXTENSIONS,
  errorText,
  fileName,
  SEGMENTS,
  shortPath,
  type Backend,
  type ModelsInfo,
  type OutputFormat,
  type SegmentSize,
  type Snapshot,
  type SystemInfo,
  type VoiceInfo,
} from "./api";
import { QueueList } from "./Queue";
import { Row } from "./Row";
import { createSettingsSaver, type LoadedSettings } from "./settingsFile";
import { sw, swSignals } from "./theme";

const FORMATS: { id: string; label: string; format: OutputFormat }[] = [
  { id: "wav16", label: "WAV · 16-bit", format: { kind: "wav", bits: 16 } },
  { id: "wav24", label: "WAV · 24-bit", format: { kind: "wav", bits: 24 } },
  { id: "wav32f", label: "WAV · 32-bit float", format: { kind: "wav", bits: 32 } },
  { id: "flac16", label: "FLAC · 16-bit", format: { kind: "flac", bits: 16 } },
  { id: "flac24", label: "FLAC · 24-bit", format: { kind: "flac", bits: 24 } },
  { id: "mp3-320", label: "MP3 · 320 kbps", format: { kind: "mp3", kbps: 320 } },
  { id: "mp3-192", label: "MP3 · 192 kbps", format: { kind: "mp3", kbps: 192 } },
];

const RESAMPLE: SelectOption[] = [
  { value: "0", label: "Voice's rate" },
  { value: "32000", label: "32 kHz" },
  { value: "40000", label: "40 kHz" },
  { value: "44100", label: "44.1 kHz" },
  { value: "48000", label: "48 kHz" },
];

interface Settings {
  /** Voice folder; "" = the first voice. */
  voice: string;
  /** Speaker id; null = the voice's default. Reset when the voice changes. */
  speaker: number | null;
  /** Semitones. */
  pitch: number;
  /** Index: the voice's own, a file of your choice, or none. */
  indexMode: "voice" | "custom" | "off";
  customIndex: string;
  indexRate: number;
  protect: number;
  rmsMixRate: number;
  resampleRate: number;
  segment: SegmentSize;
  seed: number;
  format: string;
  /** Where outputs go: next to each input, or `outDir`. */
  outMode: "next" | "custom";
  outDir: string;
  backend: Backend;
  adapter: number;
  /** 0 = every logical core. */
  cpuThreads: number;
}

/** The WebUI's defaults (index rate 0.75, protect 0.33, RMS mix 0.25); DirectML on Windows. */
const DEFAULTS: Settings = {
  voice: "",
  speaker: null,
  pitch: 0,
  indexMode: "voice",
  customIndex: "",
  indexRate: 0.75,
  protect: 0.33,
  rmsMixRate: 0.25,
  resampleRate: 0,
  segment: "medium",
  seed: 0,
  format: "wav16",
  outMode: "next",
  outDir: "",
  backend: navigator.userAgent.includes("Windows") ? "directml" : "cpu",
  adapter: 0,
  cpuThreads: 0,
};

const SEGMENT_TIPS: Record<SegmentSize, string> = {
  small: "Cuts long audio every 30 s: the least memory (RVC's setting for cards with 4 GB or less).",
  medium: "Cuts long audio every 38 s (RVC's setting without half precision).",
  large: "Cuts long audio every 60 s with 3 s of context: fewer joins, more memory.",
};

/** Focus is in a text control: keys type there. */
function typing(target: EventTarget | null): boolean {
  return target instanceof HTMLElement && (target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName));
}

export function App(props: { saved: LoadedSettings }) {
  const [settings, setSettings] = createStore<Settings>({ ...DEFAULTS, ...((props.saved.value ?? {}) as Partial<Settings>) });
  const [error, setError] = createSignal<string | null>(props.saved.error);
  const save = createSettingsSaver((m) => setError(m));
  const update = (patch: Partial<Settings>) => {
    const next = { ...snapshot(settings), ...patch };
    setSettings((s) => {
      Object.assign(s, patch);
    });
    save(next);
  };

  const [info, setInfo] = createSignal<SystemInfo | null>(null);
  const [models, setModels] = createSignal<ModelsInfo | null>(null);
  const [snap, setSnap] = createSignal<Snapshot>({ items: [], running: false, loaded: null, jobError: null });
  const [selected, setSelected] = createSignal<number | null>(null);
  const [dragging, setDragging] = createSignal(false);

  const rescan = async () => {
    try {
      setModels(await api.scanModels());
    } catch (e) {
      setError(`Models folder: ${errorText(e)}`);
    }
  };

  onSettled(() => {
    void api
      .systemInfo()
      .then(setInfo)
      .catch((e) => setError(errorText(e)));
    void rescan();
    void api.queueSnapshot().then(setSnap);
    const unlisten: (() => void)[] = [];
    void api.onQueue(setSnap).then((u) => unlisten.push(u));
    void getCurrentWebview()
      .onDragDropEvent((e) => {
        const p = e.payload;
        if (p.type === "enter" || p.type === "over") setDragging(true);
        else if (p.type === "leave") setDragging(false);
        else if (p.type === "drop") {
          setDragging(false);
          const audio = p.paths.filter((path) => AUDIO_EXTENSIONS.includes(path.split(".").pop()?.toLowerCase() ?? ""));
          if (audio.length) void api.queueAdd(audio).catch((err) => setError(errorText(err)));
        }
      })
      .then((u) => unlisten.push(u));
    const onKey = (e: KeyboardEvent) => {
      if (typing(e.target)) return;
      if (e.key === "o" && e.ctrlKey) {
        e.preventDefault();
        void browseFiles();
      } else if (e.key === "Enter" && e.ctrlKey) {
        e.preventDefault();
        void convert();
      } else if (e.key === "Escape" && snap().running) {
        void api.cancelJob();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      unlisten.forEach((u) => u());
    };
  });

  const readyVoices = createMemo(() => (models()?.voices ?? []).filter((v) => !v.error));
  const voice = createMemo<VoiceInfo | undefined>(() => readyVoices().find((v) => v.dir === settings.voice) ?? readyVoices()[0]);
  const busy = () => snap().running;
  const voiceCount = () => readyVoices().length;
  const queued = createMemo(() => snap().items.filter((i) => i.state.kind === "queued").length);
  const indexPath = createMemo(() => {
    if (settings.indexMode === "off") return null;
    if (settings.indexMode === "custom") return settings.customIndex || null;
    return voice()?.index ?? null;
  });
  const convertBlock = createMemo<string | null>(() => {
    if (info()?.runtimeError) return `ONNX Runtime is not available: ${info()!.runtimeError}`;
    if (models() && !models()!.baseReady) return "The base models (HuBERT, RMVPE) are missing: see the banner";
    if (!voice()) return "No voice: convert one with converter/convert.py voice";
    if (queued() === 0) return "Nothing is queued: add audio files (Ctrl+O or drop them)";
    if (settings.outMode === "custom" && !settings.outDir) return "Pick an output folder";
    return null;
  });
  const progress = createMemo(() => {
    const items = snap().items;
    const running = items.find((i) => i.state.kind === "running");
    const finished = items.filter((i) => i.state.kind === "done" || i.state.kind === "failed").length;
    const total = finished + items.filter((i) => i.state.kind === "queued").length + (running ? 1 : 0);
    let part = 0;
    if (running && running.state.kind === "running" && running.state.total > 0) part = running.state.done / running.state.total;
    return total ? (finished + part) / total : 0;
  });
  const status = createMemo(() => {
    const running = snap().items.find((i) => i.state.kind === "running");
    if (running && running.state.kind === "running") {
      const s = running.state;
      return `${fileName(running.path)}: ${s.stage}${s.total > 1 ? ` ${s.done + 1}/${s.total}` : ""}`;
    }
    if (snap().jobError) return `Stopped: ${snap().jobError}`;
    const v = voice();
    if (!v) return "No voice";
    return snap().loaded === v.dir ? `${v.name} loaded` : `${v.name} ready`;
  });

  const browseFiles = async () => {
    const picked = await open({ multiple: true, directory: false, filters: [{ name: "Audio", extensions: AUDIO_EXTENSIONS }] });
    if (picked) await api.queueAdd(Array.isArray(picked) ? picked : [picked]).catch((e) => setError(errorText(e)));
  };
  const browseOutDir = async () => {
    const picked = await open({ directory: true, multiple: false });
    if (typeof picked === "string") update({ outDir: picked, outMode: "custom" });
  };
  const browseIndex = async () => {
    const picked = await open({ multiple: false, directory: false, filters: [{ name: "faiss index", extensions: ["index"] }] });
    if (typeof picked === "string") update({ customIndex: picked, indexMode: "custom" });
  };

  const convert = async (only: number[] | null = null) => {
    const v = voice();
    if (!v || (convertBlock() && !only)) return;
    const format = FORMATS.find((f) => f.id === settings.format)?.format ?? FORMATS[0]!.format;
    try {
      setError(null);
      await api.startJob({
        voice: v.dir,
        index: indexPath(),
        options: {
          pitch: settings.pitch,
          f0Method: "rmvpe",
          indexRate: indexPath() ? settings.indexRate : 0,
          protect: settings.protect,
          rmsMixRate: settings.rmsMixRate,
          resampleRate: settings.resampleRate,
          speaker: settings.speaker,
          segmenting: SEGMENTS[settings.segment],
          seed: settings.seed,
        },
        engine: { backend: settings.backend, adapter: settings.adapter, cpuThreads: settings.cpuThreads, vramCap: null },
        format,
        outDir: settings.outMode === "custom" ? settings.outDir : null,
        only,
      });
    } catch (e) {
      setError(errorText(e));
    }
  };

  const speakerOptions = createMemo<SelectOption[]>(() => {
    const v = voice();
    if (!v) return [];
    if (v.speakerInfo.length) return v.speakerInfo.map((s) => ({ value: String(s.id), label: `${s.name} (${s.id})` }));
    return Array.from({ length: v.speakers }, (_, i) => ({ value: String(i), label: String(i) }));
  });
  const adapters = createMemo(() => (info()?.adapters ?? []).filter((a) => !a.software));

  return (
    <div class={["daw-app", { "ds-drop-active": dragging() }]}>
      <MenuBar
        brand={
          <>
            <Icon name="soundwave" class="daw-brand-icon" />
            RustRVC
          </>
        }
        menus={[
          {
            label: "File",
            items: [
              { label: "Add audio files…", shortcut: "Ctrl+O", action: () => void browseFiles() },
              { label: "Clear finished", action: () => void api.queueClearFinished() },
              "separator",
              { label: "Convert", shortcut: "Ctrl+Enter", action: () => void convert(), disabled: busy() || convertBlock() !== null },
              { label: "Cancel", shortcut: "Esc", action: () => void api.cancelJob(), disabled: !busy() },
            ],
          },
          {
            label: "Voices",
            items: [
              { label: "Rescan voices", action: () => void rescan(), disabled: busy() },
              { label: "Unload voice", action: () => void api.unloadVoice().catch((e) => setError(errorText(e))), disabled: busy() || !snap().loaded },
              "separator",
              {
                label: `Models folder: ${shortPath(models()?.dir ?? "…")}${models()?.fromEnv ? " (RUSTRVC_MODELS_DIR)" : ""}`,
                action: () => undefined,
                disabled: true,
              },
            ],
          },
          {
            label: "View",
            items: Object.entries(sw.themes).map(([id, def]) => ({
              label: `${def.label} theme`,
              checked: swSignals.theme() === id,
              action: () => sw.setTheme(id),
            })),
          },
        ]}
      />

      <div class="daw-transport rv-transport">
        <Show
          when={readyVoices().length > 0}
          fallback={<span class="rv-voice ds-muted">{models() ? "No voices: converter/convert.py voice MODEL.pth" : "Scanning voices…"}</span>}
        >
          <Select
            class="rv-voice"
            title="Voice"
            value={voice()?.dir ?? ""}
            options={readyVoices().map((v) => ({ value: v.dir, label: v.name }))}
            disabled={busy()}
            onChange={(dir) => update({ voice: dir, speaker: null })}
          />
        </Show>
        <div class="daw-transport-group">
          <Button size="sm" icon={<Icon name="plus-lg" />} text="Add files" title="Ctrl+O; files can also be dropped on the window" onClick={() => void browseFiles()} />
        </div>
        <div class="daw-transport-group">
          <Button
            size="sm"
            variant="primary"
            icon={<Icon name="mic-fill" />}
            text={queued() > 0 && !busy() ? `Convert ${queued()}` : "Convert"}
            title={convertBlock() ?? "Convert the queued files (Ctrl+Enter)"}
            loading={busy()}
            disabled={busy() || convertBlock() !== null}
            onClick={() => void convert()}
          />
          <Button size="sm" icon={<Icon name="x-octagon" />} text="Cancel" title="Esc: stops the current file; the rest stay queued" disabled={!busy()} onClick={() => void api.cancelJob()} />
        </div>
        <div class="daw-transport-spacer" />
        <span class="daw-chip daw-chip--accent" title={info()?.runtimeError ?? "Where the networks run (Inspector › Compute)"}>
          {info()?.backends.find((b) => b.id === settings.backend)?.label ?? settings.backend}
        </span>
      </div>

      <Show when={error()}>
        {(msg) => (
          <Banner tone="error" icon="exclamation-triangle" actions={<Button size="xs" text="Dismiss" onClick={() => setError(null)} />}>
            {msg()}
          </Banner>
        )}
      </Show>
      <Show when={models() && !models()!.baseReady}>
        <Banner tone="warn" icon="box-seam">
          The base models (HuBERT, RMVPE) are not in {models()!.dir}. Export them once with <code>uv run --project converter python converter/convert.py base</code>.
        </Banner>
      </Show>
      <Show when={info()?.runtimeError}>
        {(msg) => (
          <Banner tone="warn" icon="cpu">
            ONNX Runtime is not loaded, so nothing can convert yet: {msg()}
          </Banner>
        )}
      </Show>

      <div class="daw-upper">
        <aside class="daw-dock rv-queue-dock">
          <div class="daw-panel">
            <div class="daw-panel-title">
              Queue
              <span class="ds-muted sw-tabular">{snap().items.length || ""}</span>
            </div>
            <div class="daw-panel-body rv-queue">
              <Show when={snap().items.length > 0} fallback={<div class="rv-hint ds-muted">Drop audio files here or press Ctrl+O</div>}>
                <QueueList
                  snap={snap()}
                  selected={selected()}
                  onSelect={setSelected}
                  runBlock={busy() || !voice() ? "Wait for the current conversion" : null}
                  onRun={(id) => void convert([id])}
                  onError={setError}
                />
              </Show>
            </div>
          </div>
        </aside>

        <main class="daw-center">
          <div class="rv-inspector">
            <GroupBox title={<IconText icon={<Icon name="person-badge" />}>Voice</IconText>}>
              <Show when={voice()} fallback={<div class="ds-muted">No voice in the models folder.</div>}>
                {(v) => (
                  <>
                    <Row label="Model" tip="The voice's version, sample rate and whether it follows pitch.">
                      <span class="rv-value">
                        RVC {v().version} · {v().sampleRate / 1000} kHz · {v().f0 ? "pitch" : "no pitch"}
                      </span>
                    </Row>
                    <Show when={v().speakers > 1}>
                      <Row label="Speaker" tip="Multi-speaker voices: the speaker id the synthesiser uses.">
                        <Select
                          value={String(settings.speaker ?? v().defaultSpeaker)}
                          options={speakerOptions()}
                          disabled={busy()}
                          onChange={(id) => update({ speaker: Number(id) })}
                        />
                      </Row>
                    </Show>
                  </>
                )}
              </Show>
            </GroupBox>

            <GroupBox title={<IconText icon={<Icon name="music-note-beamed" />}>Pitch</IconText>}>
              <Row label="Transpose" tip="Semitones: +12 is an octave up (male to female), -12 an octave down.">
                <NumericUpDown value={settings.pitch} min={-24} max={24} step={1} disabled={busy()} onChange={(pitch) => update({ pitch })} />
              </Row>
              <Row label="Pitch method" tip="RMVPE, the WebUI's default. PM and FCPE come later.">
                <Select value="rmvpe" options={[{ value: "rmvpe", label: "RMVPE" }]} disabled />
              </Row>
              <Row label="Protect" tip="Unvoiced frames keep this much of the original features (0.5 = off); guards breaths and consonants from the index.">
                <NumericUpDown value={settings.protect} min={0} max={0.5} step={0.01} decimals={2} disabled={busy() || !voice()?.f0} onChange={(protect) => update({ protect })} />
              </Row>
            </GroupBox>

            <GroupBox title={<IconText icon={<Icon name="search" />}>Feature index</IconText>}>
              <Row label="Index" tip="Blends each frame with its nearest training features: the voice's own index, a file of your choice, or none.">
                <SegmentedSwitch
                  fill
                  value={settings.indexMode}
                  options={[
                    { value: "voice", text: "Voice's", disabled: busy() || !voice()?.index },
                    { value: "custom", text: "File…", disabled: busy() },
                    { value: "off", text: "Off", disabled: busy() },
                  ]}
                  onChange={(indexMode) => {
                    if (busy()) return;
                    if (indexMode === "custom" && !settings.customIndex) void browseIndex();
                    else update({ indexMode });
                  }}
                />
              </Row>
              <Show when={settings.indexMode === "custom"}>
                <div class="rv-path-row">
                  <span class="rv-path" title={settings.customIndex}>
                    {settings.customIndex ? fileName(settings.customIndex) : "No file picked"}
                  </span>
                  <Button size="xs" text="Browse…" disabled={busy()} onClick={() => void browseIndex()} />
                </div>
              </Show>
              <Show when={settings.indexMode === "voice" && !voice()?.index}>
                <div class="rv-hint ds-muted">This voice has no index; it converts without one.</div>
              </Show>
              <Row label="Index rate" tip="How much of the retrieved features replaces the input's (the WebUI's 0.75).">
                <NumericUpDown value={settings.indexRate} min={0} max={1} step={0.05} decimals={2} disabled={busy() || !indexPath()} onChange={(indexRate) => update({ indexRate })} />
              </Row>
            </GroupBox>

            <GroupBox title={<IconText icon={<Icon name="file-earmark-music" />}>Output</IconText>}>
              <Row label="Folder" tip="Where outputs go: next to each input, or a folder of your choice. Files are named <input>_<voice>; existing files are kept.">
                <SegmentedSwitch
                  fill
                  value={settings.outMode}
                  options={[
                    { value: "next", text: "Next to input", disabled: busy() },
                    { value: "custom", text: "Custom", disabled: busy() },
                  ]}
                  onChange={(outMode) => {
                    if (busy()) return;
                    if (outMode === "custom" && !settings.outDir) void browseOutDir();
                    else update({ outMode });
                  }}
                />
              </Row>
              <Show when={settings.outMode === "custom"}>
                <div class="rv-path-row">
                  <span class="rv-path" title={settings.outDir}>
                    {settings.outDir ? shortPath(settings.outDir) : "No folder picked"}
                  </span>
                  <Button size="xs" text="Browse…" disabled={busy()} onClick={() => void browseOutDir()} />
                </div>
              </Show>
              <Row label="Format" tip="File format and bit depth.">
                <Select value={settings.format} options={FORMATS.map((f) => ({ value: f.id, label: f.label }))} disabled={busy()} onChange={(format) => update({ format })} />
              </Row>
              <Row label="Sample rate" tip="Resample the output; the voice's own rate needs no resampling.">
                <Select value={String(settings.resampleRate)} options={RESAMPLE} disabled={busy()} onChange={(v) => update({ resampleRate: Number(v) })} />
              </Row>
              <Row label="Loudness" tip="RMS mix: 1 keeps the output's own loudness envelope, 0 gives it the input's (the WebUI's 0.25).">
                <NumericUpDown value={settings.rmsMixRate} min={0} max={1} step={0.05} decimals={2} disabled={busy()} onChange={(rmsMixRate) => update({ rmsMixRate })} />
              </Row>
            </GroupBox>

            <GroupBox title={<IconText icon={<Icon name="cpu" />}>Compute</IconText>}>
              <Row label="Backend" tip="Where the networks run. DirectML: any GPU on Windows. WebGPU: Direct3D 12 / Vulkan / Metal. CPU: always works.">
                <Select
                  value={settings.backend}
                  options={(info()?.backends ?? [{ id: settings.backend, label: settings.backend }]).map((b) => ({ value: b.id, label: b.label }))}
                  disabled={busy()}
                  onChange={(backend) => update({ backend: backend as Backend })}
                />
              </Row>
              <Show when={settings.backend !== "cpu" && adapters().length > 1}>
                <Row label="GPU" tip="The adapter the GPU backends use.">
                  <Select
                    value={String(settings.adapter)}
                    options={adapters().map((a) => ({ value: String(a.index), label: a.name }))}
                    disabled={busy()}
                    onChange={(v) => update({ adapter: Number(v) })}
                  />
                </Row>
              </Show>
              <Show when={settings.backend === "cpu"}>
                <Row label="CPU threads" tip="0 uses every logical core.">
                  <NumericUpDown value={settings.cpuThreads} min={0} max={info()?.cpuThreads ?? 64} step={1} disabled={busy()} onChange={(cpuThreads) => update({ cpuThreads })} />
                </Row>
              </Show>
              <Row label="Segment" tip={SEGMENT_TIPS[settings.segment]}>
                <SegmentedSwitch
                  fill
                  value={settings.segment}
                  options={[
                    { value: "small", text: "30 s", disabled: busy() },
                    { value: "medium", text: "38 s", disabled: busy() },
                    { value: "large", text: "60 s", disabled: busy() },
                  ]}
                  onChange={(segment) => !busy() && update({ segment })}
                />
              </Row>
              <Row label="Seed" tip="The synthesiser's noise: the same seed gives the same output.">
                <NumericUpDown value={settings.seed} min={0} max={999999} step={1} disabled={busy()} onChange={(seed) => update({ seed })} />
              </Row>
            </GroupBox>
          </div>
        </main>
      </div>

      <footer class="daw-statusbar">
        <span class="daw-status-cell daw-status-cell--grow">
          <span class={["daw-status-dot", { "daw-status-dot--busy": busy() }]} />
          <span class="daw-status-msg">{status()}</span>
        </span>
        <Show when={busy()}>
          <span class="daw-status-cell">
            <ProgressBar class="rv-status-progress" value={progress()} />
          </span>
        </Show>
        <span class="daw-status-cell ds-muted" title={models()?.dir}>
          {voiceCount() === 1 ? "1 voice" : `${voiceCount()} voices`}
        </span>
        <span class="daw-status-cell ds-muted">v{info()?.version ?? ""}</span>
      </footer>
    </div>
  );
}
