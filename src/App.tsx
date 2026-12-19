import { createMemo, createSignal, createStore, onSettled, Show, snapshot } from "solid-js";
import { open } from "@tauri-apps/plugin-dialog";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { Banner, Button, Icon, Select } from "soulwindow/solid";
import { MenuBar } from "soulwindow/solid/pro";
import { api, AUDIO_EXTENSIONS, errorText, shortPath, type ModelsInfo, type Snapshot, type SystemInfo, type VoiceInfo } from "./api";
import { Inspector } from "./Inspector";
import { QueueList } from "./Queue";
import { DEFAULTS, jobRequest, type Settings } from "./settings";
import { createSettingsSaver, type LoadedSettings } from "./settingsFile";
import { StatusBar } from "./StatusBar";
import { sw, swSignals } from "./theme";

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
  const queued = createMemo(() => snap().items.filter((i) => i.state.kind === "queued").length);
  const convertBlock = createMemo<string | null>(() => {
    if (info()?.runtimeError) return `ONNX Runtime is not available: ${info()!.runtimeError}`;
    if (models() && !models()!.baseReady) return "The base models (HuBERT, RMVPE) are missing: see the banner";
    if (!voice()) return "No voice: convert one with converter/convert.py voice";
    if (queued() === 0) return "Nothing is queued: add audio files (Ctrl+O or drop them)";
    if (settings.outMode === "custom" && !settings.outDir) return "Pick an output folder";
    return null;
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
    try {
      setError(null);
      await api.startJob(jobRequest(snapshot(settings), v, only));
    } catch (e) {
      setError(errorText(e));
    }
  };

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
          <Inspector
            settings={settings}
            update={update}
            busy={busy()}
            voice={voice()}
            info={info()}
            onBrowseIndex={() => void browseIndex()}
            onBrowseOutDir={() => void browseOutDir()}
          />
        </main>
      </div>

      <StatusBar snap={snap()} voice={voice()} voiceCount={readyVoices().length} modelsDir={models()?.dir} version={info()?.version} />
    </div>
  );
}
