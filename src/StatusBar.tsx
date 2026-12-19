/** The status bar: what runs now (or why the last job stopped), the queue's progress, the voice count and the version. */
import { createMemo, Show } from "solid-js";
import { ProgressBar } from "soulwindow/solid";
import { fileName, type Snapshot, type VoiceInfo } from "./api";

export function StatusBar(props: { snap: Snapshot; voice: VoiceInfo | undefined; voiceCount: number; modelsDir: string | undefined; version: string | undefined }) {
  const running = () => props.snap.items.find((i) => i.state.kind === "running");
  const progress = createMemo(() => {
    const items = props.snap.items;
    const current = running();
    const finished = items.filter((i) => i.state.kind === "done" || i.state.kind === "failed").length;
    const total = finished + items.filter((i) => i.state.kind === "queued").length + (current ? 1 : 0);
    let part = 0;
    if (current && current.state.kind === "running" && current.state.total > 0) part = current.state.done / current.state.total;
    return total ? (finished + part) / total : 0;
  });
  const status = createMemo(() => {
    const current = running();
    if (current && current.state.kind === "running") {
      const s = current.state;
      return `${fileName(current.path)}: ${s.stage}${s.total > 1 ? ` ${s.done + 1}/${s.total}` : ""}`;
    }
    if (props.snap.jobError) return `Stopped: ${props.snap.jobError}`;
    const v = props.voice;
    if (!v) return "No voice";
    return props.snap.loaded === v.dir ? `${v.name} loaded` : `${v.name} ready`;
  });

  return (
    <footer class="daw-statusbar">
      <span class="daw-status-cell daw-status-cell--grow">
        <span class={["daw-status-dot", { "daw-status-dot--busy": props.snap.running }]} />
        <span class="daw-status-msg">{status()}</span>
      </span>
      <Show when={props.snap.running}>
        <span class="daw-status-cell">
          <ProgressBar class="rv-status-progress" value={progress()} />
        </span>
      </Show>
      <span class="daw-status-cell ds-muted" title={props.modelsDir}>
        {props.voiceCount === 1 ? "1 voice" : `${props.voiceCount} voices`}
      </span>
      <span class="daw-status-cell ds-muted">v{props.version ?? ""}</span>
    </footer>
  );
}
