/** The queue: one row per input file with its state and the actions that fit it. */
import { For, Show } from "solid-js";
import { revealItemInDir } from "@tauri-apps/plugin-opener";
import { Button, Icon, ListItem, ProgressBar } from "soulwindow/solid";
import { api, errorText, fileName, type ItemState, type QueueItem, type Snapshot } from "./api";

const STATE_ICONS: Record<ItemState["kind"], string> = {
  queued: "hourglass",
  running: "arrow-repeat",
  done: "check-circle",
  failed: "exclamation-circle",
  cancelled: "slash-circle",
};

export function QueueList(props: {
  snap: Snapshot;
  selected: number | null;
  onSelect: (id: number) => void;
  /** Why a single file cannot run now; null = it can. */
  runBlock: string | null;
  onRun: (id: number) => void;
  onError: (message: string) => void;
}) {
  const run = (p: Promise<unknown>) => void p.catch((e) => props.onError(errorText(e)));
  return (
    <For each={props.snap.items} keyed={(it) => it.id}>
      {(it) => (
        <ListItem
          class="rv-track"
          leading={<Icon name={STATE_ICONS[it().state.kind]} spin={it().state.kind === "running"} />}
          title={
            <div class="rv-track-name" title={it().path}>
              {fileName(it().path)}
            </div>
          }
          selected={props.selected === it().id}
          onClick={() => props.onSelect(it().id)}
          body={<ItemBody item={it()} />}
          actions={
            <>
              <Show when={it().state.kind !== "running" && !props.snap.running}>
                <Button
                  size="xs"
                  icon={<Icon name="mic" />}
                  title={props.runBlock ?? "Convert this file now"}
                  disabled={props.runBlock !== null}
                  onClick={() => props.onRun(it().id)}
                />
              </Show>
              <Show when={it().state.kind === "done" && it().state}>
                {(s) => (
                  <Button
                    size="xs"
                    icon={<Icon name="folder2-open" />}
                    title="Show the output in its folder"
                    onClick={() => {
                      const st = s();
                      if (st.kind === "done") run(revealItemInDir(st.output));
                    }}
                  />
                )}
              </Show>
              <Show when={it().state.kind === "failed" || it().state.kind === "cancelled" || it().state.kind === "done"}>
                <Button size="xs" icon={<Icon name="arrow-clockwise" />} title="Queue this file again" onClick={() => run(api.queueRequeue(it().id))} />
              </Show>
              <Show when={it().state.kind !== "running"}>
                <Button size="xs" icon={<Icon name="x-lg" />} title="Remove from the queue" onClick={() => run(api.queueRemove([it().id]))} />
              </Show>
            </>
          }
        />
      )}
    </For>
  );
}

function ItemBody(props: { item: QueueItem }) {
  return (
    <>
      {(() => {
        const s = props.item.state;
        switch (s.kind) {
          case "queued":
            return <div class="ds-muted">Queued</div>;
          case "running":
            return (
              <div class="rv-item-progress">
                <ProgressBar value={s.total > 0 ? s.done / s.total : undefined} />
                <span>{s.total > 1 ? `${s.stage} ${Math.min(s.done + 1, s.total)}/${s.total}` : s.stage}</span>
              </div>
            );
          case "done":
            return (
              <div class="ds-muted rv-clip" title={s.output}>
                {fileName(s.output)} · {s.seconds.toFixed(1)} s
              </div>
            );
          case "failed":
            return (
              <div class="rv-error rv-clip" title={s.error}>
                {s.error}
              </div>
            );
          case "cancelled":
            return <div class="ds-muted">Cancelled</div>;
        }
      })()}
    </>
  );
}
