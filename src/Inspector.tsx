/** The inspector: the voice, pitch, index, output and compute settings of the next conversion. */
import { createMemo, Show } from "solid-js";
import { Button, GroupBox, Icon, IconText, NumericUpDown, SegmentedSwitch, Select, type SelectOption } from "soulwindow/solid";
import { fileName, shortPath, type Backend, type SystemInfo, type VoiceInfo } from "./api";
import { Row } from "./Row";
import { FORMATS, indexPath, RESAMPLE, SEGMENT_TIPS, type Settings } from "./settings";

export function Inspector(props: {
  settings: Settings;
  update: (patch: Partial<Settings>) => void;
  /** A conversion runs: the controls are locked. */
  busy: boolean;
  voice: VoiceInfo | undefined;
  info: SystemInfo | null;
  onBrowseIndex: () => void;
  onBrowseOutDir: () => void;
}) {
  const index = () => indexPath(props.settings, props.voice);
  const speakerOptions = createMemo<SelectOption[]>(() => {
    const v = props.voice;
    if (!v) return [];
    if (v.speakerInfo.length) return v.speakerInfo.map((s) => ({ value: String(s.id), label: `${s.name} (${s.id})` }));
    return Array.from({ length: v.speakers }, (_, i) => ({ value: String(i), label: String(i) }));
  });
  const adapters = createMemo(() => (props.info?.adapters ?? []).filter((a) => !a.software));

  return (
    <div class="rv-inspector">
      <GroupBox title={<IconText icon={<Icon name="person-badge" />}>Voice</IconText>}>
        <Show when={props.voice} fallback={<div class="ds-muted">No voice in the models folder.</div>}>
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
                    value={String(props.settings.speaker ?? v().defaultSpeaker)}
                    options={speakerOptions()}
                    disabled={props.busy}
                    onChange={(id) => props.update({ speaker: Number(id) })}
                  />
                </Row>
              </Show>
            </>
          )}
        </Show>
      </GroupBox>

      <GroupBox title={<IconText icon={<Icon name="music-note-beamed" />}>Pitch</IconText>}>
        <Row label="Transpose" tip="Semitones: +12 is an octave up (male to female), -12 an octave down.">
          <NumericUpDown value={props.settings.pitch} min={-24} max={24} step={1} disabled={props.busy} onChange={(pitch) => props.update({ pitch })} />
        </Row>
        <Row label="Pitch method" tip="RMVPE, the WebUI's default. PM and FCPE come later.">
          <Select value="rmvpe" options={[{ value: "rmvpe", label: "RMVPE" }]} disabled />
        </Row>
        <Row label="Protect" tip="Unvoiced frames keep this much of the original features (0.5 = off); guards breaths and consonants from the index.">
          <NumericUpDown value={props.settings.protect} min={0} max={0.5} step={0.01} decimals={2} disabled={props.busy || !props.voice?.f0} onChange={(protect) => props.update({ protect })} />
        </Row>
      </GroupBox>

      <GroupBox title={<IconText icon={<Icon name="search" />}>Feature index</IconText>}>
        <Row label="Index" tip="Blends each frame with its nearest training features: the voice's own index, a file of your choice, or none.">
          <SegmentedSwitch
            fill
            value={props.settings.indexMode}
            options={[
              { value: "voice", text: "Voice's", disabled: props.busy || !props.voice?.index },
              { value: "custom", text: "File…", disabled: props.busy },
              { value: "off", text: "Off", disabled: props.busy },
            ]}
            onChange={(indexMode) => {
              if (props.busy) return;
              if (indexMode === "custom" && !props.settings.customIndex) props.onBrowseIndex();
              else props.update({ indexMode });
            }}
          />
        </Row>
        <Show when={props.settings.indexMode === "custom"}>
          <div class="rv-path-row">
            <span class="rv-path" title={props.settings.customIndex}>
              {props.settings.customIndex ? fileName(props.settings.customIndex) : "No file picked"}
            </span>
            <Button size="xs" text="Browse…" disabled={props.busy} onClick={() => props.onBrowseIndex()} />
          </div>
        </Show>
        <Show when={props.settings.indexMode === "voice" && !props.voice?.index}>
          <div class="rv-hint ds-muted">This voice has no index; it converts without one.</div>
        </Show>
        <Row label="Index rate" tip="How much of the retrieved features replaces the input's (the WebUI's 0.75).">
          <NumericUpDown value={props.settings.indexRate} min={0} max={1} step={0.05} decimals={2} disabled={props.busy || !index()} onChange={(indexRate) => props.update({ indexRate })} />
        </Row>
      </GroupBox>

      <GroupBox title={<IconText icon={<Icon name="file-earmark-music" />}>Output</IconText>}>
        <Row label="Folder" tip="Where outputs go: next to each input, or a folder of your choice. Files are named <input>_<voice>; existing files are kept.">
          <SegmentedSwitch
            fill
            value={props.settings.outMode}
            options={[
              { value: "next", text: "Next to input", disabled: props.busy },
              { value: "custom", text: "Custom", disabled: props.busy },
            ]}
            onChange={(outMode) => {
              if (props.busy) return;
              if (outMode === "custom" && !props.settings.outDir) props.onBrowseOutDir();
              else props.update({ outMode });
            }}
          />
        </Row>
        <Show when={props.settings.outMode === "custom"}>
          <div class="rv-path-row">
            <span class="rv-path" title={props.settings.outDir}>
              {props.settings.outDir ? shortPath(props.settings.outDir) : "No folder picked"}
            </span>
            <Button size="xs" text="Browse…" disabled={props.busy} onClick={() => props.onBrowseOutDir()} />
          </div>
        </Show>
        <Row label="Format" tip="File format and bit depth.">
          <Select value={props.settings.format} options={FORMATS.map((f) => ({ value: f.id, label: f.label }))} disabled={props.busy} onChange={(format) => props.update({ format })} />
        </Row>
        <Row label="Sample rate" tip="Resample the output; the voice's own rate needs no resampling.">
          <Select value={String(props.settings.resampleRate)} options={RESAMPLE} disabled={props.busy} onChange={(v) => props.update({ resampleRate: Number(v) })} />
        </Row>
        <Row label="Loudness" tip="RMS mix: 1 keeps the output's own loudness envelope, 0 gives it the input's (the WebUI's 0.25).">
          <NumericUpDown value={props.settings.rmsMixRate} min={0} max={1} step={0.05} decimals={2} disabled={props.busy} onChange={(rmsMixRate) => props.update({ rmsMixRate })} />
        </Row>
      </GroupBox>

      <GroupBox title={<IconText icon={<Icon name="cpu" />}>Compute</IconText>}>
        <Row label="Backend" tip="Where the networks run. DirectML: any GPU on Windows. WebGPU: Direct3D 12 / Vulkan / Metal. CPU: always works.">
          <Select
            value={props.settings.backend}
            options={(props.info?.backends ?? [{ id: props.settings.backend, label: props.settings.backend }]).map((b) => ({ value: b.id, label: b.label }))}
            disabled={props.busy}
            onChange={(backend) => props.update({ backend: backend as Backend })}
          />
        </Row>
        <Show when={props.settings.backend !== "cpu" && adapters().length > 1}>
          <Row label="GPU" tip="The adapter the GPU backends use.">
            <Select
              value={String(props.settings.adapter)}
              options={adapters().map((a) => ({ value: String(a.index), label: a.name }))}
              disabled={props.busy}
              onChange={(v) => props.update({ adapter: Number(v) })}
            />
          </Row>
        </Show>
        <Show when={props.settings.backend === "cpu"}>
          <Row label="CPU threads" tip="0 uses every logical core.">
            <NumericUpDown value={props.settings.cpuThreads} min={0} max={props.info?.cpuThreads ?? 64} step={1} disabled={props.busy} onChange={(cpuThreads) => props.update({ cpuThreads })} />
          </Row>
        </Show>
        <Row label="Segment" tip={SEGMENT_TIPS[props.settings.segment]}>
          <SegmentedSwitch
            fill
            value={props.settings.segment}
            options={[
              { value: "small", text: "30 s", disabled: props.busy },
              { value: "medium", text: "38 s", disabled: props.busy },
              { value: "large", text: "60 s", disabled: props.busy },
            ]}
            onChange={(segment) => !props.busy && props.update({ segment })}
          />
        </Row>
        <Row label="Seed" tip="The synthesiser's noise: the same seed gives the same output.">
          <NumericUpDown value={props.settings.seed} min={0} max={999999} step={1} disabled={props.busy} onChange={(seed) => props.update({ seed })} />
        </Row>
      </GroupBox>
    </div>
  );
}
