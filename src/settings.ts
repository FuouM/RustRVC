/** The app's settings: their shape, defaults and choices, and the job request they make.
 * Saved as they change (settingsFile.ts); the Rust side only stores the document. */
import { SEGMENTS, type Backend, type OutputFormat, type SegmentSize, type StartJob, type VoiceInfo } from "./api";
import type { SelectOption } from "soulwindow/solid";

export interface Settings {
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
export const DEFAULTS: Settings = {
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

export const FORMATS: { id: string; label: string; format: OutputFormat }[] = [
  { id: "wav16", label: "WAV · 16-bit", format: { kind: "wav", bits: 16 } },
  { id: "wav24", label: "WAV · 24-bit", format: { kind: "wav", bits: 24 } },
  { id: "wav32f", label: "WAV · 32-bit float", format: { kind: "wav", bits: 32 } },
  { id: "flac16", label: "FLAC · 16-bit", format: { kind: "flac", bits: 16 } },
  { id: "flac24", label: "FLAC · 24-bit", format: { kind: "flac", bits: 24 } },
  { id: "mp3-320", label: "MP3 · 320 kbps", format: { kind: "mp3", kbps: 320 } },
  { id: "mp3-192", label: "MP3 · 192 kbps", format: { kind: "mp3", kbps: 192 } },
];

export const RESAMPLE: SelectOption[] = [
  { value: "0", label: "Voice's rate" },
  { value: "32000", label: "32 kHz" },
  { value: "40000", label: "40 kHz" },
  { value: "44100", label: "44.1 kHz" },
  { value: "48000", label: "48 kHz" },
];

export const SEGMENT_TIPS: Record<SegmentSize, string> = {
  small: "Cuts long audio every 30 s: the least memory (RVC's setting for cards with 4 GB or less).",
  medium: "Cuts long audio every 38 s (RVC's setting without half precision).",
  large: "Cuts long audio every 60 s with 3 s of context: fewer joins, more memory.",
};

/** The index a conversion uses with these settings; null = none. */
export function indexPath(s: Settings, voice: VoiceInfo | undefined): string | null {
  if (s.indexMode === "off") return null;
  if (s.indexMode === "custom") return s.customIndex || null;
  return voice?.index ?? null;
}

/** `start_job`'s request for `voice` with these settings; `only` = just these queue items. */
export function jobRequest(s: Settings, voice: VoiceInfo, only: number[] | null): StartJob {
  const index = indexPath(s, voice);
  return {
    voice: voice.dir,
    index,
    options: {
      pitch: s.pitch,
      f0Method: "rmvpe",
      indexRate: index ? s.indexRate : 0,
      protect: s.protect,
      rmsMixRate: s.rmsMixRate,
      resampleRate: s.resampleRate,
      speaker: s.speaker,
      segmenting: SEGMENTS[s.segment],
      seed: s.seed,
    },
    engine: { backend: s.backend, adapter: s.adapter, cpuThreads: s.cpuThreads, vramCap: null },
    format: FORMATS.find((f) => f.id === s.format)?.format ?? FORMATS[0]!.format,
    outDir: s.outMode === "custom" ? s.outDir : null,
    only,
  };
}
