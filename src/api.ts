/** Tauri commands and events (src-tauri/src/lib.rs, job.rs); types mirror the Rust ones. */
import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";

export type Backend = "directml" | "webgpu" | "cpu";

export interface EpDevice {
  ep: string;
  vendor: string;
  kind: string;
  deviceId: number;
}

/** DXGI adapter; `index` is DirectML's device id. Present on Windows only. */
export interface AdapterInfo {
  index: number;
  name: string;
  dedicated: number;
  software: boolean;
}

export interface SystemInfo {
  version: string;
  runtimeDir: string | null;
  /** ONNX Runtime could not be loaded: conversions cannot run. */
  runtimeError: string | null;
  epDevices: EpDevice[];
  adapters?: AdapterInfo[];
  cpuThreads: number;
  backends: { id: Backend; label: string }[];
}

export interface Speaker {
  id: number;
  name: string;
}

export interface VoiceInfo {
  dir: string;
  name: string;
  version: "v1" | "v2" | null;
  f0: boolean;
  sampleRate: number;
  speakers: number;
  speakerInfo: Speaker[];
  defaultSpeaker: number;
  /** The voice's own index, beside its export. */
  index: string | null;
  error: string | null;
}

export interface ModelsInfo {
  dir: string;
  fromEnv: boolean;
  baseReady: boolean;
  baseError: string | null;
  voices: VoiceInfo[];
}

/** `job::Stage`: what a running item is doing. */
export type Stage = "Reading" | "Pitch" | "Converting";

export type ItemState =
  | { kind: "queued" }
  | { kind: "running"; stage: Stage; done: number; total: number }
  | { kind: "done"; output: string; seconds: number }
  | { kind: "failed"; error: string }
  | { kind: "cancelled" };

export interface QueueItem {
  id: number;
  path: string;
  state: ItemState;
}

export interface Snapshot {
  items: QueueItem[];
  running: boolean;
  loaded: string | null;
  jobError: string | null;
}

/** `segment::Segmenting`: x_pad, x_query, x_center, x_max (seconds). */
export interface Segmenting {
  pad: number;
  query: number;
  center: number;
  max: number;
}

export const SEGMENTS = {
  small: { pad: 1, query: 5, center: 30, max: 32 },
  medium: { pad: 1, query: 6, center: 38, max: 41 },
  large: { pad: 3, query: 10, center: 60, max: 65 },
} as const satisfies Record<string, Segmenting>;
export type SegmentSize = keyof typeof SEGMENTS;

/** `engine::Options`. */
export interface Options {
  pitch: number;
  f0Method: "rmvpe";
  indexRate: number;
  protect: number;
  rmsMixRate: number;
  resampleRate: number;
  speaker: number | null;
  segmenting: Segmenting;
  seed: number;
}

/** `engine::EngineConfig`. */
export interface EngineConfig {
  backend: Backend;
  adapter: number;
  cpuThreads: number;
  vramCap: number | null;
}

export type OutputFormat = { kind: "wav"; bits: number } | { kind: "flac"; bits: number } | { kind: "mp3"; kbps: number };

export interface StartJob {
  voice: string;
  index: string | null;
  options: Options;
  engine: EngineConfig;
  format: OutputFormat;
  outDir: string | null;
  only: number[] | null;
}

/** `rustrvc_core::audio::EXTENSIONS`. */
export const AUDIO_EXTENSIONS = ["wav", "flac", "mp3", "m4a", "ogg", "aac", "aiff", "aif", "opus"];

export const api = {
  systemInfo: () => invoke<SystemInfo>("system_info"),
  scanModels: () => invoke<ModelsInfo>("scan_models"),
  startJob: (request: StartJob) => invoke<void>("start_job", { request }),
  cancelJob: () => invoke<void>("cancel_job"),
  queueSnapshot: () => invoke<Snapshot>("queue_snapshot"),
  queueAdd: (paths: string[]) => invoke<void>("queue_add", { paths }),
  queueRemove: (ids: number[]) => invoke<void>("queue_remove", { ids }),
  queueClearFinished: () => invoke<void>("queue_clear_finished"),
  queueRequeue: (id: number) => invoke<void>("queue_requeue", { id }),
  unloadVoice: () => invoke<void>("unload_voice"),
  loadSettings: () => invoke<Record<string, unknown> | null>("load_settings"),
  saveSettings: (settings: object) => invoke<void>("save_settings", { settings }),
  onQueue: (f: (s: Snapshot) => void): Promise<UnlistenFn> => listen<Snapshot>("queue", (e) => f(e.payload)),
};

export function errorText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

export function fileName(path: string): string {
  return path.split(/[\\/]/).pop() ?? path;
}

/** The last two components of a folder path, for one-line labels. */
export function shortPath(path: string): string {
  const parts = path.split(/[\\/]/).filter(Boolean);
  return parts.length > 2 ? `…/${parts.slice(-2).join("/")}` : path;
}
