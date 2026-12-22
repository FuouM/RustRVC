/** App settings in settings.json next to the executable (src-tauri/src/settings.rs); the UI owns their shape. */
import { api, errorText } from "./api";

export interface LoadedSettings {
  /** null = nothing saved yet. */
  value: Record<string, unknown> | null;
  /** The file could not be read; defaults are used and the next change overwrites it. */
  error: string | null;
}

export async function loadSettingsFile(): Promise<LoadedSettings> {
  try {
    return { value: await api.loadSettings(), error: null };
  } catch (e) {
    return { value: null, error: `Settings file: ${errorText(e)}` };
  }
}

/** Saves one at a time; while a save runs, only the latest value waits (rapid edits write once more, not per edit). */
export function createSettingsSaver(onError: (message: string) => void): (settings: object) => void {
  let pending: string | null = null;
  let writing = false;
  const flush = async () => {
    writing = true;
    while (pending !== null) {
      const json = pending;
      pending = null;
      try {
        await api.saveSettings(JSON.parse(json));
      } catch (e) {
        onError(`Saving settings: ${errorText(e)}`);
      }
    }
    writing = false;
  };
  return (settings) => {
    // A snapshot now: the store keeps changing while the previous save runs.
    pending = JSON.stringify(settings);
    if (!writing) void flush();
  };
}
