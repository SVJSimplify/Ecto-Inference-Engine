// Automatic updates. The app checks the signed release feed on launch and every 6 hours, downloads a new
// version in the background, installs it, and asks for a one-click restart. Updates are signed: the app only
// installs a package whose signature matches the public key built into it (tauri.conf.json > plugins.updater).
import { useEffect, useState } from "react";
import { isDesktop } from "./engine";

export type UpdateState =
  | { kind: "idle" }
  | { kind: "checking" }
  | { kind: "downloading"; version: string; pct: number }
  | { kind: "ready"; version: string; notes?: string }
  | { kind: "current" }
  | { kind: "error"; message: string };

const EVERY_MS = 6 * 60 * 60 * 1000;
let running = false;

async function runUpdate(set: (s: UpdateState) => void, manual: boolean) {
  if (!isDesktop || running) return;
  running = true;
  try {
    if (manual) set({ kind: "checking" });
    const { check } = await import("@tauri-apps/plugin-updater");
    const update = await check();
    if (!update) {
      if (manual) set({ kind: "current" });
      return;
    }
    let total = 0;
    let got = 0;
    set({ kind: "downloading", version: update.version, pct: 0 });
    await update.downloadAndInstall((ev) => {
      if (ev.event === "Started") total = ev.data.contentLength ?? 0;
      if (ev.event === "Progress") {
        got += ev.data.chunkLength;
        set({ kind: "downloading", version: update.version, pct: total ? Math.round((100 * got) / total) : 0 });
      }
    });
    set({ kind: "ready", version: update.version, notes: update.body ?? undefined });
  } catch (e) {
    // A failed background check stays quiet; the next one retries.
    const msg = e instanceof Error ? e.message : String(e);
    // No release has been published yet (or the feed is between releases): nothing to install.
    if (/release JSON|404|not found/i.test(msg)) {
      if (manual) set({ kind: "current" });
    } else if (manual) set({ kind: "error", message: "No internet connection, or the update server didn't answer. Try again later." });
  } finally {
    running = false;
  }
}

export async function restartNow() {
  const { relaunch } = await import("@tauri-apps/plugin-process");
  await relaunch();
}

export function useUpdater() {
  const [state, setState] = useState<UpdateState>({ kind: "idle" });
  useEffect(() => {
    if (!isDesktop) return;
    const first = setTimeout(() => runUpdate(setState, false), 4000);
    const timer = setInterval(() => runUpdate(setState, false), EVERY_MS);
    return () => {
      clearTimeout(first);
      clearInterval(timer);
    };
  }, []);
  return { state, checkNow: () => runUpdate(setState, true) };
}
