// Kaggle auto-connect. Each Kaggle session gets a new tunnel address, so the notebook posts it to a private
// channel (an ntfy.sh topic named after a secret link code) and the app picks it up by itself.
// The code is 24 random characters: only this app and the notebook it was given to know it.
import { useEffect, useRef, useState } from "react";

export type LinkStatus =
  | { kind: "off" }
  | { kind: "waiting"; at: number }
  | { kind: "found"; url: string; at: number }
  | { kind: "connected"; url: string; at: number }
  | { kind: "relay-down"; at: number };
import { engineUrl, setEngineUrl } from "./engine";

const KEY = "ecto.kaggleLink";
const RELAY = "https://ntfy.sh";
// Addresses from the tunnel services the Kaggle script uses (Cloudflare, then localhost.run, then Pinggy).
const TUNNEL = /^https:\/\/[a-z0-9-]+\.(trycloudflare\.com|lhr\.life|a\.free\.pinggy\.link)$/;

export function linkCode(): string | null {
  try {
    return localStorage.getItem(KEY);
  } catch {
    return null;
  }
}

export function newLinkCode(): string {
  const bytes = crypto.getRandomValues(new Uint8Array(18));
  const code = btoa(String.fromCharCode(...bytes)).replace(/[+/=]/g, "").slice(0, 24);
  try {
    localStorage.setItem(KEY, code);
  } catch {
    /* without storage the link lasts for this session only */
  }
  return code;
}

export function unlink() {
  try {
    localStorage.removeItem(KEY);
  } catch {
    /* nothing stored */
  }
}

export const kaggleCell = (code: string) =>
  `!cd ~/.ecto/repo && git fetch -q origin main && git reset -q --hard origin/main && ECTO_LINK=${code} bash bench/kaggle_studio.sh`;

/** Newest address the notebook posted in the last 12 hours, if any. */
async function latestAddress(code: string): Promise<string | null> {
  const r = await fetch(`${RELAY}/ecto-${code}/json?poll=1&since=12h`);
  if (!r.ok) return null;
  let url: string | null = null;
  for (const line of (await r.text()).split("\n")) {
    try {
      const m = JSON.parse(line);
      const msg = String(m.message ?? "").trim();
      if (m.event === "message" && TUNNEL.test(msg)) url = msg;
    } catch {
      /* skip partial lines */
    }
  }
  return url;
}

async function alive(url: string): Promise<boolean> {
  try {
    const r = await fetch(`${url}/v1/ecto/health`, { signal: AbortSignal.timeout(6000) });
    return r.ok;
  } catch {
    return false;
  }
}

/** While linked, checks every 10 s for a new Kaggle address and switches to it once it answers. */
export function useKaggleLink(onSwitch: (url: string) => void, linkKey: number): LinkStatus {
  const last = useRef<string | null>(null);
  const [status, setStatus] = useState<LinkStatus>({ kind: linkCode() ? "waiting" : "off", at: Date.now() } as LinkStatus);
  useEffect(() => {
    const code = linkCode();
    if (!code) {
      setStatus({ kind: "off" });
      return;
    }
    let stop = false;
    const tick = async () => {
      const at = Date.now();
      let url: string | null;
      try {
        url = await latestAddress(code);
      } catch {
        if (!stop) setStatus({ kind: "relay-down", at });
        return;
      }
      if (stop) return;
      if (!url) return setStatus({ kind: "waiting", at });
      if (url === engineUrl()) {
        last.current = url;
        return setStatus({ kind: "connected", url, at });
      }
      if (await alive(url)) {
        if (stop) return;
        last.current = url;
        setEngineUrl(url);
        setStatus({ kind: "connected", url, at });
        onSwitch(url);
      } else if (!stop) {
        setStatus({ kind: "found", url, at });
      }
    };
    tick();
    const t = setInterval(tick, 10000);
    return () => {
      stop = true;
      clearInterval(t);
    };
  }, [onSwitch, linkKey]);
  return status;
}
