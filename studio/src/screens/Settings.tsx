import { useEffect, useState } from "react";
import { engineUrl, isDesktop, isLocalEngine, setEngineUrl, type Profile, type Pull } from "../engine";
import type { UpdateState } from "../updater";
import { restartNow } from "../updater";
import { kaggleCell, kaggleSecretCell, linkCode, newLinkCode, unlink, type Target } from "../kaggleLink";
import { relayBye } from "../relay";
import type { EngineStatus } from "../useEngine";
import { Seg } from "../components/Seg";
import { Icon, type IconName } from "../components/Icon";
import { ModelsPanel } from "../components/ModelsPanel";
import { setBeta, useBeta } from "../beta";
import { REVEAL_MS, maskCode, maskedCell } from "../logic/secret";
import type { ConnectionView, Destination } from "../logic/connection";

const H = ({ icon, children }: { icon: IconName; children: string }) => (
  <h2 className="set__h"><span className="set__ico"><Icon name={icon} size={15} /></span>{children}</h2>
);

interface Props {
  active: boolean;
  conn: ConnectionView;
  dest: Destination;
  activeCount: number;
  profile: Profile | null;
  update: UpdateState;
  checkNow: () => void;
  onEngineChange: () => void;
  onLinkChange: () => void;
  where: Target;
  onWhere: (t: Target) => void;
  kaggleSeen: number;
  kaggleStatus: EngineStatus;
  kaggleError: string;
  kaggleStopped: boolean;
  kagglePulls: Map<string, Pull>;
}

function ago(at: number) {
  const s = Math.max(1, Math.round((Date.now() - at) / 1000));
  return s < 60 ? `${s} s ago` : s < 3600 ? `${Math.round(s / 60)} min ago` : `${Math.round(s / 3600)} h ago`;
}

function KaggleLine({ status, seen, error, stopped }: { status: EngineStatus; seen: number; error: string; stopped: boolean }) {
  const [dot, text] = error
    ? ["bad", `Can't reach the Ecto relay: ${error}. Check your internet connection.`]
    : status === "ready"
      ? ["ok", "Connected. Your notebook is online and ready."]
      : stopped
        ? ["bad", "The Kaggle cell was stopped. Run it again to reconnect."]
        : seen
          ? ["bad", `Your notebook stopped answering (last seen ${ago(seen)}). Is the cell still running?`]
          : ["wait", "Waiting for your notebook. Run the cell in Kaggle and leave it running."];
  return (
    <p className={`linkline linkline--${dot}`}>
      <i aria-hidden="true" />
      {text}
    </p>
  );
}

const DESTS: { value: Destination; label: string }[] = [
  { value: "local", label: "This computer" },
  { value: "kaggle", label: "Kaggle" },
  { value: "server", label: "Custom server" },
];

export function Settings({ active, conn, dest, activeCount, profile, update, checkNow, onEngineChange, onLinkChange, where, onWhere, kaggleSeen, kaggleStatus, kaggleError, kaggleStopped, kagglePulls }: Props) {
  const [secretMode, setSecretMode] = useState(false);
  const [code, setCode] = useState(linkCode());
  const [copied, setCopied] = useState(false);
  const [reveal, setReveal] = useState(false);
  const [url, setUrl] = useState(isLocalEngine() ? "" : engineUrl());
  const [pick, setPick] = useState<Destination>(dest);
  const [pending, setPending] = useState<Destination | null>(null);
  const beta = useBeta();
  const [version, setVersion] = useState("");
  const [saved, setSaved] = useState(false);

  useEffect(() => {
    if (!isDesktop) return;
    import("@tauri-apps/api/app").then(async (m) => setVersion(await m.getVersion()));
  }, []);
  useEffect(() => setPick(dest), [dest]);
  // The code is shown only on request, for a short time, and hidden again when Settings is left.
  useEffect(() => {
    if (!active) setReveal(false);
  }, [active]);
  useEffect(() => {
    if (!reveal) return;
    const t = setTimeout(() => setReveal(false), REVEAL_MS);
    return () => clearTimeout(t);
  }, [reveal]);

  const gpu = profile?.gpu
    ? `${profile.gpus && profile.gpus > 1 ? `${profile.gpus} × ` : ""}${profile.gpu} · ${profile.vram_gb} GB`
    : profile?.device
      ? `${profile.device.toUpperCase()} (no graphics card found)`
      : "Unknown until the engine runs once";

  /** Switch where clips are made. A custom server is used only once its address is saved. */
  const go = (d: Destination) => {
    setPending(null);
    setPick(d);
    if (d === "kaggle") {
      if (!code) { setCode(newLinkCode()); onLinkChange(); }
      onWhere("kaggle");
    } else if (d === "local") {
      setEngineUrl("");
      setUrl("");
      onWhere("local");
      onEngineChange();
    } else if (url.trim()) {
      setEngineUrl(url);
      onWhere("local");
      onEngineChange();
    }
  };
  const choose = (d: Destination) => {
    if (d === dest) { setPending(null); setPick(d); return; }
    if (activeCount > 0) { setPending(d); return; }
    go(d);
  };

  const cellText = code ? (secretMode ? kaggleSecretCell : kaggleCell(code)) : "";
  const copy = async (text: string) => {
    await navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1400);
  };

  return (
    <div className="settings">
      <div className="settings__head">
        <h1>Settings</h1>
        <p className="hint">Where clips are made, updates and beta features.</p>
      </div>

      <section className="set">
        <H icon="cloud">Where clips are made</H>
        <Seg label="Make clips on" value={pick} options={DESTS} onChange={choose} />
        <p className={`linkline linkline--${conn.tone === "ready" ? "ok" : conn.tone}`}><i aria-hidden="true" />{conn.label}. {conn.detail}</p>
        {pending && (
          <div className="confirm" role="alert">
            <p>{activeCount} {activeCount === 1 ? "clip is" : "clips are"} still being made on {DESTS.find((d) => d.value === dest)!.label}. Switching now stops showing {activeCount === 1 ? "it" : "them"} here{dest === "kaggle" ? " and Kaggle stops them" : ""}.</p>
            <div className="row">
              <button className="btn btn--ghost" onClick={() => setPending(null)}>Keep {DESTS.find((d) => d.value === dest)!.label}</button>
              <button className="btn btn--danger" onClick={() => go(pending)}>Switch to {DESTS.find((d) => d.value === pending)!.label}</button>
            </div>
          </div>
        )}

        {pick === "local" && (
          profile?.gpu && dest === "local" ? (
            <div className="stats">
              <div className="stat"><span>Graphics card</span><b>{profile.gpu}</b></div>
              <div className="stat"><span>Memory</span><b>{profile.vram_gb ?? "?"} GB{profile.gpus && profile.gpus > 1 ? " each" : ""}</b></div>
              <div className="stat"><span>Cards</span><b>{profile.gpus ?? 1}</b></div>
            </div>
          ) : (
            <p className="set__v">{dest === "local" ? gpu : "Uses the engine that comes with Ecto Studio."}</p>
          )
        )}

        {pick === "server" && (
          <form
            className="row"
            onSubmit={(e) => {
              e.preventDefault();
              if (!url.trim()) return;
              if (activeCount > 0 && dest !== "server") { setPending("server"); return; }
              go("server");
              setSaved(true);
              setTimeout(() => setSaved(false), 1400);
            }}
          >
            <label className="label" htmlFor="server-url">Server address (a machine running <code>ecto serve</code>)</label>
            <input id="server-url" className="input" value={url} placeholder="https://my-gpu-box:7432" autoComplete="off" spellCheck={false}
              onChange={(e) => setUrl(e.target.value)} />
            <button className="btn btn--ghost" type="submit" disabled={!url.trim()}>{saved ? "Saved" : "Use this server"}</button>
          </form>
        )}

        {pick === "kaggle" && (code ? (
          <ol className="steps">
            <li>
              <b>Open a Kaggle notebook</b> with GPU T4 x2 and Internet on.
            </li>
            <li>
              <b>Paste this cell and run it.</b> Leave it running.
              <div className="row">
                <Seg label="Where the code lives" value={secretMode ? "secret" : "cell"}
                  options={[{ value: "cell", label: "In the cell" }, { value: "secret", label: "In Kaggle Secrets (safer)" }]}
                  onChange={(v) => setSecretMode(v === "secret")} />
              </div>
              {secretMode && (
                <p className="hint small">Add a secret named <code>ECTO_LINK</code> (Add-ons, then Secrets) holding your link code, and attach it to the notebook. The cell then holds no code.</p>
              )}
              <pre className="cell mono" aria-label="Kaggle cell">{secretMode ? kaggleSecretCell : maskedCell(cellText, code)}</pre>
              <div className="row">
                <button className="btn btn--ghost" onClick={() => void copy(cellText)}>{copied ? "Copied" : "Copy cell"}</button>
                {secretMode && <button className="btn btn--ghost" onClick={() => void copy(code)}>Copy link code</button>}
              </div>
              <div className="row secret">
                <span className="label label--inline">Link code</span>
                <code className="mono secret__v">{reveal ? code : maskCode(code)}</code>
                <button className="btn btn--ghost btn--xs" onClick={() => setReveal((v) => !v)} aria-pressed={reveal}>{reveal ? "Hide" : "Show for 20 s"}</button>
              </div>
              <p className="hint small">The code works like a password: anyone with it can send clips to your notebook.</p>
            </li>
            <li>
              <b>Wait for Connected</b> below, then make clips as usual.
              {where === "kaggle" && <KaggleLine status={kaggleStatus} seen={kaggleSeen} error={kaggleError} stopped={kaggleStopped} />}
            </li>
            <li className="steps__more">
              <div className="row">
                <button className="btn btn--ghost" title="Makes a new code. The old one stops working: run the new cell in Kaggle."
                  onClick={async () => { await relayBye(code); setCode(newLinkCode()); setReveal(false); onLinkChange(); }}>
                  New code
                </button>
                <button className="btn btn--ghost"
                  onClick={async () => { await relayBye(code); unlink(); setCode(null); setReveal(false); onLinkChange(); go("local"); }}>
                  Unlink Kaggle
                </button>
              </div>
              <p className="hint small">Jobs and clips pass through the Ecto relay, end-to-end encrypted with this code: the relay can't read your prompts or clips, and deletes everything after 24 hours. Finished clips are kept on this computer.</p>
            </li>
          </ol>
        ) : (
          <div className="row">
            <button className="btn btn--go btn--sm" onClick={() => { setCode(newLinkCode()); onLinkChange(); onWhere("kaggle"); }}>Link Kaggle</button>
          </div>
        ))}
      </section>

      <section className="set">
        <H icon="info">Beta features</H>
        <p className="hint">New features that have not passed a full test run on a GPU yet: long clips, start from a picture, sound, edit any area and model downloads. They may fail or change.</p>
        <div className="row">
          <label className="toggle">
            <input type="checkbox" checked={beta} onChange={(e) => setBeta(e.target.checked)} />
            <i aria-hidden="true" />
            Show beta features
          </label>
        </div>
      </section>

      {beta && (
        <section className="set">
          <H icon="download">Models</H>
          <ModelsPanel key={where} where={where} kagglePulls={kagglePulls} />
        </section>
      )}

      {isDesktop && (
        <section className="set">
          <H icon="refresh">Updates</H>
          <p className="hint">Ecto Studio updates itself. New versions download in the background and are checked for a valid signature before they install.</p>
          <div className="row">
            <span className="set__v">Version {version || "…"}</span>
            {update.kind === "ready" ? (
              <button className="btn btn--go btn--sm" onClick={restartNow}>Restart to update to {update.version}</button>
            ) : (
              <button className="btn btn--ghost" onClick={checkNow} disabled={update.kind === "checking" || update.kind === "downloading"}>
                {update.kind === "checking" ? "Checking…" : update.kind === "downloading" ? `Downloading ${update.pct}%` : "Check now"}
              </button>
            )}
          </div>
          {update.kind === "current" && <p className="hint">You have the latest version.</p>}
          {update.kind === "error" && <p className="err">Could not check: {update.message}</p>}
        </section>
      )}

      <section className="set">
        <H icon="info">About</H>
        <p className="hint">Ecto is open source under the Apache-2.0 licence. Models you download keep their own licences.</p>
      </section>
    </div>
  );
}
