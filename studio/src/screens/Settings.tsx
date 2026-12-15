import { useEffect, useState } from "react";
import { engineUrl, isDesktop, setEngineUrl, type Profile, type Pull } from "../engine";
import type { UpdateState } from "../updater";
import { restartNow } from "../updater";
import { kaggleCell, kaggleSecretCell, linkCode, newLinkCode, unlink, type Target } from "../kaggleLink";
import { relayBye } from "../relay";
import type { EngineStatus } from "../useEngine";
import { Seg } from "../components/Seg";
import { Icon, type IconName } from "../components/Icon";
import { ModelsPanel } from "../components/ModelsPanel";
import { setBeta, useBeta } from "../beta";

const H = ({ icon, children }: { icon: IconName; children: string }) => (
  <h2 className="set__h"><span className="set__ico"><Icon name={icon} size={15} /></span>{children}</h2>
);

interface Props {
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

export function Settings({ profile, update, checkNow, onEngineChange, onLinkChange, where, onWhere, kaggleSeen, kaggleStatus, kaggleError, kaggleStopped, kagglePulls }: Props) {
  const [secretMode, setSecretMode] = useState(false);
  const [code, setCode] = useState(linkCode());
  const [copied, setCopied] = useState(false);
  const [url, setUrl] = useState(engineUrl());
  const beta = useBeta();
  const [version, setVersion] = useState("");
  const [saved, setSaved] = useState(false);

  useEffect(() => {
    if (!isDesktop) return;
    import("@tauri-apps/api/app").then(async (m) => setVersion(await m.getVersion()));
  }, []);

  const gpu = profile?.gpu
    ? `${profile.gpus && profile.gpus > 1 ? `${profile.gpus} × ` : ""}${profile.gpu} · ${profile.vram_gb} GB`
    : profile?.device
      ? `${profile.device.toUpperCase()} (no graphics card found)`
      : "Unknown until the engine runs once";

  return (
    <div className="settings">
      <div className="settings__head">
        <h1>Settings</h1>
        <p className="hint">Where clips are made, your Kaggle link and updates.</p>
      </div>

      <section className="set">
        <H icon="chip">This computer</H>
        {profile?.gpu ? (
          <div className="stats">
            <div className="stat"><span>Graphics card</span><b>{profile.gpu}</b></div>
            <div className="stat"><span>Memory</span><b>{profile.vram_gb ?? "?"} GB{profile.gpus && profile.gpus > 1 ? " each" : ""}</b></div>
            <div className="stat"><span>Cards</span><b>{profile.gpus ?? 1}</b></div>
          </div>
        ) : (
          <p className="set__v">{gpu}</p>
        )}
      </section>

      <section className="set">
        <H icon="cloud">Where clips are made</H>
        <p className="hint">
          Leave this empty to use this computer. To use a stronger machine (a cloud or Kaggle GPU running{" "}
          <code>ecto serve</code>), paste its address.
        </p>
        <form
          className="row"
          onSubmit={(e) => {
            e.preventDefault();
            setEngineUrl(url);
            setUrl(engineUrl());
            setSaved(true);
            setTimeout(() => setSaved(false), 1400);
            onEngineChange();
          }}
        >
          <input className="input" value={url} placeholder="http://127.0.0.1:7432" onChange={(e) => setUrl(e.target.value)} />
          <button className="btn btn--ghost" type="submit">{saved ? "Saved" : "Use this"}</button>
        </form>
      </section>

      <section className="set">
        <H icon="link">Kaggle</H>
        {code ? (
          <>
            <div className="row">
              <Seg
                label="Make clips on"
                value={where}
                options={[
                  { value: "local", label: "This computer" },
                  { value: "kaggle", label: "Kaggle" },
                ]}
                onChange={onWhere}
              />
            </div>
            <p className="hint">
              Run this cell in a Kaggle notebook (GPU T4 x2, Internet on) and leave it running. It picks up the clips you
              ask for here, makes them on Kaggle's GPUs and sends them back. The code in it works like a password.
            </p>
            <div className="row">
              <Seg
                label="Where the code lives"
                value={secretMode ? "secret" : "cell"}
                options={[
                  { value: "cell", label: "In the cell" },
                  { value: "secret", label: "In Kaggle Secrets (safer)" },
                ]}
                onChange={(v) => setSecretMode(v === "secret")}
              />
            </div>
            {secretMode ? (
              <>
                <p className="hint small">
                  In the notebook open Add-ons, then Secrets, add a secret named <code>ECTO_LINK</code> with this value and
                  attach it to the notebook. The cell then holds no code, so the notebook is safe to share.
                </p>
                <pre className="cell mono">{code}</pre>
                <pre className="cell mono">{kaggleSecretCell}</pre>
              </>
            ) : (
              <pre className="cell mono">{kaggleCell(code)}</pre>
            )}
            {where === "kaggle" && <KaggleLine status={kaggleStatus} seen={kaggleSeen} error={kaggleError} stopped={kaggleStopped} />}
            <div className="row">
              <button
                className="btn btn--ghost"
                onClick={async () => {
                  await navigator.clipboard.writeText(secretMode ? kaggleSecretCell : kaggleCell(code));
                  setCopied(true);
                  setTimeout(() => setCopied(false), 1400);
                }}
              >
                {copied ? "Copied" : "Copy cell"}
              </button>
              <button
                className="btn btn--ghost"
                title="Makes a new code. The old one stops working: run the new cell in Kaggle."
                onClick={async () => {
                  await relayBye(code);
                  setCode(newLinkCode());
                  onLinkChange();
                }}
              >
                New code
              </button>
              <button
                className="btn btn--ghost"
                onClick={async () => {
                  await relayBye(code);
                  unlink();
                  setCode(null);
                  onLinkChange();
                }}
              >
                Unlink Kaggle
              </button>
            </div>
            <p className="hint small">
              Jobs and clips pass through the Ecto relay, end-to-end encrypted with this code: the relay can't read your
              prompts or clips, and deletes everything after 24 hours. Finished clips are kept on this computer.
            </p>
          </>
        ) : (
          <>
            <p className="hint">Make clips on Kaggle's free GPUs. Link once, then run one cell in each new Kaggle session.</p>
            <div className="row">
              <button
                className="btn btn--ghost"
                onClick={() => {
                  setCode(newLinkCode());
                  onLinkChange();
                }}
              >
                Link Kaggle
              </button>
            </div>
          </>
        )}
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
