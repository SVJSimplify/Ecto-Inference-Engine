import { useEffect, useState } from "react";
import { engineUrl, isDesktop, setEngineUrl, type Profile } from "../engine";
import type { UpdateState } from "../updater";
import { restartNow } from "../updater";
import { kaggleCell, linkCode, newLinkCode, unlink, type Target } from "../kaggleLink";
import type { EngineStatus } from "../useEngine";
import { Seg } from "../components/Seg";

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
}

function ago(at: number) {
  const s = Math.max(1, Math.round((Date.now() - at) / 1000));
  return s < 60 ? `${s} s ago` : s < 3600 ? `${Math.round(s / 60)} min ago` : `${Math.round(s / 3600)} h ago`;
}

function KaggleLine({ status, seen }: { status: EngineStatus; seen: number }) {
  const [dot, text] =
    status === "ready"
      ? ["ok", "Your notebook is online and ready."]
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

export function Settings({ profile, update, checkNow, onEngineChange, onLinkChange, where, onWhere, kaggleSeen, kaggleStatus }: Props) {
  const [code, setCode] = useState(linkCode());
  const [copied, setCopied] = useState(false);
  const [url, setUrl] = useState(engineUrl());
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
      <h1>Settings</h1>

      <section className="set">
        <h2>This computer</h2>
        <p className="set__v">{gpu}</p>
      </section>

      <section className="set">
        <h2>Where clips are made</h2>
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
        <h2>Kaggle</h2>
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
              Run this cell in your Kaggle notebook (Internet on) and leave it running. It picks up the clips you ask for
              here, makes them on Kaggle's GPU and sends them back. Keep the cell private: the code in it works like a password.
            </p>
            <pre className="cell mono">{kaggleCell(code)}</pre>
            {where === "kaggle" && <KaggleLine status={kaggleStatus} seen={kaggleSeen} />}
            <div className="row">
              <button
                className="btn btn--ghost"
                onClick={async () => {
                  await navigator.clipboard.writeText(kaggleCell(code));
                  setCopied(true);
                  setTimeout(() => setCopied(false), 1400);
                }}
              >
                {copied ? "Copied" : "Copy cell"}
              </button>
              <button
                className="btn btn--ghost"
                onClick={() => {
                  unlink();
                  setCode(null);
                  onLinkChange();
                }}
              >
                Unlink Kaggle
              </button>
            </div>
            <p className="hint small">
              Clips travel through ntfy.sh, a free relay, on a private channel. Files up to 15 MB; finished clips are saved on
              this computer.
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

      {isDesktop && (
        <section className="set">
          <h2>Updates</h2>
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
        <h2>About</h2>
        <p className="hint">Ecto is open source under the Apache-2.0 licence. Models you download keep their own licences.</p>
      </section>
    </div>
  );
}
