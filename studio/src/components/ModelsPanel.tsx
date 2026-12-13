import { useEffect, useState } from "react";
import { api, engineUrl, isLocalEngine, type Pull, type VideoModel } from "../engine";
import { relayPull } from "../relay";
import type { Target } from "../kaggleLink";
import { modelName } from "../screens/Create";

interface Props {
  where: Target;
  /** Downloads on the linked Kaggle notebook, as it reports them. */
  kagglePulls: Map<string, Pull>;
}

const gb = (b: number) => `${(b / 1e9).toFixed(b >= 1e10 ? 0 : 1)} GB`;

/** Get any model onto the machine that makes clips: this computer, your server, or your Kaggle notebook. */
export function ModelsPanel({ where, kagglePulls }: Props) {
  const onKaggle = where === "kaggle";
  const [catalog, setCatalog] = useState<VideoModel[]>([]);
  const [local, setLocal] = useState<Pull[]>([]); // this engine's downloads
  const [started, setStarted] = useState<Map<string, Pull>>(new Map()); // Kaggle downloads not reported yet
  const [link, setLink] = useState("");
  const [accepted, setAccepted] = useState<Set<string>>(new Set());
  const [err, setErr] = useState("");

  useEffect(() => {
    api.models().then(setCatalog);
  }, []);

  const pulls = onKaggle ? [...new Map([...started, ...kagglePulls]).values()].reverse() : local;
  const running = pulls.some((p) => p.state === "running");

  // This engine's list: poll while something downloads.
  useEffect(() => {
    if (onKaggle) return;
    let stop = false;
    const tick = () => api.pulls().then((p) => !stop && setLocal(p)).catch(() => {});
    tick();
    const t = window.setInterval(tick, running ? 2000 : 10000);
    return () => {
      stop = true;
      window.clearInterval(t);
    };
  }, [onKaggle, running]);

  const where_ = onKaggle ? "your Kaggle notebook" : isLocalEngine() ? "this computer" : engineUrl().replace(/^https?:\/\//, "");

  async function get(source: string, accept = false) {
    setErr("");
    try {
      if (onKaggle) {
        const id = await relayPull(source, accept);
        setStarted((m) => new Map(m).set(id, { id, source, state: "running", done_bytes: 0, total_bytes: 0, file: "starting" }));
      } else {
        await api.pull(source, accept);
        setLocal(await api.pulls());
      }
      setLink("");
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  }

  const busy = (source: string, repo?: string) =>
    pulls.some((p) => p.state === "running" && (p.source === source || (repo && p.source === repo)));

  return (
    <>
      <p className="hint">Downloads go to {where_}. Gated models use the HF_TOKEN set there.</p>
      <form
        className="row"
        onSubmit={(e) => {
          e.preventDefault();
          if (link.trim()) void get(link.trim());
        }}
      >
        <input className="input" value={link} placeholder="Hugging Face link or owner/repo" onChange={(e) => setLink(e.target.value)} />
        <button className="btn btn--ghost" type="submit" disabled={!link.trim()}>Download</button>
      </form>
      {err && <p className="hint models__err">{err}</p>}

      {catalog.length > 0 && (
        <ul className="models">
          {catalog.map((m) => {
            const needsOk = m.licence_accept && !accepted.has(m.id);
            const have = !onKaggle && m.downloaded;
            return (
              <li key={m.id} className="models__row">
                <span className="models__name">
                  <b>{modelName(m)}</b>
                  <span className="models__meta">
                    {m.min_vram_gb} GB · {m.t4 === "tested" ? "tested on T4" : m.t4 === "too_big" ? "too big for one T4" : "untested on T4"}
                  </span>
                </span>
                {m.licence_accept && !have && (
                  <label className="models__ok">
                    <input
                      type="checkbox"
                      checked={accepted.has(m.id)}
                      onChange={(e) =>
                        setAccepted((s) => {
                          const n = new Set(s);
                          if (e.target.checked) n.add(m.id);
                          else n.delete(m.id);
                          return n;
                        })
                      }
                    />
                    I accepted its licence on Hugging Face
                  </label>
                )}
                <button
                  className="btn btn--ghost"
                  disabled={have || needsOk || busy(m.id, m.repo)}
                  onClick={() => void get(m.id, m.licence_accept)}
                >
                  {have ? "Downloaded" : busy(m.id, m.repo) ? "Downloading" : "Download"}
                </button>
              </li>
            );
          })}
        </ul>
      )}

      {pulls.length > 0 && (
        <ul className="pulls">
          {pulls.slice(0, 6).map((p) => {
            const pct = p.total_bytes ? Math.min(100, (100 * p.done_bytes) / p.total_bytes) : 0;
            return (
              <li key={p.id} className="pull" data-state={p.state}>
                <span className="pull__name">{p.source}</span>
                <span className="pull__t">
                  {p.state === "running"
                    ? p.total_bytes
                      ? `${gb(p.done_bytes)} of ${gb(p.total_bytes)}`
                      : "starting"
                    : p.state === "done"
                      ? "Ready"
                      : p.error || "Failed"}
                </span>
                {p.state === "running" && <span className="pull__bar"><i style={{ width: `${pct}%` }} /></span>}
              </li>
            );
          })}
        </ul>
      )}
    </>
  );
}
