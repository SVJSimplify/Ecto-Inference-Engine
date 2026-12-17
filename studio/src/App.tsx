import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { api, isLocalEngine, type Job, type JobRequest } from "./engine";
import { useEngine } from "./useEngine";
import { useUpdater, restartNow } from "./updater";
import { setTarget, target, type Target } from "./kaggleLink";
import { relayBye, relayCancel, relaySubmit, useRelay } from "./relay";
import { TitleBar } from "./components/TitleBar";
import { Create } from "./screens/Create";
import { Library } from "./screens/Library";
import { Settings } from "./screens/Settings";
import { Story } from "./screens/Story";
import { Icon, type IconName } from "./components/Icon";
import { connectionView, shortLabel, type Destination } from "./logic/connection";

type Tab = "create" | "story" | "library" | "settings";
const TABS: { id: Tab; label: string; icon: IconName }[] = [
  { id: "create", label: "Create", icon: "create" },
  { id: "story", label: "Story", icon: "film" },
  { id: "library", label: "Library", icon: "library" },
  { id: "settings", label: "Settings", icon: "settings" },
];

export function App() {
  const [tab, setTab] = useState<Tab>("create");
  const [engineKey, setEngineKey] = useState(0);
  const [editing, setEditing] = useState<Job | null>(null);
  const [prompt, setPrompt] = useState("");
  const [where, setWhere] = useState<Target>(target());
  const [linkKey, setLinkKey] = useState(0);
  const local = useEngine(String(engineKey));
  const relay = useRelay(where === "kaggle", linkKey);
  const onKaggle = where === "kaggle";
  const { status, profile, jobs, upsert } = onKaggle ? relay : local;
  const { state: update, checkNow } = useUpdater();
  const [toast, setToast] = useState("");
  useEffect(() => {
    if (!onKaggle || relay.status !== "ready") return;
    setToast("Connected to your Kaggle GPU");
    const t = setTimeout(() => setToast(""), 3500);
    return () => clearTimeout(t);
  }, [onKaggle, relay.status]);

  const list = useMemo(() => [...jobs.values()].sort((a, b) => b.created_ms - a.created_ms), [jobs]);
  const doneCount = useMemo(() => list.filter((j) => j.status === "done" && j.output).length, [list]);

  const navRef = useRef<HTMLSpanElement>(null);
  const [ind, setInd] = useState<{ x: number; w: number } | null>(null);
  useLayoutEffect(() => {
    const place = () => {
      const el = navRef.current?.parentElement?.querySelector<HTMLElement>('.tab[aria-current="page"]');
      if (el) setInd({ x: el.offsetLeft, w: el.offsetWidth });
    };
    place();
    document.fonts?.ready.then(place);
    window.addEventListener("resize", place);
    return () => window.removeEventListener("resize", place);
  }, [tab, doneCount]);


  const submit = async (req: JobRequest) => {
    const job = onKaggle ? await relaySubmit(req) : await api.submit(req);
    upsert({ ...job, request: job.request ?? req });
    setTab("create");
    return job;
  };

  const dest: Destination = onKaggle ? "kaggle" : isLocalEngine() ? "local" : "server";
  const worker = onKaggle ? null : local.worker;
  const conn = connectionView(dest, status, worker?.worker, profile?.gpu, worker?.error ?? undefined);
  const onFix = (fix: string) => {
    if (fix === "Start engine") setEngineKey((k) => k + 1);
    else setTab("settings");
  };
  const activeCount = list.filter((j) => j.status === "running" || j.status === "queued").length;

  return (
    <div className="app">
      <TitleBar
        right={
          <>
            {update.kind === "ready" && (
              <button className="pill pill--update" onClick={restartNow}>Restart to update</button>
            )}
            <button className={`pill pill--${conn.tone}`} title={conn.detail} onClick={() => setTab("settings")} aria-label={`${conn.label}. Open connection settings`}>
              <i aria-hidden="true" />
              <span className="pill__long">{conn.label}</span>
              <span className="pill__short">{shortLabel(conn)}</span>
            </button>
          </>
        }
      >
        <span ref={navRef} className="tab__ind" style={ind ? { transform: `translateX(${ind.x}px)`, width: ind.w } : { width: 0 }} aria-hidden="true" />
        {TABS.map((t) => (
          <button key={t.id} className="tab" aria-current={tab === t.id ? "page" : undefined} onClick={() => setTab(t.id)}>
            <Icon name={t.icon} size={15} />
            {t.label}
            {t.id === "library" && doneCount > 0 && <span className="tab__n">{doneCount}</span>}
          </button>
        ))}
      </TitleBar>

      {toast && (
        <div className="toast" role="status">
          <i aria-hidden="true" />
          {toast}
        </div>
      )}
      {/* Every screen stays mounted, so a half-written prompt or an open panel survives a tab switch. */}
      <main className="main">
        <div className="view" hidden={tab !== "create"}>
          <Create
            jobs={list}
            profile={profile}
            conn={conn}
            worker={worker}
            onFix={onFix}
            onSubmit={submit}
            onCancel={(id) => (onKaggle ? relayCancel(id) : api.cancel(id).then(upsert)).catch(() => {})}
            editing={editing}
            setEditing={setEditing}
            prompt={prompt}
            setPrompt={setPrompt}
          />
        </div>
        <div className="view" hidden={tab !== "story"}><Story jobs={list} onSubmit={submit} /></div>
        <div className="view" hidden={tab !== "library"}>
          <Library
            jobs={list}
            onSubmit={(r) => void submit(r).catch(() => {})}
            onEdit={(j) => {
              setEditing(j);
              setTab("create");
            }}
          />
        </div>
        <div className="view" hidden={tab !== "settings"}>
          <Settings
            active={tab === "settings"}
            conn={conn}
            dest={dest}
            activeCount={activeCount}
            profile={profile}
            update={update}
            checkNow={checkNow}
            onEngineChange={() => setEngineKey((k) => k + 1)}
            onLinkChange={() => {
              setLinkKey((k) => k + 1);
              setWhere(target());
            }}
            where={where}
            onWhere={(t) => {
              if (t === "local" && where === "kaggle") void relayBye(); // Kaggle stops this app's clips
              setTarget(t);
              setWhere(t);
            }}
            kaggleSeen={relay.lastHello}
            kaggleStatus={relay.status}
            kaggleError={relay.relayError}
            kaggleStopped={relay.stoppedByKaggle}
            kagglePulls={relay.pulls}
          />
        </div>
      </main>
    </div>
  );
}
