import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { api, engineUrl, type Job, type JobRequest } from "./engine";
import { useEngine } from "./useEngine";
import { useUpdater, restartNow } from "./updater";
import { useKaggleLink } from "./kaggleLink";
import { TitleBar } from "./components/TitleBar";
import { Create } from "./screens/Create";
import { Library } from "./screens/Library";
import { Settings } from "./screens/Settings";

type Tab = "create" | "library" | "settings";
const TABS: { id: Tab; label: string }[] = [
  { id: "create", label: "Create" },
  { id: "library", label: "Library" },
  { id: "settings", label: "Settings" },
];

export function App() {
  const [tab, setTab] = useState<Tab>("create");
  const [engineKey, setEngineKey] = useState(0);
  const [editing, setEditing] = useState<Job | null>(null);
  const [prompt, setPrompt] = useState("");
  const { status, profile, jobs, upsert } = useEngine(String(engineKey));
  const { state: update, checkNow } = useUpdater();
  const [linkKey, setLinkKey] = useState(0);
  const onKaggle = useCallback(() => setEngineKey((k) => k + 1), []);
  const link = useKaggleLink(onKaggle, linkKey);
  const [toast, setToast] = useState("");
  useEffect(() => {
    if (link.kind !== "connected") return;
    setToast("Connected to your Kaggle GPU");
    const t = setTimeout(() => setToast(""), 3500);
    return () => clearTimeout(t);
  }, [link.kind === "connected" ? link.url : ""]);
  const onKaggleEngine = /trycloudflare\.com|lhr\.life|pinggy\.link/.test(engineUrl());

  const navRef = useRef<HTMLSpanElement>(null);
  const [ind, setInd] = useState<{ x: number; w: number } | null>(null);
  useLayoutEffect(() => {
    const place = () => {
      const el = navRef.current?.parentElement?.querySelector<HTMLElement>('.tab[aria-current="page"]');
      if (el) setInd({ x: el.offsetLeft + 12, w: el.offsetWidth - 24 });
    };
    place();
    document.fonts?.ready.then(place);
    window.addEventListener("resize", place);
    return () => window.removeEventListener("resize", place);
  }, [tab]);

  const list = useMemo(() => [...jobs.values()].sort((a, b) => b.created_ms - a.created_ms), [jobs]);

  const submit = async (req: JobRequest) => {
    const job = await api.submit(req);
    upsert({ ...job, request: job.request ?? req });
    setTab("create");
    return job;
  };

  const statusText =
    status === "ready"
      ? `${onKaggleEngine ? "Kaggle · " : ""}${profile?.gpu ?? "Engine ready"}`
      : status === "connecting"
        ? onKaggleEngine ? "Connecting to Kaggle…" : "Starting engine…"
        : onKaggleEngine ? "Kaggle session ended" : "Engine stopped";

  return (
    <div className="app">
      <TitleBar
        right={
          <>
            {update.kind === "ready" && (
              <button className="pill pill--update" onClick={restartNow}>Restart to update</button>
            )}
            <span className={`pill pill--${status}`} title={statusText}>
              <i aria-hidden="true" />
              {statusText}
            </span>
          </>
        }
      >
        <span ref={navRef} className="tab__ind" style={ind ? { transform: `translateX(${ind.x}px)`, width: ind.w } : { width: 0 }} aria-hidden="true" />
        {TABS.map((t) => (
          <button key={t.id} className="tab" aria-current={tab === t.id ? "page" : undefined} onClick={() => setTab(t.id)}>
            {t.label}
          </button>
        ))}
      </TitleBar>

      {toast && (
        <div className="toast" role="status">
          <i aria-hidden="true" />
          {toast}
        </div>
      )}
      <main className="main" key={tab}>
        {tab === "create" && (
          <Create
            jobs={list}
            profile={profile}
            ready={status === "ready"}
            onSubmit={submit}
            onCancel={(id) => api.cancel(id).then(upsert).catch(() => {})}
            editing={editing}
            setEditing={setEditing}
            prompt={prompt}
            setPrompt={setPrompt}
          />
        )}
        {tab === "library" && (
          <Library
            jobs={list}
            onSubmit={(r) => void submit(r).catch(() => {})}
            onEdit={(j) => {
              setEditing(j);
              setTab("create");
            }}
          />
        )}
        {tab === "settings" && (
          <Settings
            profile={profile}
            update={update}
            checkNow={checkNow}
            onEngineChange={() => setEngineKey((k) => k + 1)}
            onLinkChange={() => setLinkKey((k) => k + 1)}
            link={link}
          />
        )}
      </main>
    </div>
  );
}
