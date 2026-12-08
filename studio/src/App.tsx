import { useCallback, useMemo, useState } from "react";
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
  useKaggleLink(onKaggle, linkKey);
  const onKaggleEngine = /trycloudflare\.com/.test(engineUrl());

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
        {TABS.map((t) => (
          <button key={t.id} className="tab" aria-current={tab === t.id ? "page" : undefined} onClick={() => setTab(t.id)}>
            {t.label}
          </button>
        ))}
      </TitleBar>

      <main className="main">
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
          />
        )}
      </main>
    </div>
  );
}
