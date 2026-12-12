import { useCallback, useEffect, useRef, useState } from "react";
import { api, watchJobs, type Job, type Profile, type WorkerStatus } from "./engine";

export type EngineStatus = "connecting" | "ready" | "down";

const RANK: Record<Job["status"], number> = { queued: 0, running: 1, done: 2, error: 2, cancelled: 2 };

/** Engine connection, this PC's profile, and every job (kept live through the event stream). */
export function useEngine(engineKey: string) {
  const [status, setStatus] = useState<EngineStatus>("connecting");
  const [profile, setProfile] = useState<Profile | null>(null);
  const [jobs, setJobs] = useState<Map<string, Job>>(new Map());
  const [worker, setWorker] = useState<WorkerStatus | null>(null);
  const retry = useRef<number | undefined>(undefined);

  const upsert = useCallback((job: Job) => {
    setJobs((prev) => {
      const old = prev.get(job.id);
      const next = new Map(prev);
      // A reply can arrive after newer events (a job that fails or finishes instantly): never move a job backwards.
      next.set(job.id, old && RANK[old.status] > RANK[job.status] ? { ...job, ...old } : { ...old, ...job });
      return next;
    });
  }, []);

  useEffect(() => {
    let stop: (() => void) | undefined;
    let alive = true;

    const connect = async () => {
      try {
        await api.health();
        if (!alive) return;
        const [list, prof] = await Promise.all([api.jobs(), api.profile().catch(() => null)]);
        if (!alive) return;
        setJobs(new Map(list.map((j) => [j.id, j])));
        setProfile(prof);
        setStatus("ready");
        stop = watchJobs(upsert, () => {
          stop?.();
          setStatus("down");
          retry.current = window.setTimeout(connect, 2000);
        });
      } catch {
        if (!alive) return;
        setStatus((s) => (s === "ready" ? "down" : s));
        retry.current = window.setTimeout(connect, 1500);
      }
    };

    // The worker (Python, PyTorch, the GPU) starts in the background: poll until it is ready or failed, then slowly.
    let poll: number | undefined;
    const tick = async () => {
      const w = await api.status().catch(() => null);
      if (!alive) return;
      setWorker(w);
      poll = window.setTimeout(tick, w?.worker === "starting" || !w ? 2000 : 10000);
    };
    tick();

    setStatus("connecting");
    connect();
    return () => {
      alive = false;
      window.clearTimeout(poll);
      stop?.();
      window.clearTimeout(retry.current);
    };
  }, [engineKey, upsert]);

  return { status, profile, jobs, upsert, worker };
}
