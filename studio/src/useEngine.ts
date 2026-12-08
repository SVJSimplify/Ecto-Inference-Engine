import { useCallback, useEffect, useRef, useState } from "react";
import { api, watchJobs, type Job, type Profile } from "./engine";

export type EngineStatus = "connecting" | "ready" | "down";

/** Engine connection, this PC's profile, and every job (kept live through the event stream). */
export function useEngine(engineKey: string) {
  const [status, setStatus] = useState<EngineStatus>("connecting");
  const [profile, setProfile] = useState<Profile | null>(null);
  const [jobs, setJobs] = useState<Map<string, Job>>(new Map());
  const retry = useRef<number | undefined>(undefined);

  const upsert = useCallback((job: Job) => {
    setJobs((prev) => {
      const next = new Map(prev);
      next.set(job.id, { ...prev.get(job.id), ...job });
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

    setStatus("connecting");
    connect();
    return () => {
      alive = false;
      stop?.();
      window.clearTimeout(retry.current);
    };
  }, [engineKey, upsert]);

  return { status, profile, jobs, upsert };
}
