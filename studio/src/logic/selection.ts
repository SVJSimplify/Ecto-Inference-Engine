// Which clip the Create stage shows. The person's choice always wins: a job that starts, updates or finishes
// in the background never takes the stage from a clip they are looking at.

export interface JobLike {
  id: string;
  status: "queued" | "running" | "done" | "error" | "cancelled";
  output?: string | null;
  created_ms: number;
}

export function activeJob<J extends JobLike>(jobs: J[]): J | undefined {
  return jobs.find((j) => j.status === "running") ?? jobs.find((j) => j.status === "queued");
}

/** The clip on the stage: the selected one if it still exists, else the running job, else the newest finished clip. */
export function shownJob<J extends JobLike>(jobs: J[], selected: string | null): J | undefined {
  const picked = selected ? jobs.find((j) => j.id === selected) : undefined;
  return picked ?? activeJob(jobs) ?? jobs.find((j) => j.status === "done" && !!j.output);
}

/** After a submit: show the new job only when the person is not inspecting a finished clip. */
export function selectAfterSubmit<J extends JobLike>(jobs: J[], selected: string | null, newId: string): string | null {
  const current = shownJob(jobs, selected);
  return current && current.status === "done" ? (selected ?? current.id) : newId;
}
