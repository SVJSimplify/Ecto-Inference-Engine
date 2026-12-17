// One destination at a time, and one status line for it, used by the title bar, Create and Settings alike.

export type Destination = "local" | "kaggle" | "server";
export type LinkStatus = "connecting" | "ready" | "down";
export type WorkerState = "starting" | "ready" | "failed" | null | undefined;

export interface ConnectionView {
  /** Short text for the title bar. */
  label: string;
  /** Long text for Settings and hover. */
  detail: string;
  tone: "ready" | "wait" | "bad";
  /** Whether a clip can be sent now (it may still wait for the GPU to warm up). */
  canSubmit: boolean;
  /** The one action that fixes it, when something is wrong. */
  fix: string | null;
}

const NAMES: Record<Destination, string> = { local: "This computer", kaggle: "Kaggle", server: "Server" };

export function connectionView(dest: Destination, link: LinkStatus, worker: WorkerState, gpu?: string | null, error?: string): ConnectionView {
  const name = NAMES[dest];
  if (link === "ready" && worker === "failed") {
    return { label: `${name} · Failed`, detail: `The engine could not start${error ? `: ${error}` : ""}.`, tone: "bad", canSubmit: false, fix: dest === "local" ? "Start engine" : "Check server" };
  }
  if (link === "ready") {
    const warming = worker === "starting";
    return {
      label: `${name} · ${warming ? "Warming up" : "Ready"}`,
      detail: warming ? "Connected. The GPU is warming up; clips you queue start after it." : `Connected${gpu ? ` to ${gpu}` : ""}.`,
      tone: warming ? "wait" : "ready",
      canSubmit: true,
      fix: null,
    };
  }
  if (link === "connecting") {
    return {
      label: `${name} · Connecting`,
      detail: dest === "kaggle" ? "Waiting for your notebook. Run the cell in Kaggle and leave it running." : dest === "local" ? "Starting the engine on this computer." : "Trying the server address.",
      tone: "wait",
      canSubmit: false,
      fix: dest === "kaggle" ? "Connect Kaggle" : dest === "local" ? null : "Check server",
    };
  }
  return {
    label: `${name} · Offline`,
    detail: dest === "kaggle" ? "Your notebook is not answering. Run the cell again." : dest === "local" ? "The engine on this computer stopped." : "The server does not answer.",
    tone: "bad",
    canSubmit: false,
    fix: dest === "kaggle" ? "Connect Kaggle" : dest === "local" ? "Start engine" : "Check server",
  };
}

/** Short title-bar text when space is tight. */
export function shortLabel(v: ConnectionView): string {
  return v.label.replace("This computer", "Local");
}
