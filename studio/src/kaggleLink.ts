// The Kaggle link code. Each linked app gets a random 24-character code; it names the private relay channels
// (see relay.ts) and works like a password, so it lives only on this computer and in your notebook cell.

const KEY = "ecto.kaggleLink";
const TARGET = "ecto.target";

export function linkCode(): string | null {
  try {
    return localStorage.getItem(KEY);
  } catch {
    return null;
  }
}

export function newLinkCode(): string {
  const bytes = crypto.getRandomValues(new Uint8Array(18));
  const code = btoa(String.fromCharCode(...bytes)).replace(/[+/=]/g, "").slice(0, 24);
  try {
    localStorage.setItem(KEY, code);
  } catch {
    /* without storage the link lasts for this session only */
  }
  setTarget("kaggle");
  return code;
}

export function unlink() {
  try {
    localStorage.removeItem(KEY);
  } catch {
    /* nothing stored */
  }
  setTarget("local");
}

export type Target = "local" | "kaggle";

export function target(): Target {
  try {
    return localStorage.getItem(TARGET) === "kaggle" && linkCode() ? "kaggle" : "local";
  } catch {
    return "local";
  }
}

export function setTarget(t: Target) {
  try {
    localStorage.setItem(TARGET, t);
  } catch {
    /* default stays local */
  }
}

/** The cell when the code is kept in a Kaggle Secret named ECTO_LINK. */
// One cell for a fresh Kaggle session or a running one: bench/kaggle_go.sh installs Ecto if the session doesn't
// have it yet (Kaggle wipes it on restart), otherwise updates it, then starts the worker.
// The worker runs the same Ecto as this build: a release build sets VITE_ECTO_WORKER_REF to its tested
// release branch or tag; without it the cell follows main. No development branch is written into the code.
const ref = (import.meta.env?.VITE_ECTO_WORKER_REF as string | undefined)?.trim() || "main";
export const workerRef = /^[A-Za-z0-9][A-Za-z0-9._/-]*$/.test(ref) ? ref : "main";
const GO = `!curl -fsSL https://raw.githubusercontent.com/SVJSimplify/Ecto-Inference-Engine/${workerRef}/bench/kaggle_go.sh`;
const BRANCH = workerRef === "main" ? "" : `ECTO_BRANCH=${workerRef} `;
export const kaggleSecretCell = `${GO} | ${BRANCH}bash`;

export const kaggleCell = (code: string) =>
  `${GO} | ${BRANCH}ECTO_LINK=${code} bash`;
