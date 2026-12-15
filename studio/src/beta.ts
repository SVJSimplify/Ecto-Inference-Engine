import { useEffect, useState } from "react";

/** Features built on ecto-next without a passing GPU run yet. Off until the person turns them on in Settings. */
const KEY = "ecto.beta";
const EVENT = "ecto-beta";

export const betaOn = () => {
  try {
    return localStorage.getItem(KEY) === "1";
  } catch {
    return false;
  }
};

export function setBeta(on: boolean) {
  if (on) localStorage.setItem(KEY, "1");
  else localStorage.removeItem(KEY);
  window.dispatchEvent(new Event(EVENT));
}

export function useBeta() {
  const [on, setOn] = useState(betaOn);
  useEffect(() => {
    const sync = () => setOn(betaOn());
    window.addEventListener(EVENT, sync);
    window.addEventListener("storage", sync);
    return () => {
      window.removeEventListener(EVENT, sync);
      window.removeEventListener("storage", sync);
    };
  }, []);
  return on;
}
