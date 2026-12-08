// Ecto's own title bar: the window is frameless (decorations off), so this draws the drag area and the
// minimise / maximise / close buttons. On macOS the system traffic lights stay (overlay title bar) and
// only the space for them is reserved.
import { useEffect, useState, type ReactNode } from "react";
import { isDesktop } from "../engine";
import wordmark from "../assets/ecto-wordmark-tight.svg";

const isMac = /Mac/i.test(navigator.platform || navigator.userAgent);

async function win() {
  const { getCurrentWindow } = await import("@tauri-apps/api/window");
  return getCurrentWindow();
}

export function Mark({ size = 18 }: { size?: number }) {
  return (
    <svg className="mark" width={size} height={size} viewBox="0 0 24 24" aria-hidden="true">
      <rect x="3.6" y="3.6" width="16.8" height="16.8" rx="5" fill="none" stroke="currentColor" strokeWidth="3.4" />
    </svg>
  );
}

export function TitleBar({ children, right }: { children?: ReactNode; right?: ReactNode }) {
  const [max, setMax] = useState(false);

  useEffect(() => {
    if (!isDesktop || isMac) return;
    let stop: (() => void) | undefined;
    win().then(async (w) => {
      setMax(await w.isMaximized());
      stop = await w.onResized(async () => setMax(await w.isMaximized()));
    });
    return () => stop?.();
  }, []);

  const showControls = isDesktop && !isMac;

  return (
    <header className={`titlebar${isMac && isDesktop ? " titlebar--mac" : ""}`} data-tauri-drag-region>
      <div className="titlebar__brand" data-tauri-drag-region>
        <img className="titlebar__wm" src={wordmark} alt="Ecto" draggable={false} data-tauri-drag-region />
        <span className="titlebar__sub" data-tauri-drag-region>Studio</span>
      </div>
      <nav className="titlebar__nav">{children}</nav>
      <div className="titlebar__fill" data-tauri-drag-region />
      <div className="titlebar__right">{right}</div>
      {showControls && (
        <div className="wctl" role="group" aria-label="Window">
          <button className="wctl__b" aria-label="Minimise" onClick={async () => (await win()).minimize()}>
            <svg viewBox="0 0 12 12"><path d="M2 6.5h8" /></svg>
          </button>
          <button
            className="wctl__b"
            aria-label={max ? "Restore" : "Maximise"}
            onClick={async () => (await win()).toggleMaximize()}
          >
            {max ? (
              <svg viewBox="0 0 12 12">
                <rect x="2" y="4" width="6" height="6" rx="1.2" />
                <path d="M4.2 2h4.6A1.2 1.2 0 0 1 10 3.2v4.6" />
              </svg>
            ) : (
              <svg viewBox="0 0 12 12"><rect x="2" y="2" width="8" height="8" rx="1.4" /></svg>
            )}
          </button>
          <button className="wctl__b wctl__b--close" aria-label="Close" onClick={async () => (await win()).close()}>
            <svg viewBox="0 0 12 12"><path d="M2.5 2.5l7 7M9.5 2.5l-7 7" /></svg>
          </button>
        </div>
      )}
    </header>
  );
}
