import { useLayoutEffect, useRef, useState } from "react";

/** Segmented control with a pill that slides to the chosen option. */
export function Seg<T extends string | number>({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: T;
  options: { value: T; label: string; title?: string }[];
  onChange: (v: T) => void;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [pill, setPill] = useState<{ x: number; w: number } | null>(null);

  useLayoutEffect(() => {
    const el = box.current?.querySelector<HTMLButtonElement>('[aria-checked="true"]');
    if (el) setPill({ x: el.offsetLeft, w: el.offsetWidth });
    const ro = new ResizeObserver(() => {
      const cur = box.current?.querySelector<HTMLButtonElement>('[aria-checked="true"]');
      if (cur) setPill({ x: cur.offsetLeft, w: cur.offsetWidth });
    });
    if (box.current) ro.observe(box.current);
    return () => ro.disconnect();
  }, [value, options.length]);

  return (
    <div className="seg" role="radiogroup" aria-label={label} ref={box}>
      {pill && <span className="seg__pill" style={{ transform: `translateX(${pill.x - 3}px)`, width: pill.w }} aria-hidden="true" />}
      {options.map((o) => (
        <button key={String(o.value)} role="radio" title={o.title} aria-checked={value === o.value} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}
