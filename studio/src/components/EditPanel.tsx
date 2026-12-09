// Work on one video: pick what to change, say how much, get a new version. Every edit starts from the
// version on screen, so its layout and motion carry over.
import { useState } from "react";
import type { Job, JobRequest } from "../engine";
import { Seg } from "./Seg";

type Kind = "look" | "light" | "camera" | "remove" | "add" | "free";

const KINDS: { id: Kind; label: string; hint: string; ideas: string[] }[] = [
  { id: "look", label: "Colours", hint: "Colours, style, mood", ideas: ["warm golden colours", "cool blue tones", "black and white film", "vivid, saturated colours", "soft pastel look", "anime style"] },
  { id: "light", label: "Light & weather", hint: "Time of day, light, weather", ideas: ["at sunset", "at night with city lights", "foggy morning", "heavy rain", "snowing", "dramatic side light"] },
  { id: "camera", label: "Camera", hint: "Angle and movement (a new take of the same scene)", ideas: ["close-up shot", "wide shot", "seen from above, drone shot", "low angle shot", "slow pan to the left", "slow push in"] },
  { id: "remove", label: "Remove", hint: "Take something out", ideas: ["people", "text and logos", "cars", "birds", "the boat"] },
  { id: "add", label: "Add", hint: "Put something in", ideas: ["a small boat on the water", "birds in the sky", "falling leaves", "a person walking", "fireworks"] },
  { id: "free", label: "Anything", hint: "Describe any change", ideas: [] },
];

const AMOUNTS = [
  { value: "small", label: "A little", strength: 0.35 },
  { value: "medium", label: "Some", strength: 0.55 },
  { value: "big", label: "A lot", strength: 0.75 },
] as const;
type Amount = (typeof AMOUNTS)[number]["value"];

/** Build the request for an edit of `job`. */
export function editRequest(job: Job, kind: Kind, text: string, amount: Amount): JobRequest {
  const r = job.request;
  const base: JobRequest = {
    prompt: r.prompt,
    preset: r.preset,
    size: r.size,
    width: r.width,
    height: r.height,
    upscale: r.upscale,
    seconds: r.seconds,
    seed: r.seed,
    negative_prompt: r.negative_prompt,
    preview: true,
    source_id: job.id,
  };
  const strength = AMOUNTS.find((a) => a.value === amount)!.strength;
  const warm = { init_video: job.remote_output ?? job.output ?? undefined, init_strength: strength };
  switch (kind) {
    case "camera":
      // A camera change can't keep the old layout: same scene and seed, new framing.
      return { ...base, prompt: `${r.prompt}, ${text}` };
    case "remove":
      return { ...base, ...warm, init_strength: Math.max(strength, 0.55), negative_prompt: [r.negative_prompt, text].filter(Boolean).join(", ") };
    case "add":
      return { ...base, ...warm, init_strength: Math.max(strength, 0.6), prompt: `${r.prompt}, with ${text}` };
    default:
      return { ...base, ...warm, prompt: `${r.prompt}, ${text}` };
  }
}

export function EditPanel({ job, onEdit }: { job: Job; onEdit: (req: JobRequest, change: string) => void }) {
  const [kind, setKind] = useState<Kind>("look");
  const [text, setText] = useState("");
  const [amount, setAmount] = useState<Amount>("medium");
  const k = KINDS.find((x) => x.id === kind)!;

  const apply = (value = text) => {
    const t = value.trim();
    if (!t) return;
    const label = kind === "remove" ? `remove ${t}` : kind === "add" ? `add ${t}` : t;
    onEdit(editRequest(job, kind, t, amount), label);
    setText("");
  };

  return (
    <div className="edit">
      <div className="edit__kinds" role="tablist" aria-label="What to change">
        {KINDS.map((x) => (
          <button key={x.id} role="tab" aria-selected={kind === x.id} className="chip" onClick={() => setKind(x.id)} title={x.hint}>
            {x.label}
          </button>
        ))}
      </div>
      {k.ideas.length > 0 && (
        <div className="edit__ideas" key={kind}>
          {k.ideas.map((i, n) => (
            <button key={i} className="idea-chip" style={{ ["--i" as string]: n }} onClick={() => apply(i)} title="Make this change now">
              {i}
            </button>
          ))}
        </div>
      )}
      <div className="edit__row">
        <input
          className="input"
          value={text}
          placeholder={kind === "remove" ? "What to take out, e.g. the people" : kind === "add" ? "What to add, e.g. a red kite" : k.hint + "…"}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && apply()}
        />
        {kind !== "camera" && (
          <Seg label="How much to change" value={amount} options={AMOUNTS.map((a) => ({ value: a.value, label: a.label }))} onChange={setAmount} />
        )}
        <button className="btn btn--accent" disabled={!text.trim()} onClick={() => apply()}>
          Make new version
        </button>
      </div>
      {kind === "camera" && <p className="note note--muted">Camera changes make a new take of the same scene: details can differ.</p>}
    </div>
  );
}
