"""Blind A/B test page for "can viewers tell Ecto from the original?".

Build a self-contained page (videos embedded) and send it to testers:
    python bench/ab_test.py build --ref overnight/A/ref_plain_fp16vae.mp4 \
        --cand overnight/A/defaults_1gpu.mp4 --cand overnight/A/defaults_2gpu.mp4 --out ab_test.html

Each tester opens ab_test.html in a browser, votes on every pair (left/right order is random per tester and
names are hidden), then copies the result code shown at the end and sends it back.

Tally the codes (one per line in a text file):
    python bench/ab_test.py tally codes.txt
"""
import argparse
import base64
import json
import math
from pathlib import Path

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Video A/B test</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#111;color:#eee;text-align:center}
h1{font-size:20px;margin:16px} .row{display:flex;gap:12px;justify-content:center;flex-wrap:wrap;padding:0 12px}
video{width:min(46vw,640px);border-radius:8px;background:#000} .lab{font-size:28px;font-weight:700;margin:6px}
button{font-size:18px;padding:12px 22px;margin:10px;border-radius:8px;border:0;cursor:pointer}
.b{background:#2d6cdf;color:#fff} .t{background:#555;color:#fff} #code{width:90%;height:80px;font-size:13px}
</style></head><body>
<h1 id="h">Which video looks better? (videos loop; take your time)</h1>
<div id="q">
 <div class="row"><div><div class="lab">A</div><video id="va" autoplay loop muted playsinline></video></div>
 <div><div class="lab">B</div><video id="vb" autoplay loop muted playsinline></video></div></div>
 <button class="b" onclick="vote('A')">A looks better</button>
 <button class="t" onclick="vote('=')">Can't tell</button>
 <button class="b" onclick="vote('B')">B looks better</button>
</div>
<div id="done" style="display:none"><h1>Thank you! Copy this code and send it back:</h1>
<textarea id="code" readonly></textarea><br><button class="b" onclick="navigator.clipboard.writeText(document.getElementById('code').value)">Copy</button></div>
<script>
const REF = "__REF__";
const PAIRS = __PAIRS__;
const order = PAIRS.map((_, i) => i).sort(() => Math.random() - 0.5);
let k = 0, flip = false; const votes = [];
function show() {
  if (k >= order.length) { finish(); return; }
  const p = PAIRS[order[k]]; flip = Math.random() < 0.5;
  document.getElementById("va").src = flip ? p.data : REF;
  document.getElementById("vb").src = flip ? REF : p.data;
  document.getElementById("h").textContent = `Pair ${k + 1} of ${order.length}: which video looks better?`;
}
function vote(v) {
  const p = PAIRS[order[k]];
  // record what the viewer preferred: "cand", "ref" or "tie"
  let pick = "tie";
  if (v !== "=") pick = ((v === "A") === flip) ? "cand" : "ref";
  votes.push([p.name, pick]); k++; show();
}
function finish() {
  document.getElementById("q").style.display = "none";
  document.getElementById("done").style.display = "block";
  document.getElementById("code").value = btoa(JSON.stringify(votes));
}
show();
</script></body></html>"""


def data_uri(path):
    return "data:video/mp4;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def build(args):
    pairs = [{"name": Path(c).stem, "data": data_uri(c)} for c in args.cand]
    html = PAGE.replace("__REF__", data_uri(args.ref)).replace("__PAIRS__", json.dumps(pairs))
    Path(args.out).write_text(html)
    print(f"Wrote {args.out} ({Path(args.out).stat().st_size / 1e6:.1f} MB, {len(pairs)} pairs). Send it to testers.")


def binom_two_sided(k, n):
    """P-value that k of n non-tie votes for one side happens by chance (p=0.5)."""
    if n == 0:
        return 1.0
    pk = [math.comb(n, i) / 2**n for i in range(n + 1)]
    return min(1.0, sum(p for p in pk if p <= pk[k] + 1e-12))


def tally(args):
    counts = {}
    for line in Path(args.codes).read_text().split():
        try:
            votes = json.loads(base64.b64decode(line.strip()).decode())
        except Exception:
            print(f"skipping unreadable code: {line[:20]}...")
            continue
        for name, pick in votes:
            counts.setdefault(name, {"ref": 0, "cand": 0, "tie": 0})[pick] += 1
    print("| candidate | prefers original | prefers candidate | can't tell | p (difference by chance) |")
    print("|---|---|---|---|---|")
    for name, c in counts.items():
        n = c["ref"] + c["cand"]
        print(f"| {name} | {c['ref']} | {c['cand']} | {c['tie']} | {binom_two_sided(c['ref'], n):.2f} |")
    print("\np > 0.05 means viewers could not reliably tell the candidate from the original.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--ref", required=True)
    b.add_argument("--cand", action="append", required=True)
    b.add_argument("--out", default="ab_test.html")
    t = sub.add_parser("tally")
    t.add_argument("codes")
    args = p.parse_args()
    build(args) if args.cmd == "build" else tally(args)


if __name__ == "__main__":
    main()
