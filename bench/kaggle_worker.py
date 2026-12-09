#!/usr/bin/env python3
"""Ecto Kaggle worker: makes clips for a linked Ecto Studio, with no tunnel.

The app and this worker never connect to each other. Both only make outgoing connections to a relay
(ntfy.sh): the app posts jobs to a private channel, this worker picks them up, runs them on the local
engine (`ecto serve` on 127.0.0.1:7432), and posts progress, previews and the finished clip back.
The channel names come from the link code, which works like a password.

Usage: python3 kaggle_worker.py <link code>
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

RELAY = os.environ.get("ECTO_RELAY", "https://ntfy.sh")
ENGINE = os.environ.get("ECTO_ENGINE", "http://127.0.0.1:7432")
MAX_FILE = 15 * 1024 * 1024  # ntfy.sh attachment limit

CODE = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("ECTO_LINK", "")
if not CODE:
    sys.exit("Usage: kaggle_worker.py <link code>  (Ecto Studio > Settings > Kaggle shows it)")
IN, OUT = f"ecto-{CODE}-in", f"ecto-{CODE}-out"

jobs = {}  # engine job id -> {"app": app id, "step": n, "preview": file, "preview_t": t}
by_app = {}  # app id -> engine job id
lock = threading.Lock()


def say(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def http(url, data=None, method=None, headers=None, timeout=60):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def send(payload):
    """Post a small JSON message to the app."""
    body = json.dumps(payload, separators=(",", ":")).encode()
    for attempt in range(4):
        try:
            http(f"{RELAY}/{OUT}", body, "POST", {"Content-Type": "text/plain"}, timeout=30)
            return True
        except Exception as e:
            time.sleep(1 + attempt * 2)
            last = e
    say(f"Could not reach the relay: {last}")
    return False


def send_file(data: bytes, name: str):
    """Upload a file to the relay; returns its download address (kept for a few hours)."""
    if len(data) > MAX_FILE:
        raise ValueError(f"{name} is {len(data) // (1024 * 1024)} MB; the relay takes files up to 15 MB")
    for attempt in range(3):
        try:
            resp = json.loads(http(f"{RELAY}/{OUT}", data, "PUT", {"Filename": name, "Message": "file"}, timeout=180))
            return resp["attachment"]["url"]
        except Exception as e:
            last = e
            time.sleep(2 + attempt * 3)
    raise RuntimeError(f"upload failed: {last}")


def engine_up():
    try:
        http(f"{ENGINE}/v1/ecto/health", timeout=3)
        return True
    except Exception:
        return False


def engine_file(name: str) -> bytes:
    return http(f"{ENGINE}/v1/video/outputs/{urllib.request.quote(os.path.basename(name))}", timeout=120)


def small_metrics(m):
    m = (m or {}).get("ecto", m) or {}
    q = m.get("quality") or {}
    keep = {k: m.get(k) for k in ("latents_path", "frames", "width", "height", "seed", "gen_s") if m.get(k) is not None}
    keep["quality"] = {"issues": q.get("issues", []), "fixes": q.get("fixes", [])}
    if len(json.dumps(keep)) > 3000:
        keep["quality"] = {"issues": q.get("issues", []), "fixes": []}
    return keep


def on_engine_job(j):
    eid = j.get("id")
    with lock:
        st = jobs.get(eid)
    if not st:
        return
    app = st["app"]
    status = j.get("status")
    # Show every engine message in the cell (from the job's full log file, so nothing is skipped).
    logf = os.path.expanduser(f"~/.ecto/jobs/{eid}.log")
    try:
        with open(logf, encoding="utf-8", errors="replace") as f:
            f.seek(st.get("log_pos", 0))
            for line in f:
                print("   " + line.rstrip()[:240], flush=True)
            st["log_pos"] = f.tell()
    except OSError:
        pass
    if status == "running":
        step, total = j.get("step"), j.get("total_steps")
        if step != st.get("step") or j.get("stage") != st.get("stage"):
            st["step"], st["stage"] = step, j.get("stage")
            send({"t": "progress", "id": app, "stage": j.get("stage"), "step": step, "total": total})
        pv = j.get("preview")
        if pv and (pv != st.get("preview") or step != st.get("preview_step")) and time.time() - st.get("preview_t", 0) > 2.5:
            st["preview"], st["preview_step"], st["preview_t"] = pv, step, time.time()
            try:
                url = send_file(engine_file(pv), f"{app}_preview.jpg")
                send({"t": "preview", "id": app, "url": url, "step": step})
            except Exception as e:
                say(f"Preview skipped: {e}")
    elif status in ("done", "error", "cancelled"):
        with lock:
            jobs.pop(eid, None)
            by_app.pop(app, None)
        if status == "done":
            try:
                say(f"Clip {app} done, sending it to your app...")
                url = send_file(engine_file(j["output"]), f"{app}.mp4")
                metrics = small_metrics(j.get("metrics"))
                lat, lat_url = metrics.get("latents_path"), None
                if lat and os.path.exists(lat):  # keep Sharpen possible after this Kaggle session ends
                    try:
                        with open(lat, "rb") as f:
                            lat_url = send_file(f.read(), f"{app}.latents.pt")
                    except Exception as e:
                        say(f"Draft for Sharpen not sent: {e}")
                send({"t": "done", "id": app, "url": url, "path": j["output"], "latents_url": lat_url, "metrics": metrics})
                say(f"Sent {app}.")
            except Exception as e:
                send({"t": "error", "id": app, "error": str(e)})
                say(f"Could not send {app}: {e}")
        elif status == "error":
            send({"t": "error", "id": app, "error": (j.get("error") or "unknown error")[-600:]})
            say(f"Clip {app} failed: {(j.get('error') or '')[-200:]}")
        else:
            send({"t": "cancelled", "id": app})
            say(f"Clip {app} stopped.")


def watch_engine():
    """Follow the engine's live job events and forward them."""
    while True:
        try:
            with urllib.request.urlopen(f"{ENGINE}/v1/video/events", timeout=600) as r:
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if line.startswith("data:"):
                        try:
                            ev = json.loads(line[5:].strip())
                        except ValueError:
                            continue
                        if ev.get("job"):
                            on_engine_job(ev["job"])
        except Exception:
            time.sleep(2)


def handle(msg):
    t, app = msg.get("t"), msg.get("id")
    if t == "job" and app:
        with lock:
            if app in by_app:
                return  # already running (replayed message)
        req = dict(msg.get("request") or {})
        is_vace = req.get("preset") == "vace"
        req.update(json.loads(os.environ.get("ECTO_WORKER_OVERRIDE", "{}")))  # testing: force small settings
        if is_vace and os.environ.get("ECTO_WORKER_VACE_MODEL"):  # testing: a local VACE model
            req.update({"model": os.environ["ECTO_WORKER_VACE_MODEL"], "preset": "off"})
        req.pop("source_id", None)
        # Edits and Sharpen start from an earlier clip. If that file isn't here (a new Kaggle session), the app
        # attached its own saved copy: download it.
        for field, url in (msg.get("files") or {}).items():
            path = req.get(field)
            if path and os.path.exists(path):
                continue
            try:
                os.makedirs(os.path.expanduser("~/.ecto/inputs"), exist_ok=True)
                ext = ".latents.pt" if field == "decode_latents" else ".mp4"
                dest = os.path.expanduser(f"~/.ecto/inputs/{app}-{field}{ext}")
                with open(dest, "wb") as f:
                    f.write(http(url, timeout=180))
                req[field] = dest
            except Exception as e:
                send({"t": "error", "id": app, "error": f"Could not get the earlier clip from your app: {e}"})
                return
        try:
            job = json.loads(http(f"{ENGINE}/v1/video/jobs", json.dumps(req).encode(), "POST", {"Content-Type": "application/json"}))
        except urllib.error.HTTPError as e:
            send({"t": "error", "id": app, "error": e.read().decode("utf-8", "replace")[:600]})
            return
        except Exception as e:
            send({"t": "error", "id": app, "error": str(e)})
            return
        with lock:
            jobs[job["id"]] = {"app": app}
            by_app[app] = job["id"]
        if req.get("decode_latents"):
            say(f"Sharpen {app}: re-decoding the draft with the full decoder")
            send({"t": "queued", "id": app})
            return
        shape = req.get("size") or (f"{req.get('width')}x{req.get('height')}" if req.get("width") else "default size")
        say(f"New clip {app}: {req.get('prompt', '')[:60]}  [{req.get('preset', 'default')}, {shape}, {req.get('seconds', '?')} s]")
        send({"t": "queued", "id": app})
    elif t == "cancel" and app:
        with lock:
            eid = by_app.get(app)
        if eid:
            try:
                http(f"{ENGINE}/v1/video/jobs/{eid}/cancel", b"", "POST")
            except Exception:
                pass
        else:
            send({"t": "cancelled", "id": app})
    elif t == "ping":
        hello()


def hello():
    try:
        prof = json.loads(http(f"{ENGINE}/v1/ecto/profile", timeout=5))
    except Exception:
        prof = {}
    with lock:
        busy = len(jobs)
    send({"t": "hello", "gpu": prof.get("gpu"), "gpus": prof.get("gpus"), "vram_gb": prof.get("vram_gb"), "busy": busy})


def gpu_line():
    if not os.path.exists("/usr/bin/nvidia-smi") and not any(
        os.path.exists(os.path.join(d, "nvidia-smi")) for d in os.environ.get("PATH", "").split(":")
    ):
        return "no GPU found: turn on a GPU accelerator in the notebook settings"
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        return " | ".join(f"GPU{p[0]} {p[1].strip()}% {int(p[2]) / 1024:.1f} GB" for p in (l.split(",") for l in out.splitlines()))
    except Exception:
        return "(GPU status unavailable right now)"


def heartbeat():
    n = 0
    while True:
        hello()
        with lock:
            busy = bool(jobs)
        if busy and n % 2 == 0:
            say("GPUs: " + gpu_line())
        n += 1
        time.sleep(20)


def listen():
    """Follow the app's job channel. Only messages sent after the worker started count."""
    since = str(int(time.time()) - 5)
    while True:
        try:
            with urllib.request.urlopen(f"{RELAY}/{IN}/json?since={since}", timeout=90) as r:
                for raw in r:
                    try:
                        ev = json.loads(raw)
                    except ValueError:
                        continue
                    if ev.get("event") == "keepalive":
                        continue
                    if ev.get("event") != "message":
                        continue
                    since = ev.get("id", since)
                    try:
                        handle(json.loads(ev.get("message", "{}")))
                    except ValueError:
                        pass
        except Exception:
            time.sleep(2)


def main():
    if not engine_up():
        say("Starting the engine...")
        subprocess.Popen(
            ["ecto", "serve", "--host", "127.0.0.1", "--port", "7432", "--workers", "1"],
            stdout=open(os.path.expanduser("~/ecto_serve.log"), "w"), stderr=subprocess.STDOUT,
        )
        for _ in range(60):
            if engine_up():
                break
            time.sleep(1)
        else:
            sys.exit("The engine did not start. See ~/ecto_serve.log")
    for fn in (watch_engine, heartbeat):
        threading.Thread(target=fn, daemon=True).start()
    say("GPUs: " + gpu_line())
    say("Linked to your Ecto Studio. Make clips in the app; they are made here and sent back.")
    say("Leave this cell running. Stop it with the stop button.")
    listen()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        send({"t": "bye"})
        say("Worker stopped.")
