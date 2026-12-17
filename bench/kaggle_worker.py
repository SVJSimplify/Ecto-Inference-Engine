#!/usr/bin/env python3
"""Ecto Kaggle worker: makes clips for a linked Ecto Studio.

Studio and this worker never connect to each other. Both talk to the Ecto relay over HTTPS, on two private,
end-to-end encrypted channels derived from the link code (see relay_client.py). Studio posts jobs; this worker
runs them on the local engine (`ecto serve`, 127.0.0.1:7432) and posts progress, previews and the clip back.

Both sides check in every 15 s, so each knows when the other is gone. When Studio disconnects (switches to
"This computer", unlinks or closes), this worker stops the clips it was making for it.

Usage: python3 kaggle_worker.py [link code]   (or ECTO_LINK=..., or a Kaggle Secret named ECTO_LINK)
"""
import json
import os
import queue
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from relay_client import Relay, RelayError  # noqa: E402

ENGINE = os.environ.get("ECTO_ENGINE", "http://127.0.0.1:7432")
BEAT_S = 15  # check-in interval (both sides)
# Studio counts as gone after this much silence. Longer than Studio's 45 s for Kaggle: a minimised or background
# app may only get to check in once a minute (browsers throttle timers), and a slow check-in must not stop clips.
# Closing, unlinking or switching sends "bye", which stops them at once.
GONE_S = 150
POLL_S = 1.0
STALE_S = 600  # jobs that sat on the relay longer than this (relay or worker was down) are skipped


def link_code() -> str:
    code = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("ECTO_LINK", "")
    if not code:
        try:  # Kaggle Secrets keep the code out of the notebook (safe to share or publish)
            from kaggle_secrets import UserSecretsClient

            code = UserSecretsClient().get_secret("ECTO_LINK")
        except Exception:
            code = ""
    if not code:
        sys.exit("No link code. In Ecto Studio open Settings > Kaggle, then run the cell it shows "
                 "(or add a Kaggle Secret named ECTO_LINK).")
    return code.strip()


try:
    relay = Relay(link_code(), side="worker")
except RelayError as e:
    sys.exit(f"That link code doesn't look right ({e}). Copy the cell again from Studio > Settings > Kaggle.")
SESSION = secrets.token_hex(4)  # tells Studio when this worker restarted
jobs = {}  # engine job id -> state for the app job
by_app = {}  # app job id -> engine job id
active = set()  # app job ids this worker owns (received, running or sending back)
cancelled = set()  # app job ids stopped before they reached the engine
todo = queue.Queue()  # app jobs, started one by one in the order Studio sent them
lock = threading.Lock()
app_seen = {"t": 0.0, "online": None}


def say(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def send(payload):
    try:
        relay.send(payload)
    except RelayError as e:
        say(f"Relay: {e}")


def http(url, data=None, method=None, headers=None, timeout=60):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def engine_up():
    try:
        http(f"{ENGINE}/v1/ecto/health", timeout=3)
        return True
    except Exception:
        return False


def engine_file(name: str) -> bytes:
    return http(f"{ENGINE}/v1/video/outputs/{urllib.request.quote(os.path.basename(name))}", timeout=120)


def gpu_line():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        if not out:
            return "no GPU found: turn on a GPU accelerator in the notebook settings"
        return " | ".join(f"GPU{p[0]} {p[1].strip()}% {int(p[2]) / 1024:.1f} GB" for p in (l.split(",") for l in out.splitlines()))
    except FileNotFoundError:
        return "no GPU found: turn on a GPU accelerator in the notebook settings"
    except Exception:
        return "(GPU status unavailable right now)"


def small_metrics(m):
    m = (m or {}).get("ecto", m) or {}
    q = m.get("quality") or {}
    keep = {k: m.get(k) for k in ("latents_path", "frames", "width", "height", "seed", "fps") if m.get(k) is not None}
    keep["quality"] = {"issues": q.get("issues", []), "fixes": q.get("fixes", [])}
    if len(json.dumps(keep)) > 6000:
        keep["quality"] = {"issues": q.get("issues", []), "fixes": []}
    return keep


def print_engine_log(eid, st):
    """Every engine line for this job, from its full log file."""
    try:
        with open(os.path.expanduser(f"~/.ecto/jobs/{eid}.log"), encoding="utf-8", errors="replace") as f:
            f.seek(st.get("log_pos", 0))
            for line in f:
                print("   " + line.rstrip()[:240], flush=True)
            st["log_pos"] = f.tell()
    except OSError:
        pass


def on_engine_job(j):
    eid = j.get("id")
    with lock:
        st = jobs.get(eid)
    if not st:
        return
    app = st["app"]
    print_engine_log(eid, st)
    status = j.get("status")
    now = time.time()
    if status == "running":
        step, total, stage = j.get("step"), j.get("total_steps"), j.get("stage")
        changed = (step, stage) != (st.get("step"), st.get("stage"))
        if changed and (now - st.get("progress_t", 0) > 1.2 or stage != st.get("stage")):
            st["step"], st["stage"], st["progress_t"] = step, stage, now
            send({"t": "progress", "id": app, "stage": stage, "step": step, "total": total})
        pv = j.get("preview")
        if pv and step != st.get("preview_step") and now - st.get("preview_t", 0) > 3:
            st["preview_step"], st["preview_t"] = step, now
            try:
                send({"t": "preview", "id": app, "file": relay.put_file(engine_file(pv)), "step": step})
            except Exception as e:
                say(f"Preview skipped: {e}")
    elif status in ("done", "error", "cancelled"):
        with lock:
            if jobs.pop(eid, None) is None:
                return  # already handled (the event stream and the check-up both saw it)
            by_app.pop(app, None)
        # Sending a clip can take minutes: do it beside the event stream, not in it.
        threading.Thread(target=finish_job, args=(app, status, j), daemon=True).start()


def finish_job(app, status, j):
    try:
        _finish_job(app, status, j)
    finally:
        with lock:
            active.discard(app)


def _finish_job(app, status, j):
    if status == "done":
        try:
            say(f"Clip {app} done, sending it to your app...")
            clip = relay.put_file(engine_file(j["output"]))
            metrics = small_metrics(j.get("metrics"))
            lat, lat_file = metrics.get("latents_path"), None
            if lat and os.path.exists(lat):  # keeps Sharpen possible after this Kaggle session ends
                try:
                    with open(lat, "rb") as f:
                        lat_file = relay.put_file(f.read())
                except Exception as e:
                    say(f"Draft for Sharpen not sent: {e}")
            send({"t": "done", "id": app, "file": clip, "path": j["output"], "latents_file": lat_file, "metrics": metrics})
            say(f"Sent {app}.")
        except Exception as e:
            send({"t": "error", "id": app, "error": f"Could not send the clip ({e}). It is saved on Kaggle at {j.get('output')}."})
            say(f"Could not send {app}: {e}")
    elif status == "error":
        send({"t": "error", "id": app, "error": (j.get("error") or "unknown error")[-800:]})
        say(f"Clip {app} failed: {(j.get('error') or '')[-200:]}")
    else:
        send({"t": "cancelled", "id": app})
        say(f"Clip {app} stopped.")


def check_engine_jobs():
    """Catch finished jobs whose event was missed while the event stream reconnected."""
    with lock:
        ids = list(jobs)
    for eid in ids:
        try:
            j = json.loads(http(f"{ENGINE}/v1/video/jobs/{eid}", timeout=10))
        except Exception:
            continue
        if j.get("status") in ("done", "error", "cancelled"):
            on_engine_job(j)


def watch_engine():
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


def cancel_engine_job(eid):
    try:
        http(f"{ENGINE}/v1/video/jobs/{eid}/cancel", b"", "POST")
    except Exception:
        pass


def cancel_app_job(app):
    with lock:
        eid = by_app.get(app)
        if not eid:
            cancelled.add(app)  # not on the engine yet: start_job drops it
            mine = app in active
    if eid:
        cancel_engine_job(eid)
    elif not mine:
        send({"t": "cancelled", "id": app})


def job_runner():
    while True:
        msg = todo.get()
        try:
            start_job(msg)
        except Exception as e:  # never let one bad job stop the worker
            send({"t": "error", "id": msg.get("id"), "error": f"Worker error: {e}"})
        finally:
            with lock:
                if msg.get("id") not in by_app:
                    active.discard(msg.get("id"))


def start_job(msg):
    app = msg.get("id")
    with lock:
        if app in by_app:
            return
        if app in cancelled:
            cancelled.discard(app)
            send({"t": "cancelled", "id": app})
            return
    req = dict(msg.get("request") or {})
    req.pop("source_id", None)
    is_vace = req.get("preset") == "vace"
    req.update(json.loads(os.environ.get("ECTO_WORKER_OVERRIDE", "{}")))  # testing: force small settings
    if is_vace and os.environ.get("ECTO_WORKER_VACE_MODEL"):  # testing: a local VACE model
        req.update({"model": os.environ["ECTO_WORKER_VACE_MODEL"], "preset": "off"})
    # Edits start from an earlier clip; if it isn't on this machine (a new session), get the app's copy.
    # Clips to join come as "stitch.N" (the Nth of stitch_videos); a picture for image-to-video as "image".
    stitch = list(req.get("stitch_videos") or []) if isinstance(req.get("stitch_videos"), list) else None
    for field, path in (msg.get("files") or {}).items():
        idx = int(field.split(".", 1)[1]) if field.startswith("stitch.") and field[7:].isdigit() else None
        if idx is not None and (stitch is None or idx >= len(stitch)):
            continue
        have = stitch[idx] if idx is not None else req.get(field)
        if have and os.path.exists(str(have)):
            continue
        try:
            os.makedirs(os.path.expanduser("~/.ecto/inputs"), exist_ok=True)
            ext = {"decode_latents": ".latents.pt", "image": ".img"}.get(field, ".mp4")
            dest = os.path.expanduser(f"~/.ecto/inputs/{app}-{field}{ext}")
            with open(dest, "wb") as f:
                f.write(relay.get_file(path))
            if idx is not None:
                stitch[idx] = dest
                req["stitch_videos"] = stitch
            else:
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
        stop = app in cancelled
        cancelled.discard(app)
    if stop:  # Studio stopped it while it was being set up
        cancel_engine_job(job["id"])
        return
    if req.get("decode_latents"):
        say(f"Sharpen {app}")
    elif req.get("trim_video"):
        say(f"Trim {app}")
    elif req.get("stitch_videos"):
        say(f"Join {len(req['stitch_videos'])} clips {app}")
    elif req.get("post_video"):
        say(f"Finish {app} as {req.get('export_format', 'mp4')}")
    else:
        shape = req.get("size") or (f"{req.get('width')}x{req.get('height')}" if req.get("width") else "default size")
        say(f"New clip {app}: {str(req.get('prompt', ''))[:60]}  [{req.get('preset', 'default')}, {shape}, {req.get('seconds', '?')} s]")
    send({"t": "queued", "id": app})


def app_alive(now=None):
    app_seen["t"] = now or time.time()
    if app_seen["online"] is not True:
        app_seen["online"] = True
        say("Studio connected.")


def app_gone(reason):
    if app_seen["online"] is False:
        return
    app_seen["online"] = False
    say(f"Studio {reason}.")
    with lock:
        running = list(active)
    for app in running:  # nobody is waiting for these any more
        say(f"Stopping clip {app}.")
        cancel_app_job(app)


def parse_at(at):
    """Relay (server) time of a message, as a unix time; None if unknown."""
    try:
        from datetime import datetime

        s = str(at).replace("Z", "+00:00")
        if "." in s:  # Python 3.10 wants exactly 6 fraction digits
            head, rest = s.split(".", 1)
            i = next((k for k, c in enumerate(rest) if not c.isdigit()), len(rest))
            s = f"{head}.{rest[:i][:6].ljust(6, '0')}{rest[i:]}"
        return datetime.fromisoformat(s).timestamp()
    except Exception:
        return None


def run_pull(app_id, source, accept_licence):
    """Downloads a model onto this Kaggle machine through the engine, reporting progress to Studio."""
    def report(state, p=None, error=""):
        p = p or {}
        send({"t": "pull", "id": app_id, "source": source, "state": state, "error": error,
              "done": p.get("done_bytes", 0), "total": p.get("total_bytes", 0), "file": p.get("file", "")})

    body = json.dumps({"source": source, "accept_licence": bool(accept_licence)}).encode()
    try:
        started = json.loads(http(f"{ENGINE}/v1/ecto/models/pull", data=body, method="POST",
                                  headers={"Content-Type": "application/json"}, timeout=60))
    except urllib.error.HTTPError as e:
        try:
            err = json.loads(e.read()).get("error") or str(e)
        except Exception:
            err = str(e)
        report("error", error=err[:600])
        return
    except Exception as e:
        report("error", error=f"Could not start the download: {e}")
        return
    eng_id = started.get("id")
    say(f"Downloading {source}")
    last = 0.0
    while True:
        time.sleep(3)
        try:
            pulls = json.loads(http(f"{ENGINE}/v1/ecto/models/pulls", timeout=10)).get("pulls", [])
        except Exception:
            continue
        p = next((x for x in pulls if x.get("id") == eng_id), None)
        if not p:
            report("error", error="The engine lost this download (it restarted). Try again.")
            return
        if p.get("state") != "running":
            say(f"Download of {source}: {p.get('state')} {p.get('error') or ''}")
            report(p.get("state"), p, p.get("error") or "")
            return
        if time.time() - last >= 6:
            last = time.time()
            report("running", p)


def handle(msg, at=None):
    if not isinstance(msg, dict):
        return
    t = msg.get("t")
    # Jobs that waited on the relay over 10 minutes (the relay or this worker was down) are stale. Uses the
    # relay's clock, not the sender's: a computer with a wrong clock must not lose its clips.
    sent = parse_at(at)
    if t == "job" and sent and time.time() - sent > STALE_S:
        send({"t": "error", "id": msg.get("id"), "error": "Kaggle got this request too late (over 10 minutes). Try again."})
        return
    if t == "bye":
        app_gone("disconnected")
        return
    app_alive()
    if t == "job" and msg.get("id"):
        with lock:
            if msg["id"] in active:
                return
            active.add(msg["id"])
        todo.put(msg)
    elif t == "pull" and msg.get("id") and isinstance(msg.get("source"), str):
        threading.Thread(target=run_pull, args=(msg["id"], msg["source"][:500], msg.get("accept_licence")),
                         daemon=True).start()
    elif t == "cancel" and msg.get("id"):
        cancel_app_job(msg["id"])
    elif t == "ping":
        hello()


# What this worker can do (see studio/src/logic/workerCaps.ts). Older workers send neither field.
PROTOCOL = 2
FEATURES = ["regions", "stitch", "post", "long"]


def _rev():
    try:
        repo = os.path.join(os.path.expanduser("~"), ".ecto", "repo")
        return subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip()[:12]
    except Exception:
        return ""


REV = _rev()


def hello():
    try:
        prof = json.loads(http(f"{ENGINE}/v1/ecto/profile", timeout=5))
    except Exception:
        prof = {}
    with lock:
        mine = sorted(active)[:100]
    # "jobs" lets Studio spot clips this worker no longer has (it restarted mid-clip).
    send({"t": "hello", "session": SESSION, "gpu": prof.get("gpu"), "gpus": prof.get("gpus"),
          "vram_gb": prof.get("vram_gb"), "busy": len(mine), "jobs": mine,
          "protocol": PROTOCOL, "features": FEATURES, "rev": REV})


def heartbeat():
    n = 0
    while True:
        hello()
        if app_seen["online"] and time.time() - app_seen["t"] > GONE_S:
            app_gone("went quiet (closed, asleep or offline)")
        check_engine_jobs()
        with lock:
            busy = bool(jobs)
        if busy and n % 3 == 0:
            say("GPUs: " + gpu_line())
        n += 1
        time.sleep(BEAT_S)


def listen():
    while True:  # only what Studio sends from now on
        try:
            after = relay.head()
            break
        except (RelayError, OSError) as e:
            say(f"Relay unreachable ({e}); retrying...")
            time.sleep(5)
    errors = 0
    while True:
        try:
            for mid, msg, at in relay.poll(after):
                after = max(after, mid)
                if msg is not None:
                    handle(msg, at)
            errors = 0
        except (RelayError, OSError) as e:
            errors += 1
            if errors in (3, 30):
                say(f"Relay unreachable ({e}); retrying...")
            time.sleep(min(10, errors))
            continue
        time.sleep(POLL_S)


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
    say("GPUs: " + gpu_line())
    for fn in (watch_engine, heartbeat, job_runner):
        threading.Thread(target=fn, daemon=True).start()
    say("Ready. Waiting for Ecto Studio (make clips in the app; they are made here and sent back).")
    say("Leave this cell running. Stop it with the stop button.")
    listen()


def stop_all():
    with lock:
        ids = list(jobs)
    for eid in ids:  # nobody will receive these any more
        cancel_engine_job(eid)


def _term(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _term)  # Kaggle stopping the session, or pkill
    try:
        main()
    except KeyboardInterrupt:
        stop_all()
        send({"t": "bye"})
        say("Worker stopped. Studio has been told.")
