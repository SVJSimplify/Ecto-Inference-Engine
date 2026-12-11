"""End-to-end check of `ecto serve` video jobs on CPU with a tiny random Wan model (no downloads).

Run after `cargo build`: python tests/serve_api_smoke.py
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import runner_smoke as rs  # noqa: E402

PORT = 7499
BASE = f"http://127.0.0.1:{PORT}"


def call(method, path, body=None):
    req = urllib.request.Request(BASE + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def wait_done(job_id, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        _, body = call("GET", f"/v1/video/jobs/{job_id}")
        job = json.loads(body)
        if job["status"] in ("done", "error", "cancelled"):
            return job
        time.sleep(0.5)
    raise TimeoutError(job_id)


def main():
    checks = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        wan = tmp / "tiny-wan"
        rs.build_wan(wan)
        env = dict(os.environ, ECTO_HOME=str(tmp / "home"), ECTO_VIDEO_RUNNER=str(ROOT / "crates/ecto/src/engine/video_runner.py"),
                   ECTO_PYTHON=sys.executable)
        binary = ROOT / "target" / "debug" / "ecto"
        srv = subprocess.Popen([str(binary), "serve", "--port", str(PORT), "--model", str(wan),
                                "--workers", os.environ.get("ECTO_TEST_WORKERS", "1")], env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for _ in range(120):
                try:
                    if call("GET", "/v1/ecto/health")[0] == 200:
                        break
                except Exception:
                    time.sleep(0.5)
            events = []

            def listen():
                try:
                    with urllib.request.urlopen(BASE + "/v1/video/events", timeout=600) as r:
                        for raw in r:
                            line = raw.decode().strip()
                            if line.startswith("data:"):
                                events.append(json.loads(line[5:]))
                except Exception:
                    pass

            threading.Thread(target=listen, daemon=True).start()
            time.sleep(0.5)
            small = {"width": 32, "height": 32, "frames": 9, "steps": 4, "cache": "off", "prompt_cache": "off"}
            st, body = call("POST", "/v1/video/jobs", {"prompt": "a boat", "seed": 1, **small})
            a = json.loads(body)
            st_bad, _ = call("POST", "/v1/video/jobs", {"seed": 1})
            checks["missing prompt rejected with 400"] = st == 201 and st_bad == 400
            _, body = call("POST", "/v1/video/jobs", {"prompt": "x", "bogus_flag": 1, **small})
            bad = json.loads(body)
            _, body = call("POST", "/v1/video/jobs", {"prompt": "a fox", "seed": 2, **small})
            c = json.loads(body)
            _, body = call("POST", "/v1/video/jobs", {"prompt": "never runs", **small})
            d = json.loads(body)
            st_cancel, _ = call("POST", f"/v1/video/jobs/{d['id']}/cancel")
            ja, jbad, jc, jd = (wait_done(j["id"]) for j in (a, bad, c, d))
            checks["job A done with output + metrics"] = ja["status"] == "done" and Path(ja["output"]).is_file() and ja["metrics"] is not None
            checks["bad job reported as error, server kept going"] = jbad["status"] == "error" and "bogus_flag" in (jbad["error"] or "") and jc["status"] == "done"
            checks["queued job cancelled"] = st_cancel == 200 and jd["status"] == "cancelled"
            st_out, vid = call("GET", f"/v1/video/outputs/{Path(ja['output']).name}")
            st_trav, _ = call("GET", "/v1/video/outputs/..%2F..%2Fetc%2Fpasswd")
            checks["output served as mp4, path traversal refused"] = st_out == 200 and len(vid) > 1000 and st_trav == 404
            st_part, part = 0, b""
            try:
                with urllib.request.urlopen(urllib.request.Request(
                        BASE + f"/v1/video/outputs/{Path(ja['output']).name}", headers={"Range": "bytes=0-99"}), timeout=30) as r:
                    st_part, part = r.status, r.read()
            except urllib.error.HTTPError as e:
                st_part = e.code
            checks["output supports Range requests (seeking)"] = st_part == 206 and len(part) == 100
            st_infer, _ = call("POST", "/v1/ecto/infer", {"model": "x", "prompt": "y"})
            checks["simulated /v1/ecto/infer route removed"] = st_infer == 404
            st_ui, ui = call("GET", "/")
            st_prof, prof = call("GET", "/v1/ecto/profile")
            checks["studio page and profile endpoint served"] = st_ui == 200 and b"Ecto Studio" in ui and st_prof == 200 and json.loads(prof) is not None
            _, body = call("POST", "/v1/video/jobs", {"prompt": "a fox, studio style", "seconds": 0.5,
                                                    **{k: v for k, v in small.items() if k != "frames"}})
            js = wait_done(json.loads(body)["id"])
            checks["studio-style job (--seconds) runs"] = js["status"] == "done" and js["metrics"] is not None
            kinds = {e["kind"] for e in events}
            checks["SSE stream carried queued/progress/done events"] = {"queued", "progress", "done"} <= kinds
            steps = [e["job"].get("step") for e in events if e["job"]["id"] == a["id"] and e["job"].get("step")]
            checks["per-step progress reported"] = len(steps) >= 2
            # running-job cancel: long job, cancel after first step
            _, body = call("POST", "/v1/video/jobs", {"prompt": "long", **{**small, "steps": 200}})
            long_job = json.loads(body)
            for _ in range(400):
                j = json.loads(call("GET", f"/v1/video/jobs/{long_job['id']}")[1])
                if j.get("step"):
                    break
                time.sleep(0.1)
            call("POST", f"/v1/video/jobs/{long_job['id']}/cancel")
            jl = wait_done(long_job["id"])
            checks["running job cancelled mid-generation"] = jl["status"] == "cancelled" and (jl.get("step") or 0) < 200
            _, body = call("GET", "/v1/video/jobs")
            checks["job list newest first"] = json.loads(body)["jobs"][0]["id"] == long_job["id"]
        finally:
            srv.terminate()
            out, _ = srv.communicate(timeout=10)
    failed = [k for k, ok in checks.items() if not ok]
    for k, ok in checks.items():
        print(("PASS  " if ok else "FAIL  ") + k)
    if failed:
        print(out[-3000:])
        raise SystemExit(f"{len(failed)} check(s) failed")
    print("All serve API checks passed.")


if __name__ == "__main__":
    main()
