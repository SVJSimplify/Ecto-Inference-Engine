"""Minimal ntfy-compatible relay for local testing (POST/PUT publish, /json and /sse streams, /file)."""
import json, threading, time, uuid
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
msgs, files, cond = [], {}, threading.Condition()
PORT = 8799
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def cors(self):
        self.send_header("Access-Control-Allow-Origin", "*"); self.send_header("Access-Control-Allow-Headers", "*"); self.send_header("Access-Control-Allow-Methods", "GET,POST,PUT,OPTIONS")
    def do_OPTIONS(self):
        self.send_response(204); self.cors(); self.send_header("Content-Length", "0"); self.end_headers()
    def publish(self, topic, message, att=None):
        m = {"id": uuid.uuid4().hex[:12], "time": int(time.time()), "event": "message", "topic": topic, "message": message}
        if att: m["attachment"] = att
        with cond: msgs.append(m); cond.notify_all()
        return m
    def body(self):
        n = int(self.headers.get("Content-Length", 0)); return self.rfile.read(n)
    def do_POST(self):
        topic = urlparse(self.path).path.strip("/"); m = self.publish(topic, self.body().decode())
        self.reply(json.dumps(m).encode())
    def do_PUT(self):
        topic = urlparse(self.path).path.strip("/"); data = self.body(); name = self.headers.get("Filename", "f")
        key = uuid.uuid4().hex[:8] + "-" + name; files[key] = data
        m = self.publish(topic, self.headers.get("Message", ""), {"name": name, "url": f"http://127.0.0.1:{PORT}/file/{key}", "size": len(data)})
        self.reply(json.dumps(m).encode())
    def reply(self, b, ct="application/json"):
        self.send_response(200); self.cors(); self.send_header("Content-Type", ct); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        u = urlparse(self.path); parts = u.path.strip("/").split("/")
        if parts[0] == "file":
            d = files.get(parts[1]); return self.reply(d, "video/mp4") if d is not None else self.send_error(404)
        topic, kind = parts[0], parts[1] if len(parts) > 1 else "json"
        since = parse_qs(u.query).get("since", ["all"])[0]
        cutoff = 0
        if since.endswith("h"): cutoff = time.time() - 3600 * int(since[:-1])
        elif since.isdigit(): cutoff = int(since)
        self.send_response(200); self.cors()
        self.send_header("Content-Type", "text/event-stream" if kind == "sse" else "application/x-ndjson"); self.send_header("Cache-Control", "no-cache"); self.end_headers()
        sent = 0
        def out(m):
            line = ("data: " + json.dumps(m) + "\n\n") if kind == "sse" else json.dumps(m) + "\n"
            self.wfile.write(line.encode()); self.wfile.flush()
        try:
            while True:
                with cond:
                    new = [m for m in msgs[sent:]]; sent = len(msgs)
                    if not new: cond.wait(15)
                for m in new:
                    if m["topic"] == topic and m["time"] >= cutoff: out(m)
                if not new: out({"event": "keepalive", "id": "k", "time": int(time.time())})
        except Exception:
            return
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
