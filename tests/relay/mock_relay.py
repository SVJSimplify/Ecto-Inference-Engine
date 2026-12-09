"""Local stand-in for the Ecto relay (Supabase): the three RPCs and the clips bucket. For tests only."""
import json, sys, threading, time
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8798
state = {"down": False}  # POST /__down and /__up simulate a relay outage
msgs, files, lock = [], {}, threading.Lock()
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def cors(self):
        self.send_header("Access-Control-Allow-Origin", "*"); self.send_header("Access-Control-Allow-Headers", "*"); self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
    def do_OPTIONS(self):
        self.send_response(204); self.cors(); self.send_header("Content-Length", "0"); self.end_headers()
    def reply(self, code, b, ct="application/json"):
        self.send_response(code); self.cors(); self.send_header("Content-Type", ct); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def body(self):
        return self.rfile.read(int(self.headers.get("Content-Length", 0)))
    def do_POST(self):
        p = urlparse(self.path).path
        if p in ("/__down", "/__up"):
            self.body(); state["down"] = p == "/__down"; return self.reply(200, b"{}")
        if state["down"]:
            self.body(); return self.reply(503, b'{"message":"relay down"}')
        if p.startswith("/rest/v1/rpc/"):
            a = json.loads(self.body() or b"{}"); fn = p.rsplit("/", 1)[1]; ch = a.get("p_channel", "")
            if len(ch) != 64: return self.reply(400, b'{"message":"bad channel"}')
            with lock:
                if fn == "relay_send":
                    if len(a["p_body"]) > 12000: return self.reply(400, b'{"message":"message too large"}')
                    msgs.append({"id": len(msgs) + 1, "channel": ch, "body": a["p_body"], "at": datetime.now(timezone.utc).isoformat()}); return self.reply(200, str(len(msgs)).encode())
                if fn == "relay_poll":
                    rows = [{"id": m["id"], "body": m["body"], "at": m["at"]} for m in msgs if m["channel"] == ch and m["id"] > (a.get("p_after") or 0)][:200]
                    return self.reply(200, json.dumps(rows).encode())
                if fn == "relay_head":
                    return self.reply(200, str(max([m["id"] for m in msgs if m["channel"] == ch] or [0])).encode())
            return self.reply(404, b"{}")
        if p.startswith("/storage/v1/object/clips/"):
            files[p[len("/storage/v1/object/clips/"):]] = self.body(); return self.reply(200, b'{"Key":"ok"}')
        self.reply(404, b"{}")
    def do_GET(self):
        p = urlparse(self.path).path
        if state["down"]:
            return self.reply(503, b'{"message":"relay down"}')
        if p.startswith("/storage/v1/object/public/clips/"):
            d = files.get(p[len("/storage/v1/object/public/clips/"):])
            return self.reply(200, d, "application/octet-stream") if d is not None else self.reply(404, b"{}")
        self.reply(404, b"{}")
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
