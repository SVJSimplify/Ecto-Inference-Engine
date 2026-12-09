"""Ecto relay client (Python side, used by the Kaggle worker).

Studio and the worker never connect to each other: both talk to the Ecto relay (a Supabase project) over HTTPS.
Everything is end-to-end encrypted with a key derived from the link code, so the relay only ever stores
ciphertext, and only for 24 hours.

  key       = HKDF-SHA256(code, salt="ecto-relay-v1", info="key")               (AES-256-GCM)
  channel   = SHA-256("ecto-relay-v1|<in|out>|" + code), hex                     ("in" = app -> worker)
  message   = base64( iv(12) || AES-GCM(json, aad=channel) )
  file      = iv(12) || AES-GCM(bytes, aad="file:" + path), stored at clips/<channel>/<random>.bin

The JavaScript side (studio/src/relay.ts) implements the same format; tests/relay/crypto_vectors.* keep them equal.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import time
import urllib.error
import urllib.request

RELAY_URL = os.environ.get("ECTO_RELAY_URL", "https://dpfimpcrnazqaudwsbdj.supabase.co")
RELAY_KEY = os.environ.get("ECTO_RELAY_KEY", "sb_publishable_4jQV2pr6uzxSfgFHX5BfRw_pVAnOGCZ")
VERSION = "ecto-relay-v1"
MAX_FILE = 50 * 1024 * 1024  # Supabase free plan: 50 MB per file


def _aesgcm():
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError:  # very old images: install once
        import subprocess
        import sys

        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "cryptography"], check=True)
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    return AESGCM


def derive(code: str):
    """(key bytes, in-channel, out-channel) for a link code."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    key = HKDF(algorithm=hashes.SHA256(), length=32, salt=VERSION.encode(), info=b"key").derive(code.encode())
    ch = lambda d: hashlib.sha256(f"{VERSION}|{d}|{code}".encode()).hexdigest()
    return key, ch("in"), ch("out")


class RelayError(RuntimeError):
    pass


class Relay:
    def __init__(self, code: str, side: str = "worker"):
        if len(code) < 16:
            raise RelayError("link code is too short")
        self.key, ch_in, ch_out = derive(code)
        # The worker reads "in" and writes "out"; the app does the opposite.
        self.read_ch, self.write_ch = (ch_in, ch_out) if side == "worker" else (ch_out, ch_in)
        self.gcm = _aesgcm()(self.key)

    # ---------------------------------------------------------------- encryption
    def seal(self, obj, channel: str) -> str:
        iv = secrets.token_bytes(12)
        ct = self.gcm.encrypt(iv, json.dumps(obj, separators=(",", ":")).encode(), channel.encode())
        return base64.b64encode(iv + ct).decode()

    def open(self, body: str, channel: str):
        raw = base64.b64decode(body)
        return json.loads(self.gcm.decrypt(raw[:12], raw[12:], channel.encode()))

    # ---------------------------------------------------------------- HTTP
    def _call(self, url: str, data: bytes | None = None, method: str = "POST", headers=None, timeout=30):
        h = {"apikey": RELAY_KEY, "Authorization": f"Bearer {RELAY_KEY}" if RELAY_KEY.startswith("ey") else ""}
        h = {k: v for k, v in h.items() if v}
        h.update(headers or {})
        req = urllib.request.Request(url, data=data, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            raise RelayError(f"relay {e.code}: {detail}") from None

    def _rpc(self, name: str, args: dict, timeout=30):
        out = self._call(f"{RELAY_URL}/rest/v1/rpc/{name}", json.dumps(args).encode(), "POST",
                         {"Content-Type": "application/json"}, timeout)
        return json.loads(out) if out else None

    # ---------------------------------------------------------------- messages
    def send(self, obj) -> int:
        obj = dict(obj, ts=int(time.time() * 1000))
        body = self.seal(obj, self.write_ch)
        last = None
        for attempt in range(4):
            try:
                return int(self._rpc("relay_send", {"p_channel": self.write_ch, "p_body": body}))
            except (RelayError, OSError) as e:
                last = e
                time.sleep(1 + attempt * 2)
        raise RelayError(f"could not send: {last}")

    def head(self) -> int:
        return int(self._rpc("relay_head", {"p_channel": self.read_ch}) or 0)

    def poll(self, after: int):
        """New messages after id `after`: list of (id, obj, relay time). Undecryptable ones come as obj None."""
        rows = self._rpc("relay_poll", {"p_channel": self.read_ch, "p_after": after}, timeout=20) or []
        out = []
        for row in rows:
            try:
                out.append((int(row["id"]), self.open(row["body"], self.read_ch), row.get("at")))
            except Exception:
                out.append((int(row["id"]), None, row.get("at")))  # not ours (wrong key or tampered): ignore
        return out

    # ---------------------------------------------------------------- files
    def put_file(self, data: bytes) -> str:
        if len(data) > MAX_FILE:
            raise RelayError(f"file is {len(data) // (1024 * 1024)} MB; the relay takes up to 50 MB")
        path = f"{self.write_ch}/{secrets.token_urlsafe(18)}.bin"
        iv = secrets.token_bytes(12)
        blob = iv + self.gcm.encrypt(iv, data, f"file:{path}".encode())
        last = None
        for attempt in range(3):
            try:
                self._call(f"{RELAY_URL}/storage/v1/object/clips/{path}", blob, "POST",
                           {"Content-Type": "application/octet-stream"}, timeout=300)
                return path
            except (RelayError, OSError) as e:
                last = e
                time.sleep(2 + attempt * 3)
        raise RelayError(f"upload failed: {last}")

    def get_file(self, path: str) -> bytes:
        if not re.fullmatch(r"[0-9a-f]{64}/[A-Za-z0-9_-]{16,80}\.bin", path or ""):
            raise RelayError("bad file path")
        blob = self._call(f"{RELAY_URL}/storage/v1/object/public/clips/{path}", None, "GET", timeout=300)
        return self.gcm.decrypt(blob[:12], blob[12:], f"file:{path}".encode())
