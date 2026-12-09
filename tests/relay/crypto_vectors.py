"""Crypto vectors shared by the Python relay client and Studio (studio/src/relay.ts). Run: python3 tests/relay/crypto_vectors.py
Writes tests/relay/crypto_vectors.json; tests/relay/crypto_vectors.mjs checks the JS side against it (and back)."""
import base64, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "bench"))
from relay_client import Relay, derive  # noqa: E402

CODE = "Vq3xK9pLm2Tz8RwY4bN6cJhD"
key, ch_in, ch_out = derive(CODE)
r = Relay(CODE, side="app")  # writes "in", like Studio
iv = bytes(range(12))
msg = {"t": "job", "id": "k1", "request": {"prompt": "a lake at dawn"}, "ts": 1}
pt = json.dumps(msg, separators=(",", ":")).encode()
fixed = base64.b64encode(iv + r.gcm.encrypt(iv, pt, ch_in.encode())).decode()
out = {"code": CODE, "key_hex": key.hex(), "in": ch_in, "out": ch_out, "msg": msg,
       "fixed_iv_body": fixed, "py_sealed_out": Relay(CODE).seal({"t": "hello", "gpu": "T4"}, ch_out)}
path = os.path.join(os.path.dirname(__file__), "crypto_vectors.json")
if len(sys.argv) > 1 and sys.argv[1] == "--check-js":  # decrypt what the JS side sealed
    js = json.load(open(os.path.join(os.path.dirname(__file__), "crypto_vectors_js.json")))
    assert Relay(CODE).open(js["js_sealed_in"], ch_in) == {"t": "cancel", "id": "k1", "ts": 5}
    try:
        Relay(CODE).open(js["js_sealed_in"], ch_out); raise SystemExit("FAIL: wrong channel accepted")
    except SystemExit: raise
    except Exception: pass
    print("python ok: opened the JS message, refused it on the wrong channel")
else:
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)
