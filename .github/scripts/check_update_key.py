"""Stop a release whose update signing key doesn't match the public key built into Ecto Studio.

Installed copies only accept updates signed by the key whose public half is in tauri.conf.json
(plugins.updater.pubkey). Releasing with any other key would leave every user on that version for good, so
the release job signs a test file with the secret key and checks it here first.

usage: check_update_key.py <tauri.conf.json> <file> <file.sig>
"""
import base64, hashlib, json, sys

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


def minisign_lines(blob: str) -> list[str]:
    text = blob.strip()
    if not text.startswith("untrusted comment:"):  # Tauri stores keys and signatures base64-wrapped
        text = base64.b64decode(text).decode()
    return [l for l in text.splitlines() if l.strip()]


def main(conf_path: str, file_path: str, sig_path: str) -> int:
    pub = base64.b64decode(minisign_lines(json.load(open(conf_path))["plugins"]["updater"]["pubkey"])[1])
    sig = base64.b64decode(minisign_lines(open(sig_path).read())[1])
    if len(pub) != 42 or len(sig) != 74:
        print("::error::Malformed update public key or signature.")
        return 1
    pub_id, sig_alg, sig_id = pub[2:10], sig[:2], sig[2:10]
    if pub_id != sig_id:
        print(f"::error::The signing key (id {sig_id[::-1].hex().upper()}) is not the key built into the app "
              f"(id {pub_id[::-1].hex().upper()}). Put the matching public key in studio/src-tauri/tauri.conf.json "
              "> plugins.updater.pubkey, or the matching private key in the TAURI_SIGNING_PRIVATE_KEY secret.")
        return 1
    data = open(file_path, "rb").read()
    msg = hashlib.blake2b(data, digest_size=64).digest() if sig_alg == b"ED" else data
    try:
        Ed25519PublicKey.from_public_bytes(pub[10:]).verify(sig[10:], msg)
    except InvalidSignature:
        print("::error::The update signature does not verify with the app's public key.")
        return 1
    print(f"Update signing key matches the app (key id {pub_id[::-1].hex().upper()}).")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
