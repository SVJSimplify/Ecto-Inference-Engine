// Checks studio/src/relay.ts against tests/relay/crypto_vectors.json (made by crypto_vectors.py).
// Run: python3 tests/relay/crypto_vectors.py && node tests/relay/crypto_vectors.mjs && python3 tests/relay/crypto_vectors.py --check-js
import { rolldown } from "../../studio/node_modules/rolldown/dist/index.mjs";
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
const here = fileURLToPath(new URL(".", import.meta.url));
const out = "/tmp/ecto_relay_bundle.mjs";
const bundle = await rolldown({ input: here + "../../studio/src/relay.ts", platform: "node", logLevel: "silent" });
await bundle.write({ file: out, format: "esm" });
const { deriveLink, seal, openMsg } = await import(out + "?" + Date.now());
const v = JSON.parse(readFileSync(here + "crypto_vectors.json", "utf8"));
const assert = (c, m) => { if (!c) { console.error("FAIL:", m); process.exit(1); } };
const link = await deriveLink(v.code);
assert(link.inCh === v.in && link.outCh === v.out, "channels differ");
assert(JSON.stringify(await openMsg(link, v.fixed_iv_body, v.in)) === JSON.stringify(v.msg), "can't open the fixed-IV python message");
assert(JSON.stringify(await openMsg(link, v.py_sealed_out, v.out)) === JSON.stringify({ t: "hello", gpu: "T4" }), "can't open python hello");
assert((await openMsg(link, v.py_sealed_out, v.in)) === null, "accepted a message on the wrong channel");
const raw = Buffer.from(v.fixed_iv_body, "base64"); raw[raw.length - 1] ^= 1;
assert((await openMsg(link, raw.toString("base64"), v.in)) === null, "accepted tampered ciphertext");
assert((await openMsg(await deriveLink(v.code + "x"), v.fixed_iv_body, v.in)) === null, "accepted the wrong code");
writeFileSync(here + "crypto_vectors_js.json", JSON.stringify({ js_sealed_in: await seal(link, { t: "cancel", id: "k1", ts: 5 }, v.in) }));
console.log("js ok: channels, open, wrong channel, tampered, wrong code");
