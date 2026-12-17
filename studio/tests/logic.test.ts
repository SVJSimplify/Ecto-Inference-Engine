import { test } from "node:test";
import assert from "node:assert/strict";
import { shapeRequest, plannedDims, SIZES, type Shape } from "../src/logic/geometry.ts";
import { shownJob, selectAfterSubmit, type JobLike } from "../src/logic/selection.ts";
import { maskCode, maskedCell } from "../src/logic/secret.ts";
import { connectionView } from "../src/logic/connection.ts";

test("geometry: all 15 shape and size combinations", () => {
  const seen: string[] = [];
  for (const shape of ["wide", "tall", "square"] as Shape[]) {
    for (const size of SIZES) {
      const r = shapeRequest(shape, size);
      if (shape === "wide") {
        assert.deepEqual(r, { size });
        continue;
      }
      assert.ok(r.width && r.height, `${shape} ${size} sends dimensions`);
      const half = r.upscale === 2;
      assert.equal(half, size === "1080p", "only 1080p upscales");
      const gw = half ? r.width! / 2 : r.width!;
      const gh = half ? r.height! / 2 : r.height!;
      assert.equal(gw % 16, 0, `${shape} ${size} render width is a multiple of 16`);
      assert.equal(gh % 16, 0, `${shape} ${size} render height is a multiple of 16`);
      if (shape === "square") assert.equal(r.width, r.height);
      if (shape === "tall") assert.ok(Math.abs(r.width! / r.height! - 9 / 16) < 0.02, `${shape} ${size} is about 9:16`);
      seen.push(`${shape} ${size} ${r.width}x${r.height}`);
    }
  }
  assert.equal(seen.length, 10);
});

test("geometry: non-wide 1080p is really 1080p (was 544 × 960 and 544 × 544)", () => {
  assert.deepEqual(shapeRequest("tall", "1080p"), { width: 1088, height: 1920, upscale: 2 });
  assert.deepEqual(shapeRequest("square", "1080p"), { width: 1088, height: 1088, upscale: 2 });
  assert.deepEqual(plannedDims("tall", "720p"), { width: 720, height: 1280 });
  assert.equal(plannedDims("wide", "720p"), null);
});

const J = (id: string, status: JobLike["status"], created: number, output: string | null = null): JobLike => ({ id, status, created_ms: created, output });

test("selection: a background job never takes the stage from an inspected clip", () => {
  const race = J("race", "done", 1, "race.mp4");
  const draft = J("draft", "queued", 2);
  assert.equal(shownJob([draft, race], "race")?.id, "race");
  const running = { ...draft, status: "running" as const };
  assert.equal(shownJob([running, race], "race")?.id, "race");
  const finished = { ...draft, status: "done" as const, output: "d.mp4" };
  assert.equal(shownJob([finished, race], "race")?.id, "race");
});

test("selection: with no choice, show the running job, then the newest clip", () => {
  const a = J("a", "done", 1, "a.mp4");
  const b = J("b", "running", 2);
  assert.equal(shownJob([b, a], null)?.id, "b");
  assert.equal(shownJob([a], null)?.id, "a");
  assert.equal(shownJob([], null), undefined);
  assert.equal(shownJob([a], "gone")?.id, "a", "a deleted selection falls back");
});

test("selection: submitting while inspecting a clip keeps that clip", () => {
  const race = J("race", "done", 1, "race.mp4");
  assert.equal(selectAfterSubmit([race], "race", "new"), "race");
  assert.equal(selectAfterSubmit([], null, "new"), "new", "empty stage follows the new job");
  const failed = J("f", "error", 1);
  assert.equal(selectAfterSubmit([failed], "f", "new"), "new");
});

test("secret: link code is never shown in full", () => {
  const code = "AbCdEfGhIjKlMnOpQrStUvWx";
  const masked = maskCode(code);
  assert.ok(!masked.includes("A") && masked.length === 24);
  const cell = `!curl x | ECTO_LINK=${code} bash`;
  assert.ok(!maskedCell(cell, code).includes(code));
  assert.ok(maskedCell(cell, code).startsWith("!curl x | ECTO_LINK=•"));
  assert.equal(maskCode(null), "");
});

test("connection: a failed status never reads as Ready", () => {
  const failed = connectionView("local", "ready", "failed", "T4", "no CUDA");
  assert.equal(failed.tone, "bad");
  assert.equal(failed.canSubmit, false);
  assert.match(failed.label, /Failed/);
  const down = connectionView("kaggle", "down", null);
  assert.equal(down.fix, "Connect Kaggle");
  assert.equal(down.canSubmit, false);
  const srv = connectionView("server", "down", null);
  assert.equal(srv.fix, "Check server");
  const ok = connectionView("kaggle", "ready", "ready", "2 × T4");
  assert.equal(ok.label, "Kaggle · Ready");
  assert.equal(connectionView("local", "ready", "starting").label, "This computer · Warming up");
});

import { takeLabels } from "../src/logic/takes.ts";

test("takes: eight similar city clips get stable, distinct names", () => {
  const P = "A night city street, rain, neon";
  const jobs = Array.from({ length: 8 }, (_, i) => ({ id: `c${i}`, status: "done", created_ms: 100 + i, request: { prompt: i % 2 ? P : ` ${P.toUpperCase()} ` } }));
  const edit = { id: "e1", status: "done", created_ms: 500, request: { prompt: P } };
  const lin = (id: string) => (id === "e1" ? { parent: "c3", project: "c3" } : { parent: null, project: id });
  const names = takeLabels([...jobs, edit], lin);
  const roots = jobs.map((j) => names.get(j.id));
  assert.equal(new Set(roots).size, 8, "each take has its own name");
  assert.deepEqual(roots, ["Take 1", "Take 2", "Take 3", "Take 4", "Take 5", "Take 6", "Take 7", "Take 8"]);
  assert.equal(names.get("e1"), "Take 4 · v2", "an edit keeps its take and adds a version");
  // A new, later clip does not rename the earlier ones.
  const more = takeLabels([...jobs, edit, { id: "c9", status: "done", created_ms: 900, request: { prompt: P } }], lin);
  assert.equal(more.get("c0"), "Take 1");
  assert.equal(more.get("c9"), "Take 9");
});

test("takes: old records without version info are their own take", () => {
  const names = takeLabels([{ id: "x", status: "done", created_ms: 1, request: { prompt: "a" } }], (id) => ({ parent: null, project: id }));
  assert.equal(names.get("x"), "Take 1");
});

import { capsOf, unsupported, ALL_FEATURES } from "../src/logic/workerCaps.ts";

test("an older worker is refused jobs it can't run, before anything is sent", () => {
  const old = capsOf({ t: "hello", gpu: "T4" });
  assert.equal(old.protocol, 1);
  assert.equal(unsupported({ prompt: "a fox", size: "480p" }, old), null);
  assert.equal(unsupported({ post_video: "x.mp4", export_format: "gif" }, old), "finish or convert a clip");
  assert.equal(unsupported({ stitch_videos: ["a", "b"] }, old), "join clips into a story");
  assert.equal(unsupported({ regions: "[]", region_video: "x" }, old), "edit marked areas");
  const now = capsOf({ t: "hello", protocol: 2, features: ALL_FEATURES });
  assert.equal(unsupported({ post_video: "x.mp4", stitch_videos: ["a"], long: 60 }, now), null);
});

import { readFileSync } from "node:fs";
import { SIZES as ALL_SIZES, SHAPES as ALL_SHAPES, shapeRequest as req } from "../src/logic/geometry.ts";

test("all 15 shape and size requests match the shared fixture the engine test also reads", () => {
  const rows = JSON.parse(readFileSync(new URL("../../tests/fixtures/shapes.json", import.meta.url), "utf8"));
  assert.equal(rows.length, ALL_SHAPES.length * ALL_SIZES.length);
  for (const r of rows) assert.deepEqual(req(r.shape, r.size), r.request, `${r.shape} ${r.size}`);
});
