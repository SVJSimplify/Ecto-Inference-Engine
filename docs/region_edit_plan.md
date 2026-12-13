# Region editing: change any part of a video, only that part

Goal: at any moment of a clip, the user marks one or more regions of any shape (lasso, rectangle, ellipse,
brush) around anything (a person, an object, a sign's text, the sky) and says what each should become, or
removes it. Only those regions are regenerated. Every pixel outside them stays bit-identical to the original.

## How it works

1. **Mark.** In Studio the user pauses on any frame and draws. Each region gets its own instruction:
   *Change* ("a tiger"), *Remove*, *Restyle* ("make it gold"), or *Text* ("SALE 50%").
   A region is sent as `{frame, shape: polygon | rect | ellipse | brush strokes, instruction, mode, start, end}`
   with coordinates as fractions of the frame, so any size or aspect works.
2. **Follow.** The shape on one frame becomes a mask on every frame in `start..end`:
   - default: dense optical flow (OpenCV DIS, already used for interpolation) warps the mask forward and
     backward from the marked frame, re-anchored every frame so it does not drift; CPU only, no download;
   - optional `--track sam2`: SAM 2.1 tiny (Apache-2.0) seeded with the shape's box and centre point for
     objects that turn or get covered. Falls back to flow if it is not installed;
   - `--track fixed`: the mask stays where it was drawn (text on a static sign, a logo corner).
   Masks are dilated slightly and feathered so the edge blends.
3. **Regenerate only the region.** Wan VACE inpainting (the 1.3B model Studio already uses for edits):
   the masked area is grey with mask = generate, everything else is given as-is with mask = keep.
   - **Crop:** the union of a region's masks over its time span is boxed, padded 15%, cropped and scaled to
     the model's working size. Small regions get far more detail and the pass costs no more than the box.
   - **Time window:** only frames `start..end` go through the model; longer spans run in 81-frame windows
     whose first frames are the already-edited previous window (same continuation trick as long clips).
   - **Several regions at once:** regions with the same instruction share one pass (one mask union).
     Different instructions run one pass each, each starting from the previous result, so edits never fight.
     Regions far apart in time never share a pass.
4. **Paste back.** Result = original x (1 - soft mask) + generated x soft mask, per frame, at full size.
   Outside the masks the original pixels are kept exactly.
5. **Text.** Video models spell poorly. *Text* mode first removes the old text (inpaint), then draws the new
   text with a real font, fitted to the tracked region's box and perspective (corner points from the
   track), with matched colour and a light blur and grain. That keeps spelling exact. A "let the model
   draw it" switch keeps the pure-model path.

## Engine interface

`ecto run --preset vace -- --region-video IN.mp4 --regions regions.json [--track flow|sam2|fixed]`.
Studio sends the same as a job (`region_video`, `regions` JSON). Progress events report the region and pass.

## Steps

1. `region_edit.py` (CPU, tested): shapes to masks, flow tracking, dilate and feather, crop boxes, time
   windows, pass grouping, paste back, text rendering.
2. Pipeline: the region path using VACE per pass, with crop and window handling.
3. Studio: a draw layer on the player (lasso, box, ellipse, brush, eraser), a list of regions with their
   instruction and mode, a start/end range per region, colour-coded overlays, and Apply.
4. One Kaggle check (asks first): a person changed, an object removed, a sign's text replaced, two regions
   at once. Measure time against a full-frame edit and confirm outside pixels are unchanged.

## Self-review

- *Tracking is the weak point.* Flow drifts on fast motion and occlusion. Re-anchoring, dilation and the
  SAM 2 option cover most cases. Studio shows the tracked mask over the clip before Apply, so a bad track
  is seen and fixed (redraw on a later frame adds a second anchor) before any GPU time.
- *Seams at the mask edge.* VACE sees the real pixels around the hole, so lighting matches. The feather is
  kept narrow (2-3% of the box) so the outside stays exact.
- *Crop upscale on tiny regions* can hallucinate detail. The crop is never scaled above 2x.
- *Sequential passes for different instructions* cost one pass each. Grouping identical instructions and
  limiting each pass to its own box and time span keeps that small. A single fused pass with per-region
  prompts needs attention masking inside the model: noted as later research, not needed to ship.
- *VACE is 1.3B only here.* Edits on clips made by 5B or A14B still work (the edit reads pixels, not
  latents) at the clip's resolution through the crop.
- *Memory:* 81-frame windows at 832x480 are what the VACE preset already runs on one T4.
- *Removal* uses an empty instruction ("background, nothing there") plus the object's name as a negative.
