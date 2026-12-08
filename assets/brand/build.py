"""Ecto wordmark (option B): 'ect' set in Host Grotesk SemiBold with c and t joined, the o drawn as an orange frame."""
import sys
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen

INK, ACC, BG = "#f2ebe3", "#ff8a3d", "#12151d"
f = TTFont('/tmp/hg-semi.ttf'); gs = f.getGlyphSet(); cmap = f.getBestCmap()
CT_KERN = int(sys.argv[1]) if len(sys.argv) > 1 else -60
TRACK = -14
STEM = 84

def glyph_path(ch, x):
    pen = SVGPathPen(gs)
    gs[cmap[ord(ch)]].draw(TransformPen(pen, (1, 0, 0, -1, x, 0)))
    return pen.getCommands()

def wordmark(ink=INK, acc=ACC):
    x, parts = 0, []
    for ch, kern in (("e", TRACK), ("c", CT_KERN), ("t", TRACK + 10)):
        parts.append(glyph_path(ch, x)); x += gs[cmap[ord(ch)]].width + kern
    # the o: a frame the size of the o (x-height plus overshoot), same stroke weight as the letters
    ox, top, bot, w = x + 52, -508, 12, 500
    h = bot - top
    r, ri = 120, 120 - STEM * 0.75
    frame = (f'<path fill-rule="evenodd" fill="{acc}" d="M{ox+r},{top} H{ox+w-r} A{r},{r} 0 0 1 {ox+w},{top+r} V{bot-r} A{r},{r} 0 0 1 {ox+w-r},{bot} H{ox+r} A{r},{r} 0 0 1 {ox},{bot-r} V{top+r} A{r},{r} 0 0 1 {ox+r},{top} Z '
             f'M{ox+STEM+ri},{top+STEM} A{ri},{ri} 0 0 0 {ox+STEM},{top+STEM+ri} V{bot-STEM-ri} A{ri},{ri} 0 0 0 {ox+STEM+ri},{bot-STEM} H{ox+w-STEM-ri} A{ri},{ri} 0 0 0 {ox+w-STEM},{bot-STEM-ri} V{top+STEM+ri} A{ri},{ri} 0 0 0 {ox+w-STEM-ri},{top+STEM} Z"/>')
    body = f'<path fill="{ink}" d="{" ".join(parts)}"/>' + frame
    return body, ox + w

def svg(body, w, pad=150, bg=None):
    vb = f"{-pad} {-626-pad} {w+2*pad} {626+12+2*pad}"
    bgr = f'<rect x="{-pad}" y="{-626-pad}" width="{w+2*pad}" height="{638+2*pad}" fill="{bg}"/>' if bg else ""
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb}">{bgr}{body}</svg>'

body, w = wordmark()
open("ecto-wordmark-dark.svg", "w").write(svg(body, w, bg=BG))
open("ecto-wordmark.svg", "w").write(svg(body, w))
lb, _ = wordmark(ink=BG)
open("ecto-wordmark-light.svg", "w").write(svg(lb, w, bg="#f2ebe3"))
open("ecto-wordmark-tight.svg", "w").write(svg(body, w, pad=8))
