"""Ecto Studio brand art: app icons, Windows installer images (NSIS/WiX), macOS DMG background."""
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(sys.argv[1])
BG, BG2, SURF, INK, MUTED, ACC = (18, 21, 29), (14, 17, 23), (27, 32, 48), (242, 235, 227), (169, 162, 154), (255, 138, 61)
SEMI, REG = "/tmp/hg-semi.ttf", "/tmp/hg-reg.ttf"
SS = 4  # supersample for smooth edges


def glow(size, center, radius, color, alpha):
    g = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(g)
    cx, cy = center
    d.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=color + (alpha,))
    return g.filter(ImageFilter.GaussianBlur(radius * 0.6))


def ring(d, cx, cy, r, w, color):
    """The Ecto mark: the frame-shaped o from the wordmark (a rounded square frame)."""
    rad = r * 0.48
    d.rounded_rectangle([cx - r, cy - r, cx + r, cy + r], radius=rad, outline=color, width=int(w * 1.15))


def icon(px: int) -> Image.Image:
    s = px * SS
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    tile = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    m = int(s * 0.06)
    td = ImageDraw.Draw(tile)
    td.rounded_rectangle([m, m, s - m, s - m], radius=int(s * 0.22), fill=BG + (255,))
    tile.alpha_composite(glow((s, s), (s // 2, int(s * 0.78)), int(s * 0.36), ACC, 70))
    mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(mask).rounded_rectangle([m, m, s - m, s - m], radius=int(s * 0.22), fill=255)
    img.paste(tile, (0, 0), mask)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([m, m, s - m, s - m], radius=int(s * 0.22), outline=(255, 255, 255, 22), width=max(SS, s // 160))
    ring(d, s // 2, s // 2, int(s * 0.264), int(s * 0.08), ACC + (255,))
    return img.resize((px, px), Image.LANCZOS)


def text(d, xy, t, size, font, fill, anchor="la"):
    d.text(xy, t, font=ImageFont.truetype(font, size), fill=fill, anchor=anchor)


def wordmark(width_px: int) -> Image.Image:
    """The ecto wordmark (assets/brand/ecto-wordmark.svg), rasterised with rsvg-convert."""
    import subprocess, io
    svg = Path(__file__).resolve().parent.parent / "assets" / "brand" / "ecto-wordmark.svg"
    png = subprocess.run(["rsvg-convert", "-w", str(width_px), str(svg)], capture_output=True, check=True).stdout
    return Image.open(io.BytesIO(png)).convert("RGBA")


def installer_sidebar():  # NSIS welcome/finish: 164x314
    w, h = 164 * SS, 314 * SS
    im = Image.new("RGBA", (w, h), BG + (255,))
    im.alpha_composite(glow((w, h), (w // 2, int(h * 1.02)), int(w * 0.75), ACC, 90))
    wm = wordmark(150 * SS)
    im.alpha_composite(wm, (int(8 * SS), int(206 * SS)))
    d = ImageDraw.Draw(im)
    text(d, (24 * SS, 276 * SS), "Studio", 22 * SS, REG, MUTED)
    return im.resize((164, 314), Image.LANCZOS).convert("RGB")


def installer_header():  # NSIS header: 150x57
    w, h = 150 * SS, 57 * SS
    im = Image.new("RGBA", (w, h), BG + (255,))
    im.alpha_composite(glow((w, h), (int(w * 0.95), h), int(h * 0.9), ACC, 70))
    d = ImageDraw.Draw(im)
    ring(d, 26 * SS, h // 2, 10 * SS, 4 * SS, ACC)
    text(d, (44 * SS, h // 2), "Ecto Studio", 15 * SS, SEMI, INK, "lm")
    return im.resize((150, 57), Image.LANCZOS).convert("RGB")


def wix_banner():  # WiX top banner: 493x58
    w, h = 493 * SS, 58 * SS
    im = Image.new("RGBA", (w, h), BG + (255,))
    im.alpha_composite(glow((w, h), (int(w * 0.9), h), int(h * 1.2), ACC, 70))
    d = ImageDraw.Draw(im)
    ring(d, w - 34 * SS, h // 2, 11 * SS, 4 * SS, ACC)
    return im.resize((493, 58), Image.LANCZOS).convert("RGB")


def wix_dialog():  # WiX welcome: 493x312
    w, h = 493 * SS, 312 * SS
    im = Image.new("RGBA", (w, h), BG + (255,))
    im.alpha_composite(glow((w, h), (82 * SS, h), int(150 * SS), ACC, 90))
    d = ImageDraw.Draw(im)
    d.rectangle([164 * SS, 0, w, h], fill=(250, 248, 245, 255))  # WiX draws its text on the right part
    im.alpha_composite(wordmark(150 * SS), (int(8 * SS), int(204 * SS)))
    d = ImageDraw.Draw(im)
    text(d, (24 * SS, 274 * SS), "Studio", 22 * SS, REG, MUTED)
    return im.resize((493, 312), Image.LANCZOS).convert("RGB")


def dmg_background():  # 660x400 window: app on the left, Applications on the right
    w, h = 660 * SS, 400 * SS
    im = Image.new("RGBA", (w, h), BG + (255,))
    im.alpha_composite(glow((w, h), (w // 2, int(h * 1.1)), int(w * 0.45), ACC, 80))
    d = ImageDraw.Draw(im)
    text(d, (w // 2, 64 * SS), "Drag Ecto Studio into Applications", 20 * SS, SEMI, INK, "mm")
    text(d, (w // 2, 94 * SS), "Then open it from Launchpad or Spotlight.", 14 * SS, REG, MUTED, "mm")
    y = 220 * SS
    d.line([(255 * SS, y), (400 * SS, y)], fill=ACC, width=3 * SS)
    d.polygon([(404 * SS, y), (390 * SS, y - 9 * SS), (390 * SS, y + 9 * SS)], fill=ACC)
    return im.resize((660, 400), Image.LANCZOS).convert("RGB")


def main():
    icons = OUT / "icons"
    icons.mkdir(parents=True, exist_ok=True)
    big = icon(1024)
    big.save(icons / "icon.png")
    for px, name in [(32, "32x32.png"), (128, "128x128.png"), (256, "128x128@2x.png")]:
        icon(px).save(icons / name)
    for px in [30, 44, 71, 89, 107, 142, 150, 284, 310]:
        icon(px).save(icons / f"Square{px}x{px}Logo.png")
    icon(50).save(icons / "StoreLogo.png")
    big.save(icons / "icon.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    big.save(icons / "icon.icns")
    art = OUT / "installer"
    art.mkdir(exist_ok=True)
    installer_sidebar().save(art / "nsis-sidebar.bmp")
    installer_header().save(art / "nsis-header.bmp")
    wix_banner().save(art / "wix-banner.bmp")
    wix_dialog().save(art / "wix-dialog.bmp")
    dmg_background().save(art / "dmg-background.png")


main()
