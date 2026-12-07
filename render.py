#!/usr/bin/env python3
"""ASTRAL AGE: The Sigil Road — procedural generator for the Astral Age Sprint bounty.

Renders a 60 s vertical 1080x1920 24 fps video (H.264 + AAC) from seeded
procedural frames (PIL + numpy) and a synthesized synth-pad soundtrack, then
builds the 8-still keyframes sheet with the kit's exact commands.

Everything is original: no external images, audio, or borrowed characters.
The graded program (main.py) is stdlib-only and only copies keyframes.jpg;
this generator runs on our own machine with any tools, exactly as
competition.yaml allows.
"""
import argparse
import math
import os
import random
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1080, 1920
ZW, ZH = 1188, 2112  # zoom headroom for the slow push-in
FPS = 24
DUR = 60.0
NFRAMES = int(FPS * DUR)  # 1440
SHOT_LEN = 7.5
NSHOTS = 8
SEED = 20261207
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

VIOLET_DEEP = (26, 6, 46)
VIOLET = (58, 16, 96)
VIOLET_LT = (122, 62, 168)
MAGENTA = (194, 24, 91)
PINK = (232, 90, 165)
TEAL = (0, 191, 165)
TEAL_DEEP = (0, 80, 88)
GOLD = (255, 179, 0)
AMBER = (255, 160, 40)
CREAM = (255, 240, 220)
CHROME = (210, 220, 235)
INDIGO = (38, 16, 74)


# ---------------------------------------------------------------- helpers
def vgrad(w, h, stops):
    """Vertical gradient. stops: list of (pos 0..1, (r, g, b))."""
    ys = np.linspace(0, 1, h)
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    xs = [s[0] for s in stops]
    for c in range(3):
        vals = np.interp(ys, xs, [s[1][c] for s in stops])
        arr[:, :, c] = np.tile(vals[:, None], (1, w)).astype(np.uint8)
    return arr


def screen(a, b):
    """Screen blend of two uint8 arrays."""
    ai = a.astype(np.int32)
    bi = b.astype(np.int32)
    return (255 - (255 - ai) * (255 - bi) // 255).astype(np.uint8)


def add_glow(arr, cx, cy, r, color, peak=0.7):
    """Add a soft radial glow (in place, additive) to an RGB uint8 array."""
    h, w, _ = arr.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / float(r)
    fall = np.clip(1 - d, 0, 1) ** 2 * peak
    for c in range(3):
        arr[:, :, c] = np.clip(
            arr[:, :, c].astype(np.float32) + fall * color[c], 0, 255
        ).astype(np.uint8)
    return arr


def nebula_np(rng, w, h, colors, n=16):
    """Soft airbrushed nebula clouds, computed at quarter res then upscaled."""
    sw, sh = w // 4, h // 4
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    acc = np.zeros((sh, sw, 3), dtype=np.float32)
    for _ in range(n):
        cx = rng.uniform(0, sw)
        cy = rng.uniform(0, sh)
        r = rng.uniform(22, 95)
        col = np.array(colors[rng.randrange(len(colors))], dtype=np.float32)
        d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (r * r)
        fall = np.exp(-d2) * rng.uniform(0.30, 0.75)
        acc += fall[:, :, None] * col[None, None, :]
    img = Image.fromarray(np.clip(acc, 0, 255).astype(np.uint8))
    img = img.filter(ImageFilter.GaussianBlur(6)).resize((w, h), Image.BILINEAR)
    return np.asarray(img)


def star_layer(rng, w, h, n=240):
    """Static starfield (RGBA) plus the star list for twinkle glints."""
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pts = []
    for _ in range(n):
        x = rng.uniform(0, w)
        y = rng.uniform(0, h)
        r = rng.uniform(0.6, 2.3)
        b = rng.uniform(120, 255)
        pts.append((x, y, r, b))
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255, int(b)))
    return img, pts


def vignette_mask(w, h, strength=0.38):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (xx / w - 0.5) * 2
    dy = (yy / h - 0.5) * 2
    dist = np.sqrt(dx * dx + dy * dy)
    v = 1 - strength * np.clip(dist - 0.55, 0, 1) ** 2 * 2.2
    return np.clip(v, 0, 1)


def apply_vignette(arr, mask):
    return (arr.astype(np.float32) * mask[:, :, None]).astype(np.uint8)


def add_grain(arr, rng, amp=5):
    noise = rng.integers(-amp, amp + 1, size=arr.shape, dtype=np.int16)
    return np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def alpha_scale(sprite, a):
    """Return a copy of an RGBA sprite with its alpha multiplied by a (0..1)."""
    if a >= 1.0:
        return sprite
    r, g, b, al = sprite.split()
    al = al.point(lambda v: int(v * a))
    out = sprite.copy()
    out.putalpha(al)
    return out


def poly_mask(size, points):
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).polygon(points, fill=255)
    return m


def gradient_fill(size, top, mid, bottom):
    """Vertical gradient RGBA image with full alpha."""
    w, h = size
    arr = vgrad(w, h, [(0.0, top), (0.5, mid), (1.0, bottom)])
    rgba = np.dstack([arr, np.full((h, w), 255, dtype=np.uint8)])
    return Image.fromarray(rgba, "RGBA")


# ---------------------------------------------------------------- sprites
def vela_sprite(height, pose="stand", dark=False):
    """Vela, the hooded traveller. Returns an RGBA sprite.

    pose: 'stand' | 'walk' | 'reach' | 'lookup'. dark: silhouette version
    (gate shot) with a near-black cloak and strong rim light.
    """
    S = height
    W2 = int(S * (1.05 if pose == "reach" else 0.85))
    img = Image.new("RGBA", (W2, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    def X(fx):
        return int(fx * W2)

    def Y(fy):
        return int(fy * S)

    if dark:
        cloak_top, cloak_mid, cloak_bot = (10, 5, 20), (18, 9, 36), (26, 14, 50)
    else:
        cloak_top, cloak_mid, cloak_bot = (26, 10, 52), (46, 20, 88), (78, 38, 124)

    # --- cloak (gradient fill through a polygon mask)
    if pose == "walk":
        cloak_pts = [
            (X(0.36), Y(0.20)), (X(0.64), Y(0.20)),
            (X(0.67), Y(0.42)), (X(0.70), Y(0.70)),
            (X(0.70), Y(0.93)), (X(0.20), Y(0.97)),
            (X(0.28), Y(0.72)), (X(0.33), Y(0.42)),
        ]
    else:
        cloak_pts = [
            (X(0.36), Y(0.20)), (X(0.64), Y(0.20)),
            (X(0.67), Y(0.42)), (X(0.71), Y(0.72)),
            (X(0.74), Y(0.97)), (X(0.26), Y(0.97)),
            (X(0.29), Y(0.72)), (X(0.33), Y(0.42)),
        ]
    grad = gradient_fill((W2, S), cloak_top, cloak_mid, cloak_bot)
    img.paste(grad, (0, 0), poly_mask((W2, S), cloak_pts))

    # --- boot (walk pose only)
    if pose == "walk":
        d.rounded_rectangle(
            [X(0.64), Y(0.94), X(0.73), Y(0.995)], radius=4,
            fill=(12, 6, 22, 255),
        )

    # --- belt + astrolabe
    d.rectangle([X(0.37), Y(0.545), X(0.63), Y(0.578)], fill=(120, 90, 20, 255))
    ax, ay, ar = X(0.50), Y(0.5615), int(0.028 * S)
    d.ellipse([ax - ar, ay - ar, ax + ar, ay + ar],
              outline=(220, 225, 240, 255), width=3)
    d.line([ax - ar, ay, ax + ar, ay], fill=(220, 225, 240, 255), width=2)
    d.line([ax, ay - ar, ax, ay + ar], fill=(220, 225, 240, 255), width=2)
    d.ellipse([ax - 3, ay - 3, ax + 3, ay + 3], fill=(255, 200, 80, 255))

    # --- cloak folds
    fold_col = (12, 5, 26, 110)
    fw = max(2, S // 220)
    for (x0, x1) in ((0.44, 0.40), (0.50, 0.50), (0.56, 0.60)):
        d.line([X(x0), Y(0.30), X(x1), Y(0.95)], fill=fold_col, width=fw)

    # --- hood + face
    lift = 0.018 if pose == "lookup" else 0.0
    d.ellipse([X(0.385), Y(0.015 - lift), X(0.615), Y(0.215 - lift)],
              fill=(cloak_mid[0], cloak_mid[1], cloak_mid[2], 255))
    d.ellipse([X(0.425), Y(0.06 - lift), X(0.575), Y(0.19 - lift)],
              fill=(8, 3, 18, 255))
    # hood rim highlight (right side)
    d.arc([X(0.385), Y(0.015 - lift), X(0.615), Y(0.215 - lift)],
          start=300, end=60, fill=(255, 190, 60, 170), width=3)

    # --- brow sigil (glowing rune) + its glow
    bx, by = X(0.50), Y(0.098 - lift)
    sr = max(4, int(0.016 * S))
    glow = Image.new("RGBA", (W2, S), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([bx - sr * 2, by - sr * 2, bx + sr * 2, by + sr * 2],
               fill=(255, 160, 40, 120))
    glow = glow.filter(ImageFilter.GaussianBlur(8))
    img = Image.alpha_composite(img, glow)
    d = ImageDraw.Draw(img)
    d.ellipse([bx - sr, by - sr, bx + sr, by + sr],
              outline=(255, 190, 80, 255), width=2)
    for ang in (45, 135, 225, 315):
        a = math.radians(ang)
        d.line([bx + sr * 0.4 * math.cos(a), by + sr * 0.4 * math.sin(a),
                bx + sr * 1.4 * math.cos(a), by + sr * 1.4 * math.sin(a)],
               fill=(255, 190, 80, 255), width=2)
    d.ellipse([bx - 2, by - 2, bx + 2, by + 2], fill=(255, 220, 140, 255))

    # --- chrome circlet + gem
    d.arc([X(0.415), Y(0.035 - lift), X(0.585), Y(0.155 - lift)],
          start=195, end=345, fill=(215, 225, 240, 255), width=3)
    gx, gy = X(0.50), Y(0.045 - lift)
    d.ellipse([gx - 4, gy - 4, gx + 4, gy + 4], fill=(255, 200, 80, 255))

    # --- raised arm (reach pose only)
    if pose == "reach":
        aw = max(6, int(0.035 * S))
        d.line([X(0.60), Y(0.24), X(0.80), Y(0.07)],
               fill=(cloak_mid[0], cloak_mid[1], cloak_mid[2], 255), width=aw)
        hx, hy = X(0.80), Y(0.07)
        d.ellipse([hx - aw // 2, hy - aw // 2, hx + aw // 2, hy + aw // 2],
                  fill=(16, 8, 30, 255))
        d.ellipse([hx - aw // 2 - 2, hy - aw // 2 - 2,
                   hx + aw // 2 + 2, hy + aw // 2 + 2],
                  outline=(255, 190, 80, 255), width=2)

    # --- gold rim light along the right cloak edge
    rim = max(3, S // 260)
    d.line([X(0.64), Y(0.20), X(0.67), Y(0.42), X(0.71), Y(0.72),
            X(0.74), Y(0.97)], fill=(255, 190, 60, 200), width=rim)
    return img


def sigil_sprite(size, color=AMBER, seed=1):
    """A glowing rune ring. Returns an RGBA sprite (square)."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    c = size / 2.0
    r = size * 0.42
    glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([c - r, c - r, c + r, c + r], outline=color + (255,), width=8)
    gd.ellipse([c - r * 0.6, c - r * 0.6, c + r * 0.6, c + r * 0.6],
               outline=color + (200,), width=6)
    glow = glow.filter(ImageFilter.GaussianBlur(max(4, size // 22)))
    img = Image.alpha_composite(img, glow)
    d = ImageDraw.Draw(img)
    d.ellipse([c - r, c - r, c + r, c + r], outline=color + (255,), width=4)
    d.ellipse([c - r * 0.62, c - r * 0.62, c + r * 0.62, c + r * 0.62],
              outline=color + (255,), width=3)
    for k in range(8):
        a = math.radians(k * 45 + seed * 7)
        d.line([c + r * 0.62 * math.cos(a), c + r * 0.62 * math.sin(a),
                c + r * math.cos(a), c + r * math.sin(a)],
               fill=color + (255,), width=3)
    for k in range(4):
        a = math.radians(k * 90 + 45 + seed * 13)
        tx, ty = c + r * 0.82 * math.cos(a), c + r * 0.82 * math.sin(a)
        d.polygon([(tx, ty - r * 0.10), (tx - r * 0.07, ty + r * 0.06),
                   (tx + r * 0.07, ty + r * 0.06)], fill=color + (255,))
    d.ellipse([c - 4, c - 4, c + 4, c + 4], fill=(255, 230, 160, 255))
    return img


def tetra_sprite(size, seed=1):
    """A floating chrome tetrahedron (triangle with metallic bands)."""
    rng = random.Random(seed)
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    pts = [(size * 0.5, size * 0.04), (size * 0.96, size * 0.92),
           (size * 0.04, size * 0.92)]
    # metallic vertical bands
    band = np.zeros((size, size, 3), dtype=np.uint8)
    stops = [(0.0, (70, 80, 105)), (0.25, (225, 232, 245)),
             (0.45, (90, 100, 130)), (0.7, (235, 240, 250)),
             (1.0, (60, 70, 95))]
    ys = np.linspace(0, 1, size)
    for ch in range(3):
        band[:, :, ch] = np.tile(
            np.interp(ys, [s[0] for s in stops],
                      [s[1][ch] for s in stops])[:, None], (1, size)
        ).astype(np.uint8)
    band_img = Image.fromarray(band, "RGB").convert("RGBA")
    img.paste(band_img, (0, 0), poly_mask((size, size), pts))
    d = ImageDraw.Draw(img)
    d.line([pts[0], pts[2]], fill=(255, 255, 255, 230), width=3)
    d.line([pts[0], pts[1]], fill=(255, 255, 255, 160), width=2)
    # soft glow underneath
    glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.polygon(pts, fill=(150, 180, 255, 70))
    glow = glow.filter(ImageFilter.GaussianBlur(10))
    img = Image.alpha_composite(glow, img)
    return img


def crystal_sprite(size, seed=1):
    """A tall teal crystal shard."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    w = size
    pts = [(w * 0.5, w * 0.02), (w * 0.86, w * 0.30), (w * 0.86, w * 0.74),
           (w * 0.5, w * 0.98), (w * 0.14, w * 0.74), (w * 0.14, w * 0.30)]
    grad = gradient_fill((size, size), (190, 255, 240), (0, 191, 165),
                         (0, 60, 70))
    img.paste(grad, (0, 0), poly_mask((size, size), pts))
    d = ImageDraw.Draw(img)
    d.line([pts[0], pts[3]], fill=(255, 255, 255, 200), width=3)
    d.line([pts[0], pts[1]], fill=(255, 255, 255, 170), width=2)
    d.line([pts[0], pts[5]], fill=(255, 255, 255, 120), width=2)
    glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.polygon(pts, fill=(0, 220, 190, 60))
    glow = glow.filter(ImageFilter.GaussianBlur(12))
    img = Image.alpha_composite(glow, img)
    return img


def comet_sprite(length=640, height=220):
    """A comet head with a fading tail (head at the right)."""
    img = Image.new("RGBA", (length, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    hx, hy = length - 60, height // 2
    # tail: stacked fading ellipses (brightened: the first render's tail
    # was nearly invisible against the nebula)
    for k in range(14):
        f = k / 14.0
        x = hx - int(f * (length - 90))
        r = int(46 * (1 - f * 0.85)) + 4
        a = int(205 * (1 - f))
        d.ellipse([x - r, hy - r // 2, x + r, hy + r // 2],
                  fill=(255, 200, 110, max(0, a)))
    # head glow + core
    glow = Image.new("RGBA", (length, height), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([hx - 70, hy - 70, hx + 70, hy + 70], fill=(255, 200, 110, 130))
    glow = glow.filter(ImageFilter.GaussianBlur(18))
    img = Image.alpha_composite(glow, img)
    d = ImageDraw.Draw(img)
    d.ellipse([hx - 22, hy - 22, hx + 22, hy + 22], fill=(255, 250, 235, 255))
    d.ellipse([hx - 10, hy - 10, hx + 10, hy + 10], fill=(255, 255, 255, 255))
    return img


def gate_sprite(width=620, height=1080):
    """A vertical gate of light with rays."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # rays first (behind the portal)
    cx, cy = width // 2, height // 2
    for k in range(5):
        ang = math.radians(-70 + k * 35)
        x2 = cx + int(900 * math.cos(ang))
        y2 = cy + int(900 * math.sin(ang))
        d.polygon([(cx - 26, cy), (cx + 26, cy), (x2 + 40, y2), (x2 - 40, y2)],
                  fill=(255, 230, 160, 34))
    # portal: white -> gold vertical gradient, rounded rect
    grad = gradient_fill((width - 120, height - 80), (255, 252, 240),
                         (255, 215, 120), (255, 160, 40))
    mask = Image.new("L", (width - 120, height - 80), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [0, 0, width - 120, height - 80], radius=90, fill=255)
    img.paste(grad, (60, 40), mask)
    # glow halo around the portal
    glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.rounded_rectangle([60, 40, width - 60, height - 40], radius=90,
                         fill=(255, 210, 110, 110))
    glow = glow.filter(ImageFilter.GaussianBlur(26))
    img = Image.alpha_composite(glow, img)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([60, 40, width - 60, height - 40], radius=90,
                        outline=(255, 250, 220, 255), width=5)
    return img


def dunes_layer(w, h, y_base, amp, phase, colors, seed=1):
    """A chrome dune ridge: sine silhouette with metallic band fill."""
    rng = random.Random(seed)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    xs = list(range(0, w + 1, 12))
    ys = [y_base + amp * math.sin(2 * math.pi * (x / w) * 1.3 + phase)
          for x in xs]
    pts = list(zip(xs, [int(y) for y in ys])) + [(w, h), (0, h)]
    # metallic horizontal bands — kept mid-tone so the dunes read as chrome,
    # not a washed-out white field (the pale first render failed this)
    band = np.zeros((h, w, 3), dtype=np.uint8)
    stops = [(0.0, (44, 46, 70)), (0.3, (148, 156, 182)),
             (0.5, (64, 70, 98)), (0.75, (168, 176, 198)),
             (1.0, (38, 42, 64))]
    yy = np.linspace(0, 1, h)
    for ch in range(3):
        band[:, :, ch] = np.tile(
            np.interp(yy, [s[0] for s in stops],
                      [s[1][ch] for s in stops])[:, None], (1, w)
        ).astype(np.uint8)
    band_img = Image.fromarray(band, "RGB").convert("RGBA")
    img.paste(band_img, (0, 0), poly_mask((w, h), pts))
    d = ImageDraw.Draw(img)
    d.line(list(zip(xs, [int(y) for y in ys])),
           fill=(255, 245, 225, 210), width=3)
    return img


def title_sprite():
    """Series title, gold with glow, for the final still only."""
    try:
        f1 = ImageFont.truetype(FONT_BOLD, 96)
        f2 = ImageFont.truetype(FONT_BOLD, 44)
    except OSError:
        f1 = ImageFont.load_default()
        f2 = ImageFont.load_default()
    main, sub = "ASTRAL AGE", "THE SIGIL ROAD"
    track = 14
    tmp = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    td = ImageDraw.Draw(tmp)
    w1 = sum(td.textlength(ch, font=f1) for ch in main) + track * (len(main) - 1)
    w2 = sum(td.textlength(ch, font=f2) for ch in sub) + 10 * (len(sub) - 1)
    w = int(max(w1, w2)) + 40
    h = 220
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    x = 20
    for ch in main:
        d.text((x, 10), ch, font=f1, fill=GOLD + (255,))
        x += td.textlength(ch, font=f1) + track
    x = 20 + (w1 - w2) / 2
    for ch in sub:
        d.text((x, 140), ch, font=f2, fill=CREAM + (255,))
        x += td.textlength(ch, font=f2) + 10
    glow = img.filter(ImageFilter.GaussianBlur(10))
    glow = Image.blend(Image.new("RGBA", (w, h), (0, 0, 0, 0)), glow, 0.9)
    out = Image.alpha_composite(glow, img)
    return out


# ---------------------------------------------------------------- shots
def sky_base(rng, stops, neb_colors, n_stars=240, glow=None):
    """Shared sky: gradient + nebula + stars + vignette, at ZW x ZH."""
    arr = vgrad(ZW, ZH, stops)
    neb = nebula_np(rng, ZW, ZH, neb_colors)
    arr = screen(arr, neb)
    if glow is not None:
        cx, cy, r, col, peak = glow
        arr = add_glow(arr, cx, cy, r, col, peak)
    img = Image.fromarray(arr, "RGB")
    stars, pts = star_layer(rng, ZW, ZH, n_stars)
    img = Image.alpha_composite(img.convert("RGBA"), stars).convert("RGB")
    vm = vignette_mask(ZW, ZH)
    return apply_vignette(np.asarray(img), vm), pts


def glint_sprite(size=46):
    """A small 4-point star glint."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c = size // 2
    d.polygon([(c, 0), (c + 4, c - 4), (size, c), (c + 4, c + 4),
               (c, size), (c - 4, c + 4), (0, c), (c - 4, c - 4)],
              fill=(255, 255, 255, 255))
    return img


def build_shot(i):
    """Precompute one shot's static base (ZW x ZH) and its dynamic elements.

    Returns dict(base=PIL RGB, dyn=[(sprite, x(t), y(t), alpha(t))]).
    Dynamic fns take shot-local time t in seconds.
    """
    rng = random.Random(SEED + i * 101)
    np_rng = np.random.default_rng(SEED + i * 101)
    glint = glint_sprite()
    dyn = []

    def add_glints(positions, period=2.6):
        for k, (gx, gy, gs) in enumerate(positions):
            ph = k * 1.7
            dyn.append((
                glint.resize((gs, gs), Image.LANCZOS),
                lambda t, gx=gx, gs=gs: gx - gs // 2,
                lambda t, gy=gy, gs=gs: gy - gs // 2,
                lambda t, ph=ph, period=period: 0.25 + 0.75 * abs(
                    math.sin(2 * math.pi * t / period + ph)),
            ))

    if i == 0:  # 1. The Arrival — Vela large against the violet nebula
        base_arr, _ = sky_base(
            rng,
            [(0.0, (16, 4, 34)), (0.5, (58, 16, 96)), (1.0, (120, 30, 96))],
            [MAGENTA, VIOLET_LT, PINK, (90, 30, 140)],
            glow=(ZW // 2, int(ZH * 0.32), 620, GOLD, 0.45),
        )
        base = Image.fromarray(base_arr, "RGB")
        vela = vela_sprite(int(ZH * 0.62), "stand")
        vx = (ZW - vela.width) // 2
        vy = int(ZH * 0.86) - vela.height
        base.paste(vela, (vx, vy), vela)
        # brow-sigil glow pulses above her brow
        brow = glint.resize((150, 150), Image.LANCZOS)
        bx = vx + int(vela.width * 0.50)
        by = vy + int(vela.height * 0.098)
        dyn.append((brow,
                    lambda t: bx - 75,
                    lambda t: by - 75 + int(3 * math.sin(t * 1.4)),
                    lambda t: 0.45 + 0.35 * math.sin(t * 1.8)))
        add_glints([(ZW * 0.15, ZH * 0.18, 40), (ZW * 0.85, ZH * 0.14, 34),
                    (ZW * 0.78, ZH * 0.62, 30), (ZW * 0.20, ZH * 0.72, 36)])

    elif i == 1:  # 2. The Chrome Dunes
        base_arr, _ = sky_base(
            rng,
            [(0.0, (40, 8, 70)), (0.55, (150, 30, 110)), (1.0, (90, 20, 90))],
            [MAGENTA, PINK, (160, 60, 130)],
        )
        base = Image.fromarray(base_arr, "RGB")
        far = dunes_layer(ZW, ZH, int(ZH * 0.60), 46, 0.6, None, seed=11)
        near = dunes_layer(ZW, ZH, int(ZH * 0.74), 60, 2.2, None, seed=23)
        base.paste(far, (0, 0), far)
        base.paste(near, (0, 0), near)
        vela = vela_sprite(int(ZH * 0.14), "stand")
        base.paste(vela, ((ZW - vela.width) // 2,
                          int(ZH * 0.60) - vela.height + 18), vela)
        tetras = []
        for k, (tx, ty, ts) in enumerate(
                [(0.20, 0.30, 150), (0.72, 0.22, 190), (0.55, 0.38, 120)]):
            tet = tetra_sprite(ts, seed=31 + k)
            tetras.append((tet, int(ZW * tx), int(ZH * ty), k))
            base.paste(tet, (int(ZW * tx) - ts // 2,
                             int(ZH * ty) - ts // 2), tet)
        for tet, tx, ty, k in tetras:
            dyn.append((tet,
                        lambda t, tx=tx: tx - tet.width // 2,
                        lambda t, ty=ty, k=k: ty - tet.height // 2
                        + int(9 * math.sin(t * 0.9 + k * 2.1)),
                        lambda t: 1.0))
        add_glints([(ZW * 0.10, ZH * 0.12, 36), (ZW * 0.88, ZH * 0.30, 30)])

    elif i == 2:  # 3. The First Sigil — Vela traces a glowing rune
        base_arr, _ = sky_base(
            rng,
            [(0.0, (12, 4, 30)), (0.6, (58, 16, 96)), (1.0, (30, 8, 60))],
            [VIOLET_LT, MAGENTA, (70, 20, 110)],
            glow=(int(ZW * 0.68), int(ZH * 0.30), 520, AMBER, 0.5),
        )
        base = Image.fromarray(base_arr, "RGB")
        vela = vela_sprite(int(ZH * 0.48), "reach")
        vx = int(ZW * 0.06)
        vy = int(ZH * 0.84) - vela.height
        base.paste(vela, (vx, vy), vela)
        sig = sigil_sprite(460, AMBER, seed=2)
        sx = int(ZW * 0.68) - 230
        sy = int(ZH * 0.30) - 230
        base.paste(sig, (sx, sy), sig)
        # the sigil slowly turns: paste a rotated copy each frame
        dyn.append(("rotate:sigil", sx, sy, sig))
        add_glints([(ZW * 0.12, ZH * 0.16, 34), (ZW * 0.88, ZH * 0.68, 36)])

    elif i == 3:  # 4. The Crystal Arch
        base_arr, _ = sky_base(
            rng,
            [(0.0, (10, 30, 60)), (0.5, (20, 90, 110)), (1.0, (40, 14, 80))],
            [TEAL, (0, 120, 110), VIOLET_LT],
        )
        base = Image.fromarray(base_arr, "RGB")
        # arch of crystals across the upper frame
        arch = []
        for k, (fx, fy, fs) in enumerate(
                [(0.10, 0.62, 300), (0.24, 0.38, 380), (0.38, 0.24, 420),
                 (0.50, 0.18, 440), (0.62, 0.24, 420), (0.76, 0.38, 380),
                 (0.90, 0.62, 300)]):
            cr = crystal_sprite(fs, seed=41 + k)
            arch.append((cr, int(ZW * fx), int(ZH * fy)))
            base.paste(cr, (int(ZW * fx) - fs // 2,
                            int(ZH * fy) - fs // 2), cr)
        # teal light streaks (diagonal translucent bands)
        streak = Image.new("RGBA", (ZW, ZH), (0, 0, 0, 0))
        sd = ImageDraw.Draw(streak)
        for k in range(4):
            x0 = int(ZW * (0.15 + k * 0.22))
            sd.polygon([(x0, 0), (x0 + 70, 0), (x0 - 260, ZH), (x0 - 330, ZH)],
                       fill=(0, 230, 200, 26))
        base = Image.alpha_composite(base.convert("RGBA"), streak).convert("RGB")
        vela = vela_sprite(int(ZH * 0.42), "walk")
        base.paste(vela, ((ZW - vela.width) // 2,
                          int(ZH * 0.80) - vela.height), vela)
        for cr, cx, cy in arch:
            dyn.append((glint.resize((44, 44), Image.LANCZOS),
                        lambda t, cx=cx: cx - 22,
                        lambda t, cy=cy: cy - 22,
                        lambda t, cx=cx: 0.3 + 0.7 * abs(
                            math.sin(t * 1.3 + cx * 0.01))))
        add_glints([(ZW * 0.5, ZH * 0.10, 38)])

    elif i == 4:  # 5. The Comet — sky shot, Vela looks up
        base_arr, _ = sky_base(
            rng,
            [(0.0, (10, 4, 30)), (0.5, (48, 14, 88)), (1.0, (24, 8, 52))],
            [MAGENTA, VIOLET_LT, PINK, (120, 40, 140)],
            n_stars=320,
        )
        base = Image.fromarray(base_arr, "RGB")
        ground = dunes_layer(ZW, ZH, int(ZH * 0.86), 40, 1.1, None, seed=51)
        base.paste(ground, (0, 0), ground)
        vela = vela_sprite(int(ZH * 0.45), "lookup")
        base.paste(vela, ((ZW - vela.width) // 2,
                          int(ZH * 0.84) - vela.height), vela)
        comet = comet_sprite(640, 220)
        # comet sweeps across the sky during the shot
        dyn.append(("comet", comet))
        add_glints([(ZW * 0.16, ZH * 0.20, 40), (ZW * 0.84, ZH * 0.42, 34)])

    elif i == 5:  # 6. The Sigil Road
        base_arr, _ = sky_base(
            rng,
            [(0.0, (14, 5, 34)), (0.6, (52, 16, 92)), (1.0, (22, 8, 48))],
            [VIOLET_LT, MAGENTA, (80, 30, 120)],
            glow=(ZW // 2, int(ZH * 0.42), 480, GOLD, 0.55),
        )
        base = Image.fromarray(base_arr, "RGB")
        # the road: converging glowing edges + sigils shrinking to the gate
        road = Image.new("RGBA", (ZW, ZH), (0, 0, 0, 0))
        rd = ImageDraw.Draw(road)
        vpx, vpy = ZW // 2, int(ZH * 0.42)
        rd.line([(int(ZW * 0.18), ZH), (vpx, vpy)],
                fill=(255, 190, 80, 160), width=6)
        rd.line([(int(ZW * 0.82), ZH), (vpx, vpy)],
                fill=(255, 190, 80, 160), width=6)
        base = Image.alpha_composite(base.convert("RGBA"), road).convert("RGB")
        road_sigils = []
        for k in range(7):
            f = k / 6.0
            sx = int(ZW * 0.5 + (0.5 - 0.5) * 0)  # centred on the road
            sy = int(ZH * (0.95 - 0.53 * f))
            ss = int(300 - 240 * f)
            sg = sigil_sprite(ss, AMBER if k % 2 == 0 else GOLD, seed=60 + k)
            road_sigils.append((sg, sx, sy, ss, k))
            base.paste(sg, (sx - ss // 2, sy - ss // 2), sg)
        for sg, sx, sy, ss, k in road_sigils:
            dyn.append((sg,
                        lambda t, sx=sx, ss=ss: sx - ss // 2,
                        lambda t, sy=sy, ss=ss: sy - ss // 2,
                        lambda t, k=k: 0.45 + 0.55 * abs(
                            math.sin(t * 1.6 - k * 0.7))))
        vela = vela_sprite(int(ZH * 0.40), "walk")
        base.paste(vela, ((ZW - vela.width) // 2,
                          int(ZH * 0.78) - vela.height), vela)
        add_glints([(ZW * 0.5, ZH * 0.40, 44)])

    elif i == 6:  # 7. The Gate — Vela silhouetted before the light
        base_arr, _ = sky_base(
            rng,
            [(0.0, (8, 4, 22)), (0.6, (34, 12, 66)), (1.0, (16, 6, 36))],
            [(60, 20, 100), MAGENTA],
            n_stars=180,
        )
        base = Image.fromarray(base_arr, "RGB")
        gate = gate_sprite(620, 1080)
        gx = (ZW - gate.width) // 2
        gy = int(ZH * 0.42) - gate.height // 2
        base.paste(gate, (gx, gy), gate)
        vela = vela_sprite(int(ZH * 0.50), "stand", dark=True)
        base.paste(vela, ((ZW - vela.width) // 2,
                          int(ZH * 0.80) - vela.height), vela)
        # circlet glint pulses where her brow is
        gl = glint.resize((90, 90), Image.LANCZOS)
        cxp = (ZW - vela.width) // 2 + int(vela.width * 0.50)
        cyp = int(ZH * 0.80) - vela.height + int(vela.height * 0.045)
        dyn.append((gl,
                    lambda t: cxp - 45,
                    lambda t: cyp - 45,
                    lambda t: 0.3 + 0.7 * abs(math.sin(t * 2.2))))
        # gate glow breathes
        dyn.append((glint.resize((200, 200), Image.LANCZOS),
                    lambda t: ZW // 2 - 100,
                    lambda t: int(ZH * 0.42) - 100,
                    lambda t: 0.25 + 0.45 * math.sin(t * 1.1)))
        add_glints([(ZW * 0.14, ZH * 0.18, 34), (ZW * 0.86, ZH * 0.20, 34)])

    else:  # 8. The Remembering — mirror of shot 1, title in this still only
        base_arr, _ = sky_base(
            rng,
            [(0.0, (20, 6, 40)), (0.5, (70, 20, 104)), (1.0, (140, 40, 100))],
            [MAGENTA, GOLD, PINK, VIOLET_LT],
            glow=(ZW // 2, int(ZH * 0.30), 700, GOLD, 0.5),
        )
        base = Image.fromarray(base_arr, "RGB")
        # the nebula behind her has rearranged into her brow sigil
        big = sigil_sprite(840, GOLD, seed=8)
        base.paste(big, (ZW // 2 - 420, int(ZH * 0.30) - 420), big)
        vela = vela_sprite(int(ZH * 0.62), "stand")
        vx = (ZW - vela.width) // 2
        vy = int(ZH * 0.86) - vela.height
        base.paste(vela, (vx, vy), vela)
        # three small sigils wreathe her
        for k, (fx, fy, fs) in enumerate(
                [(0.18, 0.25, 170), (0.82, 0.30, 150), (0.70, 0.70, 140)]):
            sg = sigil_sprite(fs, AMBER, seed=80 + k)
            sx, sy = int(ZW * fx) - fs // 2, int(ZH * fy) - fs // 2
            base.paste(sg, (sx, sy), sg)
            dyn.append((sg,
                        lambda t, sx=sx, sy=sy, fs=fs: sx,
                        lambda t, sy=sy: sy,
                        lambda t, k=k: 0.5 + 0.5 * math.sin(t * 1.5 + k * 2.0)))
        brow = glint.resize((150, 150), Image.LANCZOS)
        bx = vx + int(vela.width * 0.50)
        by = vy + int(vela.height * 0.098)
        dyn.append((brow,
                    lambda t: bx - 75,
                    lambda t: by - 75 + int(3 * math.sin(t * 1.4)),
                    lambda t: 0.45 + 0.35 * math.sin(t * 1.8)))
        # title fades in from 1.5 s of the shot, in the last still only
        title = title_sprite()
        tx = (ZW - title.width) // 2
        ty = int(ZH * 0.895)
        dyn.append((title,
                    lambda t: tx,
                    lambda t: ty,
                    lambda t: 0.0 if t < 1.5 else min(1.0, (t - 1.5) / 1.0)))
        add_glints([(ZW * 0.15, ZH * 0.18, 40), (ZW * 0.85, ZH * 0.14, 34),
                    (ZW * 0.78, ZH * 0.62, 30)])

    return {"base": base, "dyn": dyn, "phase": rng.uniform(0, 6.28)}


# ---------------------------------------------------------------- frames
def render_frame(shot, t, frame_idx):
    """One frame: slow push-in crop + dynamic overlays + grain."""
    base = shot["base"]
    bw, bh = base.size
    z = 1.0 + 0.06 * (t / SHOT_LEN)
    cw, ch = int(bw / z), int(bh / z)
    cx = bw // 2 + int(10 * math.sin(t * 0.3 + shot["phase"]))
    cy = bh // 2 + int(14 * math.cos(t * 0.23 + shot["phase"]))
    box = (cx - cw // 2, cy - ch // 2, cx + cw // 2, cy + ch // 2)
    frame = base.crop(box).resize((W, H), Image.BILINEAR)
    # dynamic overlays are positioned in base coordinates; map to frame coords
    sx = W / cw
    sy = H / ch
    for item in shot["dyn"]:
        if item[0] == "rotate:sigil":
            _, sx0, sy0, sig = item
            ang = t * 6.0  # slow turn, degrees
            rot = sig.rotate(ang, resample=Image.BICUBIC, center=(230, 230))
            fx = int((sx0 - box[0]) * sx)
            fy = int((sy0 - box[1]) * sy)
            frame.paste(rot, (fx, fy), rot)
            continue
        if item[0] == "comet":
            _, comet = item
            # sweeps left -> right across the sky during the shot; the head
            # (sprite's right end) must be in-frame at the sampling time
            # (t=3.75 s) — the first render had it off the right edge
            fx = int(-380 + (t / SHOT_LEN) * 800)
            fy = int(H * 0.22 + 60 * math.sin(t * 0.8))
            frame.paste(comet, (fx, fy), comet)
            continue
        sprite, xf, yf, af = item
        a = af(t)
        if a <= 0.01:
            continue
        spr = alpha_scale(sprite, a) if a < 1.0 else sprite
        fx = int((xf(t) - box[0]) * sx)
        fy = int((yf(t) - box[1]) * sy)
        # sprites were built at base scale; scale them with the zoom
        if abs(sx - 1.0) > 0.02:
            nw = max(2, int(spr.width * sx))
            nh = max(2, int(spr.height * sy))
            spr = spr.resize((nw, nh), Image.BILINEAR)
            fx = int((xf(t) - box[0]) * sx)
            fy = int((yf(t) - box[1]) * sy)
        frame.paste(spr, (fx, fy), spr)
    arr = np.asarray(frame)
    rng = np.random.default_rng(SEED + frame_idx)
    arr = add_grain(arr, rng, 5)
    return Image.fromarray(arr, "RGB")


# ---------------------------------------------------------------- audio
def synth_audio(path, dur=DUR, sr=44100):
    """60 s of original synth pads: detuned harmonic stacks, slow envelopes,
    feedforward echoes, a soft noise bed. No samples, nothing borrowed."""
    n = int(sr * dur)
    t = np.arange(n) / sr
    chords = [
        (0, 15, [110.00, 164.81, 220.00, 277.18, 329.63]),  # Am9
        (15, 15, [87.31, 130.81, 174.61, 220.00, 261.63]),  # Fmaj7
        (30, 15, [130.81, 196.00, 261.63, 329.63, 392.00]),  # Cmaj7
        (45, 15, [98.00, 146.83, 196.00, 246.94, 293.66]),  # G6
    ]
    sig = np.zeros(n, dtype=np.float64)
    for start, d, freqs in chords:
        i0, i1 = int(start * sr), int((start + d) * sr)
        tt = t[i0:i1] - start
        env = np.minimum(tt / 6.0, 1.0) * np.minimum((d - tt) / 8.0, 1.0)
        env = np.clip(env, 0, 1) ** 1.5
        for j, f in enumerate(freqs):
            amp = 0.16 / (1 + j * 0.7)
            sig[i0:i1] += amp * env * (
                np.sin(2 * np.pi * f * tt)
                + 0.7 * np.sin(2 * np.pi * f * 1.003 * tt))
            sig[i0:i1] += (0.05 * amp * env
                           * np.sin(2 * np.pi * f * 2.0 * tt
                                    + 0.3 * np.sin(2 * np.pi * 0.05 * tt)))
    out = sig.copy()
    for delay, g in [(0.45, 0.30), (0.90, 0.15), (1.35, 0.07)]:
        k = int(delay * sr)
        out[k:] += g * sig[:-k]
    rng = np.random.default_rng(SEED)
    noise = rng.standard_normal(n) * 0.012
    ker = np.ones(441) / 441.0
    noise = np.convolve(noise, ker, mode="same")
    out += noise
    swell = 0.75 + 0.25 * np.sin(2 * np.pi * t / 60.0 - 0.6)
    out *= swell
    peak = float(np.max(np.abs(out))) or 1.0
    pcm = (out / peak * 0.89 * 32767).astype(np.int16)
    stereo = np.repeat(pcm[:, None], 2, axis=1)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())
    return path


# ---------------------------------------------------------------- keyframes
KEYFRAMES_CMD = """D=$(ffprobe -v error -show_entries format=duration -of csv=p=0 video.mp4)
for i in 0 1 2 3 4 5 6 7; do
  T=$(awk -v i=$i -v d="$D" 'BEGIN { printf "%.3f", (i + 0.5) * d / 8 }')
  ffmpeg -v error -y -ss "$T" -i video.mp4 -frames:v 1 -vf "scale=248:441:force_original_aspect_ratio=decrease,pad=248:441:(ow-iw)/2:(oh-ih)/2:black" still-$i.png
done
ffmpeg -v error -y -i still-%d.png -vf "tile=4x2:padding=4:color=black" -frames:v 1 -q:v 3 keyframes.jpg"""


def build_keyframes(root):
    """Run the kit's EXACT keyframes commands, then drop the stills."""
    subprocess.run(["bash", "-c", KEYFRAMES_CMD], cwd=root, check=True)
    sheet = os.path.join(root, "keyframes.jpg")
    if os.path.getsize(sheet) > 1048576:
        subprocess.run(
            ["bash", "-c",
             'ffmpeg -v error -y -i still-%d.png -vf "tile=4x2:padding=4:color=black" -frames:v 1 -q:v 8 keyframes.jpg'],
            cwd=root, check=True)
    for k in range(8):
        p = os.path.join(root, "still-%d.png" % k)
        if os.path.exists(p):
            os.remove(p)
    return sheet


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills-only", action="store_true",
                    help="render only the 8 sampled stills for inspection")
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()
    root = args.root

    print("building shots ...", flush=True)
    shots = [build_shot(i) for i in range(NSHOTS)]
    print("shots built", flush=True)

    if args.stills_only:
        for i, shot in enumerate(shots):
            t_abs = (i + 0.5) * DUR / 8
            fr = render_frame(shot, t_abs - i * SHOT_LEN, i * 100)
            fr.save(os.path.join(root, "preview-still-%d.png" % i))
            print("preview-still-%d.png @ %.2fs" % (i, t_abs), flush=True)
        return 0

    audio_path = "/tmp/astral-audio.wav"
    print("synth audio ...", flush=True)
    synth_audio(audio_path)

    cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "%dx%d" % (W, H), "-r", str(FPS), "-i", "-",
           "-i", audio_path,
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
           "-preset", "fast", "-movflags", "+faststart",
           "-c:a", "aac", "-b:a", "128k", "-shortest",
           os.path.join(root, "video.mp4")]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for fi in range(NFRAMES):
            tt = fi / FPS
            si = min(int(tt // SHOT_LEN), NSHOTS - 1)
            fr = render_frame(shots[si], tt - si * SHOT_LEN, fi)
            proc.stdin.write(fr.tobytes())
            if fi % 240 == 0:
                print("frame %d/%d" % (fi, NFRAMES), flush=True)
    finally:
        proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise SystemExit("ffmpeg encode failed")
    if os.path.exists(audio_path):
        os.remove(audio_path)

    print("building keyframes with the kit's exact commands ...", flush=True)
    sheet = build_keyframes(root)
    print("video.mp4 + keyframes.jpg done:", sheet, flush=True)
    print(os.path.join(root, "video.mp4"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
