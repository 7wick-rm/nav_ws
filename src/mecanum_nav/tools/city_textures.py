"""Procedural textures for the toy city (PIL + numpy). Everything is deterministic (fixed seeds)."""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

PPM = 200  # pixels per metre for walls/facades


def _noise(img, amp, rng):
    a = np.asarray(img).astype(np.int16)
    a += rng.integers(-amp, amp + 1, a.shape[:2])[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def brick(path, w_m, h_m, seed=1, base=(158, 74, 56)):
    """Running-bond brick wall with per-brick colour variation, mortar and weathering."""
    rng = np.random.default_rng(seed)
    W, H = int(w_m * PPM), int(h_m * PPM)
    img = Image.new('RGB', (W, H), (190, 184, 170))                    # mortar
    d = ImageDraw.Draw(img)
    bw, bh, m = int(0.22 * PPM), int(0.065 * PPM), max(2, int(0.01 * PPM))
    for r, y in enumerate(range(0, H, bh + m)):
        off = (bw // 2 + m) if r % 2 else 0
        for x in range(-off, W, bw + m):
            k = rng.normal(0, 14)
            c = tuple(int(np.clip(v + k + rng.normal(0, 5), 0, 255)) for v in base)
            d.rectangle([x, y, x + bw, y + bh], fill=c)
    img = _noise(img, 10, rng)
    # dark weathering streaks from the top, light dust at the bottom
    a = np.asarray(img).astype(np.float32)
    ys = np.linspace(0, 1, H)[:, None, None]
    a *= (1.0 - 0.10 * (1 - ys)) * (1.0 + 0.05 * ys)
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
    img.save(path)


def facade(path, w_m, h_m, base, trim, seed=0, lit=0.15):
    """Apartment-style facade: floor bands, window grid with frames, glass gradient, a few lit windows.
    Deliberately symmetric top/bottom so it looks right whichever way the renderer maps v."""
    rng = np.random.default_rng(seed)
    W, H = max(64, int(w_m * PPM)), max(64, int(h_m * PPM))
    img = _noise(Image.new('RGB', (W, H), base), 6, rng)
    d = ImageDraw.Draw(img)
    floors = max(2, int(round(h_m / 0.55)))
    fh = H / floors
    cols = max(1, int((w_m - 0.2) / 0.56))
    cw = W / cols
    for f in range(floors):
        y0 = f * fh
        d.rectangle([0, int(y0), W, int(y0) + 3], fill=trim)                       # floor band
        for c in range(cols):
            cx, cy = (c + 0.5) * cw, y0 + 0.5 * fh
            ww, wh = 0.30 * PPM, 0.30 * PPM
            x0, x1, yy0, yy1 = cx - ww / 2, cx + ww / 2, cy - wh / 2, cy + wh / 2
            d.rectangle([x0 - 4, yy0 - 4, x1 + 4, yy1 + 4], fill=trim)             # frame
            glass_top = (90, 120, 150) if rng.random() > lit else (255, 214, 130)
            glass_bot = (50, 70, 95) if glass_top[0] < 200 else (255, 170, 80)
            for yy in range(int(yy0), int(yy1)):
                t = (yy - yy0) / max(1, (yy1 - yy0))
                d.line([x0, yy, x1, yy], fill=tuple(int(a + (b - a) * t) for a, b in zip(glass_top, glass_bot)))
            d.line([cx, yy0, cx, yy1], fill=trim, width=3)                           # mullions
            d.line([x0, cy, x1, cy], fill=trim, width=3)
            d.line([x0 + 4, yy0 + 5, x0 + 4 + 0.07 * PPM, yy0 + 5], fill=(235, 242, 250), width=2)   # glint
    d.rectangle([0, 0, W, 5], fill=trim)
    d.rectangle([0, H - 6, W, H], fill=trim)                                          # cornice / plinth
    img.save(path)


def asphalt_ground(path, ppm=100):
    """Whole-city ground plane: sidewalks, plaza paving, asphalt roads with lane markings and zebra
    crossings. Built to be exactly symmetric under x->-x and y->-y."""
    rng = np.random.default_rng(7)
    W, H = int(18.6 * ppm), int(12.6 * ppm)
    cx, cy = W / 2, H / 2
    P = lambda x, y: (cx + x * ppm, cy - y * ppm)
    img = _noise(Image.new('RGB', (W, H), (165, 163, 158)), 7, rng)                   # sidewalk concrete
    d = ImageDraw.Draw(img)
    # paving joints on the sidewalks
    for x in np.arange(-9.3, 9.31, 0.6):
        d.line([P(x, -6.3), P(x, 6.3)], fill=(150, 148, 144), width=1)
    for y in np.arange(-6.3, 6.31, 0.6):
        d.line([P(-9.3, y), P(9.3, y)], fill=(150, 148, 144), width=1)
    # plaza: warm paving, checker tiles
    x0, y0, x1, y1 = P(-3.5, 2.0)[0], P(-3.5, 2.0)[1], P(3.5, -2.0)[0], P(3.5, -2.0)[1]
    d.rectangle([x0, y0, x1, y1], fill=(196, 178, 150))
    for i, x in enumerate(np.arange(-3.5, 3.5, 0.5)):
        for j, y in enumerate(np.arange(-2.0, 2.0, 0.5)):
            if (i + j) % 2:
                d.rectangle([P(x, y + 0.5)[0], P(x, y + 0.5)[1], P(x + 0.5, y)[0], P(x + 0.5, y)[1]], fill=(186, 166, 138))
    # emblem
    for r, col in ((1.1, (96, 120, 150)), (0.95, (196, 178, 150)), (0.12, (96, 120, 150))):
        d.ellipse([cx - r * ppm, cy - r * ppm, cx + r * ppm, cy + r * ppm], fill=col)
    for a in range(0, 360, 90):
        d.line([cx, cy, cx + 1.0 * ppm * math.cos(math.radians(a)), cy - 1.0 * ppm * math.sin(math.radians(a))], fill=(96, 120, 150), width=4)
    # roads
    asph = (58, 60, 64)
    d.rectangle([*P(-5.5, 6.3), *P(-3.5, -6.3)], fill=asph); d.rectangle([*P(3.5, 6.3), *P(5.5, -6.3)], fill=asph)
    d.rectangle([*P(-9.3, 4.0), *P(9.3, 2.0)], fill=asph); d.rectangle([*P(-9.3, -2.0), *P(9.3, -4.0)], fill=asph)
    arr = np.asarray(img).astype(np.int16)
    road = (np.abs(arr - np.array(asph)).sum(-1) < 6)
    arr[road] += rng.integers(-9, 10, (int(road.sum()), 1))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(img)
    white, yellow = (232, 232, 226), (222, 188, 60)
    # lane markings: dashed centre lines (symmetric dash pattern), solid edge lines
    for k in range(-16, 17):
        s = 0.55 * k
        for (xa, xb, yc) in ((s - 0.14, s + 0.14, 3.0), (s - 0.14, s + 0.14, -3.0)):
            if abs(xa) < 8.9 and not (3.45 < abs(xa) < 5.6):
                d.rectangle([*P(xa, yc + 0.03), *P(xb, yc - 0.03)], fill=yellow)
        for (ya, yb, xc) in ((s - 0.14, s + 0.14, 4.5), (s - 0.14, s + 0.14, -4.5)):
            if abs(ya) < 5.9 and not (1.95 < abs(ya) < 4.05):
                d.rectangle([*P(xc - 0.03, yb), *P(xc + 0.03, ya)], fill=yellow)
    for yc in (4.0, 2.0, -2.0, -4.0):
        for sgn in (-1, 1):
            segs = [(-9.2, -5.6), (-3.4, 3.4), (5.6, 9.2)]
            for a, b in segs:
                d.line([P(a, yc + sgn * -0.07)[0], P(a, yc + sgn * -0.07)[1], P(b, yc + sgn * -0.07)[0], P(b, yc + sgn * -0.07)[1]], fill=white, width=2)
    for xc in (5.5, 3.5, -3.5, -5.5):
        for a, b in ((-5.9, -4.1), (-1.9, 1.9), (4.1, 5.9)):
            d.line([P(xc - 0.07 * (1 if xc > 0 else -1) * -1, a), P(xc - 0.07 * (1 if xc > 0 else -1) * -1, b)], fill=white, width=2)
    # zebra crossings on the four arms of every intersection
    for ix in (-4.5, 4.5):
        for iy in (-3.0, 3.0):
            for (ax, ay, horiz) in ((ix + 1.35, iy, False), (ix - 1.35, iy, False), (ix, iy + 1.35, True), (ix, iy - 1.35, True)):
                for k in range(-4, 5):
                    off = 0.22 * k
                    if horiz:
                        d.rectangle([*P(ax + off - 0.07, ay + 0.2), *P(ax + off + 0.07, ay - 0.2)], fill=white)
                    else:
                        d.rectangle([*P(ax - 0.2, ay + off + 0.07), *P(ax + 0.2, ay + off - 0.07)], fill=white)
    # enforce exact mirror symmetry (renderers disagree about texture orientation; this makes it moot)
    a = np.asarray(img)
    q = a[: H // 2, : W // 2]
    top = np.concatenate([q, q[:, ::-1]], axis=1)
    Image.fromarray(np.concatenate([top, top[::-1]], axis=0)).save(path)


def plain(path, rgb, size=(64, 64), noise=6, seed=3):
    Image.fromarray(np.clip(np.asarray(_noise(Image.new('RGB', size, rgb), noise, np.random.default_rng(seed))), 0, 255).astype(np.uint8)).save(path)


if __name__ == '__main__':
    import os, sys
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    brick(f'{out}/brick_ns.png', 18.6, 2.6, seed=1)
    brick(f'{out}/brick_ew.png', 12.0, 2.6, seed=2)
    facade(f'{out}/_demo_facade.png', 2.7, 2.2, (232, 220, 190), (110, 96, 84), seed=4)
    asphalt_ground(f'{out}/ground.png')
    print("ok")