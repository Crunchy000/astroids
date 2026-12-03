"""Recoloured variants of existing sprites, gradient-mapped by brightness onto new colours.
Dragons: the swamp whelp and the moss drake in new colours (the whelp's belly gets its own gradient), keeping the outline,
the whites of the eyes and the pupils. Keys: one key icon per floor.
  python crawler/tools/recolour.py            # writes crawler/assets/{name}{,_s,_b}.png and the key icons
  python crawler/tools/recolour.py OUT_DIR    # or somewhere else, to preview
"""
import sys, os
import numpy as np
from PIL import Image
A = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets')
LINE = (12, 8, 6)


def hsv(a):
    a = a / 255.0; mx = a.max(-1); mn = a.min(-1); d = mx - mn; h = np.zeros_like(mx)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]; m = d > 1e-6
    hr = (mx == r) & m; hg = (mx == g) & m & ~hr; hb = m & ~hr & ~hg
    h[hr] = ((g - b)[hr] / d[hr]) % 6; h[hg] = (b - r)[hg] / d[hg] + 2; h[hb] = (r - g)[hb] / d[hb] + 4
    return h * 60, np.where(mx > 0, d / np.maximum(mx, 1e-6), 0), mx


def grad(stops, t):
    """stops: list of (t, (r,g,b)); t array in 0..1."""
    ts = np.array([s[0] for s in stops]); cs = np.array([s[1] for s in stops], float)
    out = np.zeros(t.shape + (3,))
    for c in range(3): out[..., c] = np.interp(t, ts, cs[:, c])
    return out


VARIANTS = {
    # name: (base, body gradient, belly gradient or None, belly hue below)
    'emberwhelp': ('whelp', [(0, (40, 6, 6)), (0.35, (130, 24, 14)), (0.7, (215, 70, 24)), (1, (255, 160, 60))],
              [(0, (90, 34, 8)), (0.5, (220, 130, 40)), (1, (255, 225, 130))], 58),
    'ashwhelp': ('whelp', [(0, (26, 26, 32)), (0.4, (78, 78, 88)), (0.75, (140, 140, 150)), (1, (205, 205, 212))],
                 [(0, (70, 62, 50)), (0.5, (170, 156, 130)), (1, (235, 226, 200))], 58),
    'magdrake': ('drake', [(0, (34, 12, 10)), (0.22, (96, 22, 14)), (0.5, (178, 48, 18)), (0.75, (238, 118, 30)), (1, (255, 222, 120))], None, 0),
    'frostdrake': ('drake', [(0, (10, 18, 40)), (0.35, (36, 80, 140)), (0.7, (110, 175, 230)), (1, (225, 245, 255))], None, 0),
}


KEYS = {
    # name: (base, gradient)
    'copper_key': ('iron_key', [(0, (14, 34, 30)), (0.4, (48, 112, 92)), (0.75, (120, 186, 150)), (1, (214, 240, 214))]),
    'grave_key': ('bone_key', [(0, (12, 12, 16)), (0.4, (58, 60, 70)), (0.75, (120, 132, 118)), (1, (196, 214, 180))]),
    'drake_key': ('ember_key', [(0, (8, 16, 30)), (0.35, (30, 70, 120)), (0.7, (70, 160, 210)), (1, (200, 245, 255))]),
}


def recolour(im, body, belly=None, cut=0, whites=True):
    v = np.array(im.convert('RGBA')).astype(float)
    rgb = v[..., :3]; a = v[..., 3]
    h, s, val = hsv(rgb)
    line = np.all(np.abs(rgb - LINE) < 1, axis=2)
    keep = line | (a == 0) | (val < 0.07) | (((s < 0.18) & (val > 0.6)) if whites else False)     # outline, black pupils, whites of eyes
    L = rgb @ np.array([0.3, 0.59, 0.11])
    sel = ~keep & (a > 0)
    lo, hi = np.percentile(L[sel], 2), np.percentile(L[sel], 98)
    t = np.clip((L - lo) / max(hi - lo, 1), 0, 1)
    out = grad(body, t)
    if belly:
        w = np.clip((cut + 8 - h) / 16, 0, 1)[..., None]   # 1 for belly hues, 0 for body hues, blended across 16 degrees
        out = out * (1 - w) + grad(belly, t) * w
    rgb2 = np.where(sel[..., None], out, rgb)
    return Image.fromarray(np.dstack([np.clip(rgb2, 0, 255), a]).astype(np.uint8), 'RGBA')


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else A; os.makedirs(out, exist_ok=True)
    for name, (base, body, belly, cut) in VARIANTS.items():
        for suf in ('', '_s', '_b'):
            recolour(Image.open(f'{A}/{base}{suf}.png'), body, belly, cut).save(f'{out}/{name}{suf}.png')
    for name, (base, body) in KEYS.items():
        recolour(Image.open(f'{A}/{base}.png'), body, whites=False).save(f'{out}/{name}.png')
