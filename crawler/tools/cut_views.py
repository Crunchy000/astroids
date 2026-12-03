"""Cut the blocky monsters out of the supplied multi-view sheets and build their sprites (front, side, back).

    python crawler/tools/cut_views.py SHEETS_DIR [NAME ...] [--out DIR]

SHEETS_DIR holds the sheets as supplied: mons.jpg (skeleton, orc, the old mimic and slime on flat magenta), mons1.jpg (drake),
mons2.jpg (golem, vampire, magma golem) and mons3.jpg (rat, imp, spider), those three painted on a fake grey checkerboard, and
the flat-magenta redraws mons4.jpg (rat, imp, spider), mons5.jpg (golem, vampire, magma golem) and mons6.jpg (swamp whelp,
black wolf, woad raider).

Flat-magenta redraws (cut_flat): anything whose magenta cast is over half its brightness is background, which takes in the
purple drop shadows too; the rim is unmixed against the nearest background colour, small pieces near the body (flames, puffs of
breath) are kept, and for the whelp, which has no pink or purple of its own, any magenta cast left is taken out.

Magenta sheet: alpha comes from how magenta each pixel is (min(R, B) - G, which mixes almost linearly with the key), the key
is unmixed from the soft rim, and any pink cast near the edge that the colour further inside lacks is taken out (JPEG colour bleed).

Checkerboard sheets: BiRefNet (rembg 'birefnet-general') masks each view crop, and the whole sheet, in a separate process
each (one model run per process keeps memory low); masks are cached in SHEETS_DIR/masks. The two masks are combined, then:
saturated pixels the masks let go (flames, glows) are taken back, soft rim pixels that are plain checker grey are dropped,
enclosed holes are filled unless they show checkerboard, specks and neighbouring figures are dropped, and each rim pixel that
is a blend of the figure and a checker grey is either dropped (mostly grey) or given the figure's colour (partly grey).
Thin parts with no inside to compare against (horns, flames) are left alone, except glowing ones, which are unmixed against
the nearest strongly coloured pixel.

The views then go through split_views.pixel(): one scale, one palette, feet aligned, a dark outline.

The imp and the magma golem are no longer in the game (the ember whelp and magma drake from tools/recolour.py took their
place), so they have no sprite set here, though their crops are kept.
"""
import sys, os, subprocess
import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from split_views import pixel  # noqa: E402

SRC = None   # SHEETS_DIR, set in main
PAD = 12
KEY = np.array([216, 34, 233], float)   # the magenta of mons.jpg
# view crops on the checkerboard sheets: name -> (sheet, (x0, y0, x1, y1)); NAME_k is the k-th figure of that row, left to right
CROPS = {
    'drake_0': ('mons1', (77, 10, 177, 129)),
    'drake_1': ('mons1', (333, 10, 459, 127)),
    'drake_2': ('mons1', (586, 10, 693, 133)),
    'golem_0': ('mons2', (128, 12, 331, 187)),
    'golem_1': ('mons2', (397, 12, 484, 188)),
    'golem_2': ('mons2', (556, 12, 744, 186)),
    'vampire_0': ('mons2', (182, 200, 283, 368)),
    'vampire_2': ('mons2', (595, 200, 693, 367)),
    'vampire_3': ('mons2', (885, 200, 953, 367)),
    'magma_0': ('mons2', (153, 370, 325, 550)),
    'magma_3': ('mons2', (720, 374, 830, 550)),
    'magma_4': ('mons2', (862, 374, 975, 550)),
    'rat_0': ('mons3', (178, 14, 291, 185)),
    'rat_1': ('mons3', (314, 14, 544, 185)),
    'rat_2': ('mons3', (600, 14, 705, 190)),
    'imp_0': ('mons3', (177, 198, 291, 369)),
    'imp_3': ('mons3', (885, 198, 965, 371)),
    'imp_1': ('mons3', (361, 198, 475, 371)),
    'spider_0': ('mons3', (113, 392, 347, 549)),
    'spider_1': ('mons3', (349, 398, 518, 549)),
    'spider_2': ('mons3', (528, 400, 766, 543)),
    'imp_2': ('mons3', (594, 198, 706, 368)),
    'magma_2': ('mons2', (531, 374, 678, 550)),
}

# figure boxes on the flat-magenta sheets, left to right and top to bottom: mons4 rat, imp, spider (front, side facing left,
# back, side facing right); mons5 golem, vampire, magma golem (six turns each); mons6 swamp whelp, black wolf, woad raider
FLAT = {'mons4': [(71, 31, 171, 164), (271, 21, 512, 166), (573, 21, 669, 185), (776, 21, 1017, 166), (52, 197, 190, 373), (302, 193, 410, 374),
              (559, 197, 696, 372), (868, 194, 974, 375), (17, 396, 251, 555), (298, 409, 469, 557), (525, 424, 765, 549), (816, 409, 987, 557)],
       'mons5': [(22, 20, 179, 182), (231, 16, 299, 181), (350, 16, 510, 181), (539, 16, 692, 180), (720, 16, 876, 180), (913, 16, 981, 181),
              (58, 207, 147, 368), (229, 207, 292, 369), (390, 206, 473, 369), (571, 208, 661, 369), (753, 207, 842, 369), (920, 207, 983, 369),
              (29, 398, 175, 558), (231, 398, 307, 562), (397, 398, 474, 561), (543, 398, 690, 556), (724, 398, 870, 556), (917, 398, 993, 562)],
       'mons6': [(66, 15, 210, 181), (290, 14, 517, 183), (569, 18, 715, 181), (776, 15, 1003, 183), (75, 208, 189, 378), (274, 204, 487, 380),
              (587, 202, 713, 382), (783, 204, 1006, 379), (21, 405, 196, 562), (297, 406, 443, 565), (570, 406, 747, 562), (852, 406, 995, 564)]}

def run_mask(src, box, out):
    """BiRefNet mask of one crop (or the whole sheet when box is None), run in its own process."""
    subprocess.run([sys.executable, os.path.abspath(__file__), '--mask', src, out] + ([str(v) for v in box] if box else []), check=True)


def mask_crop(name):
    sheet, box = CROPS[name]; p = f'{SRC}/masks/{name}_m.png'
    if not os.path.exists(p): run_mask(f'{SRC}/{sheet}.jpg', box, p)
    return p


def mask_sheet(sheet):
    p = f'{SRC}/masks/sheet_{sheet}.png'
    if not os.path.exists(p): run_mask(f'{SRC}/{sheet}.jpg', None, p)
    return p


def load(sheet, box, pad=PAD):
    x0, y0, x1, y1 = box
    return np.array(Image.open(f'{SRC}/{sheet}.jpg').convert('RGB').crop((x0 - pad, y0 - pad, x1 + pad, y1 + pad))).astype(float)


def checker_levels(sheet):
    a = np.array(Image.open(f'{SRC}/{sheet}.jpg').convert('RGB')).astype(float)
    m = np.array(Image.open(mask_sheet(sheet)).convert('L')) > 30
    far = ~ndimage.binary_dilation(m, iterations=25)
    L = a[far].mean(1)
    lo, hi = np.percentile(L, 20), np.percentile(L, 80)
    for _ in range(10):   # two-means on brightness
        c = np.abs(L - lo) < np.abs(L - hi); lo, hi = L[c].mean(), L[~c].mean()
    return lo, hi


def nearest_inside(mask):
    """For every pixel, the (y, x) of the nearest pixel inside mask."""
    _, idx = ndimage.distance_transform_edt(~mask, return_indices=True)
    return idx


def tidy(B, keep_small=None, hole_ok=None):
    """Fill enclosed holes that are not background (and pinholes), drop specks."""
    lab, n = ndimage.label(~B)
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    for i in range(1, n + 1):
        if i in border: continue
        h = lab == i
        if h.sum() < 6 or (hole_ok is not None and hole_ok[h].mean() >= 0.5): B |= h   # a hole showing background stays a hole
    lab, n = ndimage.label(B)
    if n > 1:
        sizes = ndimage.sum(B, lab, range(1, n + 1)); big = int(np.argmax(sizes)) + 1
        near = ndimage.distance_transform_edt(lab != big) <= 20
        edge = np.zeros_like(B); edge[[0, -1], :] = True; edge[:, [0, -1]] = True
        for i, sz in enumerate(sizes, 1):
            if i == big: continue
            part = lab == i
            flame = keep_small is not None and keep_small[part].any() and sz >= 6 and (part & near).any()
            if (part & edge).any() or (sz < 0.02 * sizes.max() and not flame): B[part] = False
    return B


def cut_checker(name):
    sheet, box = CROPS[name]
    a = load(sheet, box)
    h, w = a.shape[:2]
    Mc = np.array(Image.open(mask_crop(name)).convert('L')).astype(float) / 255
    x0, y0, x1, y1 = box
    Ms = np.array(Image.open(mask_sheet(sheet)).convert('L').crop((x0 - PAD, y0 - PAD, x1 + PAD, y1 + PAD))).astype(float) / 255
    M = np.maximum(Mc, Ms)
    chroma = a.max(2) - a.min(2); L = a.mean(2)
    core = M > 0.5
    lo, hi = checker_levels(sheet)
    near = ndimage.distance_transform_edt(~core) <= 30
    hot = (chroma > 70) & near                                   # flames and glows the mask let go
    for _ in range(2): hot |= ndimage.binary_dilation(hot) & (chroma > 35)
    B = core | hot
    checkerish = (chroma < 14) & ((np.abs(L - lo) < 22) | (np.abs(L - hi) < 22))
    B &= ~(checkerish & (M < 0.85) & ~hot)                       # soft rim that is really background
    B = tidy(B, keep_small=hot, hole_ok=~checkerish)
    # edge colours: a rim pixel that is a blend of the figure (just inside) and a checker grey is mostly background (dropped)
    # or partly background (takes the figure's colour)
    for _ in range(2):
        inner = ndimage.binary_erosion(B, iterations=3)
        if not inner.any(): break
        dist, (iy, ix) = ndimage.distance_transform_edt(~inner, return_indices=True); ins = a[iy, ix]
        rim = B & ~inner & ~hot & (dist <= 4)                         # thin parts (horns, flames) have no inside to compare with
        best_t = np.ones(B.shape); best_r = np.full(B.shape, 1e9)
        for k in (lo, hi):
            d = ins - k; dd = (d * d).sum(2)
            t = np.clip(((a - k) * d).sum(2) / np.maximum(dd, 1), 0, 1)
            r = np.sqrt(((a - k - t[..., None] * d) ** 2).sum(2))
            ok = (dd > 30 ** 2) & (r < best_r)
            best_t = np.where(ok, t, best_t); best_r = np.where(ok, r, best_r)
        mixed = rim & (best_r < 14)
        B &= ~(mixed & (best_t < 0.45))
        B &= ~(rim & checkerish & (np.abs(a - ins).sum(2) > 90))    # plain checker grey beside a figure of another colour
        fix = mixed & (best_t >= 0.45) & (best_t < 0.92)
        a[fix] = ins[fix]
        B = tidy(B, keep_small=hot, hole_ok=~checkerish)
    # glowing edges (flames, lava): unmix the checker grey against the nearest strongly coloured pixel
    strong = B & (chroma > 90)
    if strong.any():
        dist, (iy, ix) = ndimage.distance_transform_edt(~strong, return_indices=True); S = a[iy, ix]
        rim = B & ~ndimage.binary_erosion(B, iterations=2) & ~strong & (dist <= 4) & (chroma > 20)
        best_t = np.ones(B.shape); best_r = np.full(B.shape, 1e9)
        for k in (lo, hi):
            d = S - k; dd = (d * d).sum(2)
            t = np.clip(((a - k) * d).sum(2) / np.maximum(dd, 1), 0, 1)
            r = np.sqrt(((a - k - t[..., None] * d) ** 2).sum(2))
            ok = (dd > 40 ** 2) & (r < best_r)
            best_t = np.where(ok, t, best_t); best_r = np.where(ok, r, best_r)
        mixed = rim & (best_r < 30)
        B &= ~(mixed & (best_t < 0.4))
        fix = mixed & (best_t >= 0.4) & (best_t < 0.95)
        a[fix] = S[fix]
        B = tidy(B, keep_small=hot, hole_ok=~checkerish)
    return rgba(a, B)


def cut_magenta(box):
    a = load('mons', box, pad=6)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mag = np.minimum(r, b) - g                                    # about 182 for the key, near 0 for monster colours
    al = np.clip(1 - (mag - 10) / 165, 0, 1)                      # mixing with the key is close to linear in this
    keyish = mag > 120
    B = tidy(al >= 0.5, hole_ok=~keyish)
    band = B & ~ndimage.binary_erosion(B, iterations=2)
    aa = np.clip(al, 0.3, 1)[..., None]
    f = np.clip((a - (1 - aa) * KEY) / aa, 0, 255)                # unmix the key from the soft rim only
    a = np.where(band[..., None], f, a)
    deep = ndimage.binary_erosion(B, iterations=6)
    if deep.any():    # JPEG colour bleed: a pink cast near the edge that the colour further inside does not have
        iy, ix = nearest_inside(deep); ins = a[iy, ix]
        cast = lambda c: np.maximum(np.minimum(c[..., 0], c[..., 2]) - c[..., 1], 0)
        extra = np.where(B & ~deep, np.maximum(cast(a) - cast(ins) - 4, 0), 0)
        a[..., 0] -= extra; a[..., 2] -= extra
    inner = ndimage.binary_erosion(B, iterations=2)
    if inner.any():   # any rim pixel that is still pink takes the colour just inside
        iy, ix = nearest_inside(inner); ins = a[iy, ix]
        r, g, b = a[..., 0], a[..., 1], a[..., 2]
        pink = band & (np.minimum(r, b) - g > 30) & (np.abs(a - ins).sum(2) > 40)
        a[pink] = ins[pink]
    return rgba(a, B)


def rgba(a, B):
    out = np.dstack([np.clip(a, 0, 255), B * 255.0]).astype(np.uint8)
    im = Image.fromarray(out, 'RGBA')
    return im.crop(im.getbbox())



def cut_flat(sheet, k, pad=14, keep_bits=False, unpink=False):
    """The k-th figure of a flat-magenta sheet (pure magenta, with a darker magenta drop shadow under each figure)."""
    x0, y0, x1, y1 = FLAT[sheet][k]
    im = Image.open(f'{SRC}/{sheet}.jpg').convert('RGB')
    a = np.array(im.crop((x0 - pad, y0 - pad, x1 + pad, y1 + pad))).astype(float)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    cast = lambda c: np.maximum(np.minimum(c[..., 0], c[..., 2]) - c[..., 1], 0)
    ratio = cast(a) / np.maximum(a.max(2), 1)                      # 1 for the magenta and its purple shadow, ~0 for the monsters
    bgish = ratio > 0.5
    chroma = a.max(2) - a.min(2)
    hot = ~bgish & (chroma > 90) & (r > b + 40)                    # flames and lava (not magenta-ish)
    keep = ~bgish if keep_bits else hot                            # small pieces near the body to keep (flames, puffs of breath)
    B = tidy(~bgish, keep_small=keep, hole_ok=~bgish)
    # rim: unmix the local background (magenta or its shadow) against the figure's colour just inside
    deep = ndimage.binary_erosion(B, iterations=3)
    if deep.any():
        dist, (iy, ix) = ndimage.distance_transform_edt(~deep, return_indices=True); I = a[iy, ix]
        _, (ky, kx) = ndimage.distance_transform_edt(B, return_indices=True); K = a[ky, kx]
        rim = B & ~deep & (dist <= 4)
        d = I - K; dd = (d * d).sum(2)
        t = np.clip(((a - K) * d).sum(2) / np.maximum(dd, 1), 0, 1)
        res = np.sqrt(((a - K - t[..., None] * d) ** 2).sum(2))
        mixed = rim & (res < 30) & (dd > 40 ** 2)
        B &= ~(mixed & (t < 0.45))
        fix = mixed & (t >= 0.45) & (t < 0.97)
        a[fix] = I[fix]
        extra = np.where(rim, np.maximum(cast(a) - cast(I) - 6, 0), 0)   # any pink cast left that the inside lacks
        a[..., 0] -= extra; a[..., 2] -= extra
        B = tidy(B, keep_small=keep, hole_ok=~bgish)
    if unpink:   # nothing on this monster is pink or purple: any magenta cast is the background showing through (smoke, wing edges)
        c = cast(a); a[..., 0] -= c; a[..., 2] -= c
    return rgba(a, B)

RY = [(8, 151), (157, 298), (303, 430), (440, 566)]
CX = [[(56, 127), (214, 309), (393, 479), (557, 637), (724, 808), (898, 983)], [(39, 146), (212, 308), (381, 479), (550, 649), (713, 822), (912, 969)],
      [(39, 142), (222, 319), (380, 481), (547, 649), (722, 815), (882, 978)], [(31, 151), (201, 321), (371, 490), (540, 659), (710, 828), (879, 999)]]
ROW = {'skeleton': 0, 'orc': 1, 'mimic': 2, 'slime': 3}


def mag(n, c):
    r = ROW[n]; x0, x1 = CX[r][c]; y0, y1 = RY[r]
    return cut_magenta((x0 - 4, y0, x1 + 4, y1))


def F(im): return im.transpose(Image.FLIP_LEFT_RIGHT)


C = cut_checker
SETS = {
    'slime': (92, lambda: dict(f=mag('slime', 0), s=mag('slime', 5), b=mag('slime', 4))),
    'orc': (104, lambda: dict(f=mag('orc', 0), s=F(mag('orc', 5)), b=mag('orc', 4))),
    'skeleton': (108, lambda: dict(f=mag('skeleton', 0), s=F(mag('skeleton', 5)), b=mag('skeleton', 4))),
    'spider': (100, lambda: dict(f=C('spider_0'), s=C('spider_1'), b=C('spider_2'))),
    'golem': (120, lambda: dict(f=C('golem_0'), s=C('golem_1'), b=C('golem_2'))),
    'drake': (112, lambda: dict(f=C('drake_0'), s=C('drake_1'), b=C('drake_2'))),
    'vampire': (116, lambda: dict(f=C('vampire_0'), s=F(C('vampire_3')), b=C('vampire_2'))),
    'whelp': (96, lambda: dict(f=cut_flat('mons6', 0, keep_bits=True, unpink=True), s=cut_flat('mons6', 1, keep_bits=True, unpink=True),
                               b=cut_flat('mons6', 2, keep_bits=True, unpink=True))),
    'woad': (106, lambda: dict(f=cut_flat('mons6', 8), s=cut_flat('mons6', 11), b=cut_flat('mons6', 10))),
}

if __name__ == '__main__':
    if sys.argv[1] == '--mask':
        from rembg import remove, new_session
        src, out, box = sys.argv[2], sys.argv[3], [int(v) for v in sys.argv[4:]]
        im = Image.open(src).convert('RGB')
        if box: im = im.crop((box[0] - PAD, box[1] - PAD, box[2] + PAD, box[3] + PAD))
        remove(im, session=new_session('birefnet-general'), only_mask=True).save(out)
        sys.exit()
    args = sys.argv[1:]; out = os.path.join(HERE, '..', 'assets')
    if '--out' in args: i = args.index('--out'); out = args[i + 1]; del args[i:i + 2]
    SRC = os.path.abspath(args[0]); only = args[1:] or list(SETS)
    os.makedirs(f'{SRC}/masks', exist_ok=True); os.makedirs(out, exist_ok=True)
    for n in only:
        size, mk = SETS[n]
        px = pixel(mk(), size)
        px['f'].save(f'{out}/{n}.png'); px['s'].save(f'{out}/{n}_s.png'); px['b'].save(f'{out}/{n}_b.png')
        if 'c' in px: px['c'].save(f'{out}/{n}_c.png')
        print('made', n)
