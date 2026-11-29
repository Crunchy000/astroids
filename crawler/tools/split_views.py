"""Turn a monster seen from several sides into matching sprites: front, side (facing right) and back.

pixel(views, size) takes cut-out views (PIL RGBA, background removed) and gives all of them one scale (set by the front view),
one shared palette, the same height with their feet aligned, and a dark outline that fades out over two pixels (see soften()),
so a monster stays the same size and colours whichever way it turns. The game shows NAME.png, NAME_s.png (mirrored for walking left) and NAME_b.png.

The monster art comes from multi-view sheets (front, three-quarter, side and back renders of blocky models). Each view was cut
out with rembg (isnet-general-use, or u2net where that kept more), mirrored where a side view faced left, and passed to pixel().
build()/sheet() below do the same for turnaround sheets painted on Colab: t_NAME_SEED_cut.png with three figures, picked in
picks.json as "t_NAME": "SEED/ORDER" (f front, s side facing right, S side facing left, b back; default "fsb").
"""
import sys, os, json
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pixelate import palette, outline, OUT   # noqa: E402

SIZES = {'rat': 90, 'slime': 92, 'orc': 104, 'skeleton': 108, 'spider': 110, 'golem': 120, 'mimic': 92, 'drake': 112, 'imp': 96, 'magma': 120, 'vampire': 116}
PICKS = json.load(open(os.path.join(HERE, 'picks.json')))


def components(alpha, k=4, grow=3):
    """Figures on the sheet: connected blobs of the (downscaled, slightly grown) alpha mask, largest first."""
    h, w = alpha.shape
    small = alpha[:h - h % k, :w - w % k].reshape(h // k, k, w // k, k).max(axis=(1, 3))
    m = small.copy()
    for _ in range(grow):   # grow so a staff or a tail joins its body
        g = m.copy(); g[1:] |= m[:-1]; g[:-1] |= m[1:]; g[:, 1:] |= m[:, :-1]; g[:, :-1] |= m[:, 1:]; m = g
    lab = np.zeros(m.shape, np.int32); n = 0; out = []
    for y0, x0 in zip(*np.nonzero(m)):
        if lab[y0, x0]: continue
        n += 1; st = [(y0, x0)]; lab[y0, x0] = n; pts = []
        while st:
            y, x = st.pop(); pts.append((y, x))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < m.shape[0] and 0 <= xx < m.shape[1] and m[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = n; st.append((yy, xx))
        ys, xs = zip(*pts)
        area = int(small[lab == n].sum())
        out.append(dict(id=n, area=area, box=(min(xs) * k, min(ys) * k, (max(xs) + 1) * k, (max(ys) + 1) * k)))
    full = np.kron(lab, np.ones((k, k), np.int32))
    full = np.pad(full, ((0, h - full.shape[0]), (0, w - full.shape[1])))
    return sorted(out, key=lambda c: -c['area']), full


def views(path, order='fsb'):
    im = Image.open(path).convert('RGBA'); a = np.array(im)
    alpha = a[:, :, 3] >= 100
    comps, lab = components(alpha)
    if len(comps) < 3 or comps[2]['area'] < comps[0]['area'] * 0.15: return None
    figs = sorted(comps[:3], key=lambda c: c['box'][0])
    out = {}
    for c, o in zip(figs, order):
        b = a.copy(); b[lab != c['id'], 3] = 0
        x0, y0, x1, y1 = c['box']; crop = Image.fromarray(b[y0:y1, x0:x1])
        bb = crop.getchannel('A').point(lambda v: 255 if v >= 100 else 0).getbbox()
        crop = crop.crop(bb)
        if o == 'S': crop = crop.transpose(Image.FLIP_LEFT_RIGHT); o = 's'
        out[o] = crop
    return out if set(out) == {'f', 's', 'b'} else None


def ring(a):
    """Pixels just outside the mask a (4-neighbours)."""
    o = np.zeros_like(a); o[1:] |= a[:-1]; o[:-1] |= a[1:]; o[:, 1:] |= a[:, :-1]; o[:, :-1] |= a[:, 1:]
    return o & ~a


def soften(im, mode='halo', line=(12, 8, 6)):
    """Soft edges, which the game blends into what is behind the monster. Adds a pixel left, right and on top (the feet stay
    on the bottom row). 'halo': the dark outline at 150/255 and a second dark ring at 60/255, so the outline fades over two
    pixels. 'fade': the monster's own outermost pixels at 175/255 and the outline at 85/255."""
    v = np.array(im.convert('RGBA')).astype(int); h, w = v.shape[:2]
    pad = np.zeros((h + 1, w + 2, 4), int); pad[1:, 1:-1] = v; v = pad
    a = v[..., 3] > 0
    edge_line = a & np.all(v[..., :3] == line, axis=2) & ring(~a)
    body = a & ~edge_line
    if mode == 'halo':
        v[edge_line, 3] = 150
        out2 = ring(a); out2[-1, :] = False; v[out2] = (*line, 60)
    elif mode == 'fade':
        v[body & ring(~body), 3] = 175; v[edge_line, 3] = 85
    return Image.fromarray(v.astype(np.uint8), 'RGBA')


def pixel(vs, size, soft='halo'):
    """One scale for all three views (from the front), a shared palette, feet aligned, outlined, edges softened."""
    f = vs['f']; k = min(size / f.width, size / f.height)
    sm = {o: v.resize((max(1, round(v.width * k)), max(1, round(v.height * k))), Image.BOX) for o, v in vs.items()}
    H = max(v.height for v in sm.values())
    strip = Image.new('RGBA', (sum(v.width + 4 for v in sm.values()), H), (0, 0, 0, 0)); x = 0; pos = {}
    for o, v in sm.items(): strip.paste(v, (x, H - v.height)); pos[o] = (x, v.width); x += v.width + 4
    strip = palette(strip, 32)
    res = {}
    for o, (x, w) in pos.items():
        v = strip.crop((x, 0, x + w, H))
        v = outline(v)
        pad = Image.new('RGBA', (w + 2, H + 1), (0, 0, 0, 0)); pad.paste(v, (1, 0)); res[o] = soften(pad, soft) if soft else pad
    return res


def pick(name):
    v = PICKS.get('t_' + name)
    if v is None: return None, 'fsb'
    s = str(v).split('/'); return s[0], (s[1] if len(s) > 1 else 'fsb')


def build(raw):
    made = []
    for name, size in SIZES.items():
        seed, order = pick(name)
        if seed is None: continue
        vs = views(os.path.join(raw, f't_{name}_{seed}_cut.png'), order)
        if not vs: print('could not split', name, seed); continue
        px = pixel(vs, size)
        px['f'].save(f'{OUT}/{name}.png'); px['s'].save(f'{OUT}/{name}_s.png'); px['b'].save(f'{OUT}/{name}_b.png')
        made.append(name)
    return made


def sheet(raw, out):
    rows = []
    for name, size in SIZES.items():
        seeds = sorted({f.split('_')[2] for f in os.listdir(raw) if f.startswith(f't_{name}_') and f.endswith('_cut.png')})
        if seeds: rows.append((name, size, seeds))
    W, R = 1500, 230
    img = Image.new('RGB', (W, R * len(rows)), (40, 34, 28)); d = ImageDraw.Draw(img)
    for r, (name, size, seeds) in enumerate(rows):
        y = r * R; d.text((4, y + 2), name, fill=(242, 193, 78))
        for k, s in enumerate(seeds[:3]):
            x = k * 500; d.text((x + 60, y + 2), s, fill=(255, 255, 255))
            raw_im = Image.open(os.path.join(raw, f't_{name}_{s}.png')).convert('RGB'); raw_im.thumbnail((240, 100))
            img.paste(raw_im, (x + 4, y + 16))
            vs = views(os.path.join(raw, f't_{name}_{s}_cut.png'))
            if not vs: d.text((x + 260, y + 60), 'no split', fill=(255, 90, 90)); continue
            px = pixel(vs, size); xx = x + 4
            for o in 'fsb':
                v = px[o]; sc = min(2, 105 / v.height); v = v.resize((int(v.width * sc), int(v.height * sc)), Image.NEAREST)
                img.paste(v, (xx, y + 120), v); d.text((xx, y + 120), o, fill=(255, 255, 255)); xx += v.width + 6
    img.save(out)


if __name__ == '__main__':
    raw = sys.argv[1]
    if '--sheet' in sys.argv: sheet(raw, sys.argv[sys.argv.index('--sheet') + 1])
    else: print('made', ' '.join(build(raw)))
