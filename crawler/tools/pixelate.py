"""Turn the Colab paintings (1024 px, SDXL + pixel-art LoRA) into the game's small, true pixel-art PNGs.

    python crawler/tools/pixelate.py RAW_DIR [--sheet OUT.png]

RAW_DIR holds NAME_SEED.png (and NAME_SEED_cut.png with the background removed). PICKS chooses the seed for each asset.
Textures are box-downscaled to 64x64 (seamless stays seamless, 1024 / 64 = 16) and reduced to a small palette;
sprites are cropped to their outline, scaled, given hard alpha and a palette; decals are placed on a 64x64 wall tile.
"""
import sys, os
from PIL import Image, ImageDraw

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets')
TEXTURES = ['stone', 'moss', 'crypt', 'bones', 'ember', 'obsidian', 'floor1', 'floor2', 'floor3', 'ceil1', 'ceil2', 'ceil3',
            'door_wood', 'door_iron', 'stairs', 'stairs_up']
MONSTERS = {'rat': 80, 'ooze': 80, 'goblin': 96, 'skeleton': 104, 'spider': 96, 'shambler': 112, 'imp': 88, 'knight': 112, 'lich': 128}
ITEMS = ['heal', 'mana', 'ration', 'iron_key', 'bone_key', 'ember_key', 'chain_shirt', 'runed_sword', 'yew_bow', 'ward_amulet',
         'scroll_flame', 'scroll_mend', 'sun_rune', 'gold', 'everflame', 'w_sword', 'w_bow', 'w_mace', 'w_staff', 's_guard', 's_aim', 's_heal', 's_fire']
# decal name -> (max width, max height, anchor: centre x, bottom y) on the 64x64 wall tile
DECALS = {'torch': (24, 40, 32, 46), 'banner': (30, 50, 32, 54), 'fountain': (46, 40, 32, 62), 'lever': (24, 30, 32, 44),
          'niche': (40, 46, 32, 56), 'plaque': (40, 30, 32, 42), 'grate': (32, 32, 32, 58), 'chains': (34, 40, 32, 44), 'skulls': (40, 26, 32, 63)}
PORTRAITS = ['p_fighter', 'p_cleric', 'p_ranger', 'p_mage']
import json
PICKS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'picks.json')))   # name -> seed; else the first seed


def palette(im, n):
    """Reduce colours without dithering, keeping hard alpha."""
    if im.mode == 'RGBA':
        a = im.getchannel('A').point(lambda v: 255 if v >= 128 else 0)
        q = im.convert('RGB').quantize(colors=n, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert('RGB')
        q.putalpha(a)
        return q
    return im.convert('RGB').quantize(colors=n, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert('RGB')


def find(raw, name, cut=False):
    seeds = sorted(int(f[len(name) + 1:].split('_')[0].split('.')[0]) for f in os.listdir(raw)
                   if f.startswith(name + '_') and f[len(name) + 1:].split('_')[0].split('.')[0].isdigit())
    if not seeds and not isinstance(PICKS.get(name), str): return None
    s = PICKS.get(name, seeds[0] if seeds else None)
    if isinstance(s, str): name, s = s.split(':')   # "other_asset:seed" reuses another painting
    p = os.path.join(raw, f'{name}_{s}{"_cut" if cut else ""}.png')
    return p if os.path.exists(p) else None


def cutout(path):
    im = Image.open(path).convert('RGBA')
    a = im.getchannel('A').point(lambda v: 255 if v >= 100 else 0)
    box = a.getbbox()
    return im.crop(box) if box else im


def fit(im, mw, mh):
    k = min(mw / im.width, mh / im.height)
    w, h = max(1, round(im.width * k)), max(1, round(im.height * k))
    return im.resize((w, h), Image.BOX if k < 1 else Image.NEAREST)


def outline(im, color=(12, 8, 6, 255)):
    """1-pixel dark outline around the sprite so it reads against dark walls."""
    a = im.getchannel('A'); px = a.load(); w, h = im.size
    out = im.copy(); op = out.load()
    for y in range(h):
        for x in range(w):
            if px[x, y]: continue
            if any(0 <= x + dx < w and 0 <= y + dy < h and px[x + dx, y + dy] for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                op[x, y] = color
    return out


def build(raw):
    os.makedirs(OUT, exist_ok=True)
    made = []
    for n in TEXTURES:
        p = find(raw, n)
        if not p: continue
        im = Image.open(p).convert('RGB').resize((64, 64), Image.BOX)
        palette(im, 32).save(f'{OUT}/{n}.png'); made.append(n)
    for n, size in MONSTERS.items():
        p = find(raw, n, cut=True)
        if not p: continue
        im = fit(cutout(p), size, size)
        im = outline(palette(im, 32))
        pad = Image.new('RGBA', (im.width + 2, im.height + 1), (0, 0, 0, 0)); pad.paste(im, (1, 0))
        pad.save(f'{OUT}/{n}.png'); made.append(n)
    for n in ITEMS:
        p = find(raw, n, cut=True)
        if not p: continue
        im = outline(palette(fit(cutout(p), 30, 30), 20))
        sq = Image.new('RGBA', (32, 32), (0, 0, 0, 0)); sq.paste(im, ((32 - im.width) // 2, (32 - im.height) // 2))
        sq.save(f'{OUT}/{n}.png'); made.append(n)
    for n, (mw, mh, cx, by) in DECALS.items():
        p = find(raw, n, cut=True)
        if not p: continue
        im = palette(fit(cutout(p), mw, mh), 24)   # no outline: decals sit on the wall
        tile = Image.new('RGBA', (64, 64), (0, 0, 0, 0)); tile.paste(im, (cx - im.width // 2, by - im.height), im)
        tile.save(f'{OUT}/{n}.png'); made.append(n)
    for n in PORTRAITS:
        p = find(raw, n)
        if not p: continue
        im = Image.open(p).convert('RGB'); s = min(im.size); m = int(s * 0.08)
        im = im.crop(((im.width - s) // 2 + m, m, (im.width + s) // 2 - m, s - m)).resize((64, 64), Image.BOX)
        palette(im, 40).save(f'{OUT}/{n}.png'); made.append(n)
    p = find(raw, 'title')
    if p:
        im = Image.open(p).convert('RGB').resize((192, 336), Image.BOX)
        palette(im, 48).save(f'{OUT}/title.png'); made.append('title')
    return made


def sheet(raw, out):
    """Every seed of every asset, raw and pixelated side by side, to pick from."""
    names = sorted({f.rsplit('_', 1)[0] if not f.endswith('_cut.png') else f.rsplit('_', 2)[0] for f in os.listdir(raw) if f.endswith('.png')})
    rows = []
    for n in names:
        seeds = sorted({int(f[len(n) + 1:].split('_')[0].split('.')[0]) for f in os.listdir(raw)
                        if f.startswith(n + '_') and f[len(n) + 1:].split('_')[0].split('.')[0].isdigit()})
        if seeds: rows.append((n, seeds))
    S = 160; W = 6 * S
    img = Image.new('RGB', (W, len(rows) * (S + 16)), (24, 20, 16)); d = ImageDraw.Draw(img)
    for r, (n, seeds) in enumerate(rows):
        y = r * (S + 16); d.text((4, y + 2), n, fill=(242, 193, 78))
        for k, s in enumerate(seeds[:3]):
            src = Image.open(os.path.join(raw, f'{n}_{s}.png')).convert('RGB').resize((S, S))
            img.paste(src, (k * 2 * S, y + 16)); d.text((k * 2 * S + 4, y + 18), str(s), fill=(255, 255, 255))
            cp = os.path.join(raw, f'{n}_{s}_cut.png')
            if os.path.exists(cp):
                c = cutout(cp); c = palette(fit(c, 64, 64), 32)
            else:
                c = palette(Image.open(os.path.join(raw, f'{n}_{s}.png')).convert('RGB').resize((64, 64), Image.BOX), 32)
            bg = Image.new('RGBA', (S, S), (60, 50, 40, 255)); c = c.convert('RGBA').resize((c.width * S // max(c.size), c.height * S // max(c.size)), Image.NEAREST)
            bg.alpha_composite(c, ((S - c.width) // 2, (S - c.height) // 2)); img.paste(bg.convert('RGB'), ((k * 2 + 1) * S, y + 16))
    img.save(out)


if __name__ == '__main__':
    raw = sys.argv[1]
    if '--sheet' in sys.argv: sheet(raw, sys.argv[sys.argv.index('--sheet') + 1])
    else: print('made', ' '.join(build(raw)))
