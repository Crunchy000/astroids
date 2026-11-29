"""Blocky gear icons, drawn from simple shapes on a 16x16 grid and doubled to 32x32.

    python crawler/tools/gear_icons.py [--sheet OUT.png]

Weapons come in five tiers (wood, stone, copper, iron, crystal) and armour in four (leather, copper, iron, crystal).
Each icon is one shape coloured with its tier's three shades (light, mid, dark), then given a dark outline.
Writes assets/g_sword0.png ... g_boots4.png.
"""
import os, sys, math
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets')
WOOD = ['#d2a86a', '#a5793f', '#6e4d25']
W_TIER = [WOOD, ['#c4c4c0', '#8f8f8b', '#5d5d5a'], ['#f8b886', '#dc8340', '#9c5326'], ['#ffffff', '#d3d8de', '#8e959e'], ['#e4ffff', '#5fe6f2', '#1f93a8']]
A_TIER = [None, ['#c99059', '#94612f', '#5f3e1d'], W_TIER[2], W_TIER[3], W_TIER[4]]
GRIP = ['#8a5a32', '#5c3a1e', '#3a2412']
STRING = '#efe8da'
OUTLINE = (18, 12, 9, 255)


def hexc(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) + (255,)


class Icon:
    def __init__(self):
        self.px = {}

    def put(self, x, y, c):
        if 0 <= x < 16 and 0 <= y < 16: self.px[(x, y)] = c

    def shade(self, cells, pal, light=lambda x, y: x + y):
        """Fill cells with a material: lighter towards the top-left, darker towards the bottom-right."""
        if not cells: return
        vals = [light(x, y) for x, y in cells]; lo, hi = min(vals), max(vals); span = max(1, hi - lo)
        for (x, y), v in zip(cells, vals):
            k = (v - lo) / span
            self.put(x, y, pal[0] if k < 0.3 else pal[2] if k > 0.78 else pal[1])

    def image(self, sparkle=False):
        im = Image.new('RGBA', (16, 16), (0, 0, 0, 0)); p = im.load()
        for (x, y), c in self.px.items(): p[x, y] = hexc(c)
        if sparkle:
            for x, y in sorted(self.px)[::7][:3]: p[x, y] = (255, 255, 255, 255)
        out = im.copy(); o = out.load()
        for y in range(16):
            for x in range(16):
                if p[x, y][3]: continue
                if any(0 <= x + dx < 16 and 0 <= y + dy < 16 and p[x + dx, y + dy][3] for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                    o[x, y] = OUTLINE
        return out.resize((32, 32), Image.NEAREST)


def diag(x0, y0, n):   # cells along the rising diagonal (up and to the right)
    return [(x0 + i, y0 - i) for i in range(n)]


def sword(t):
    ic = Icon(); pal = W_TIER[t]
    blade = [(x, y) for x in range(5, 14) for y in range(1, 11) if x + y in (15, 16) and 5 <= x <= 13 and y >= 2] + [(14, 1)]
    for x, y in blade: ic.put(x, y, pal[0] if x + y == 15 else pal[1])
    for x, y in [(x, y) for x in range(5, 14) for y in range(2, 11) if x + y == 17 and x >= 7]: ic.put(x, y, pal[2])
    guard = [(3, 8), (4, 9), (5, 10), (6, 11), (7, 12)]
    gp = WOOD if t == 0 else ['#e8c25a', '#b8902e', '#7a5c1a'] if t >= 3 else pal
    for i, (x, y) in enumerate(guard): ic.put(x, y, gp[0] if i < 2 else gp[1] if i < 4 else gp[2])
    for x, y in [(4, 11), (3, 12)]: ic.put(x, y, GRIP[0])
    for x, y in [(5, 12), (4, 12), (3, 13)]: ic.put(x, y, GRIP[1])
    ic.put(2, 13, gp[1]); ic.put(2, 14, gp[2]); ic.put(1, 14, gp[2])
    return ic.image(sparkle=t == 4)


def mace(t):
    ic = Icon(); pal = W_TIER[t]
    for x, y in diag(2, 14, 7): ic.put(x, y, GRIP[0] if t else WOOD[1]); ic.put(x + 1, y, GRIP[1] if t else WOOD[2])
    if t == 0:   # a knobbly club
        head = [(x, y) for x in range(7, 14) for y in range(2, 9) if (x - 10.2) ** 2 + (y - 5.2) ** 2 < 10.5]
        ic.shade(head, WOOD)
        for x, y in [(9, 3), (12, 6), (10, 7)]: ic.put(x, y, WOOD[2])
    else:
        head = [(x, y) for x in range(8, 13) for y in range(3, 8)]
        ic.shade(head, pal)
        for x, y in [(10, 1), (10, 2), (14, 5), (13, 5), (10, 9), (10, 8), (6, 5), (7, 5)]: ic.put(x, y, pal[2] if t != 4 else pal[0])
        if t == 4: ic.put(10, 5, '#ffffff')
    return ic.image(sparkle=t == 4)


def bow(t):
    ic = Icon(); pal = W_TIER[t]
    arc = []
    for i in range(60):
        a = math.pi + (math.pi / 2) * i / 59
        x, y = round(12.5 + 10 * math.cos(a)), round(12.5 + 10 * math.sin(a))
        if (x, y) not in arc: arc.append((x, y))
    for k, (x, y) in enumerate(arc):
        mid = abs(k - len(arc) / 2) < 2.2
        ic.put(x, y, GRIP[0] if mid else pal[1])
        if not mid: ic.put(x + 1, y + 1, pal[2] if t != 4 else pal[0])
    for i in range(1, 10): ic.put(3 + i, 12 - i, STRING)
    for x, y in (arc[0], arc[-1]): ic.put(x, y, pal[0])
    return ic.image(sparkle=t == 4)


def staff(t):
    ic = Icon(); pal = W_TIER[t]
    for x, y in diag(1, 15, 10): ic.put(x, y, WOOD[1]); ic.put(x + 1, y, WOOD[2])
    if t == 0:   # a curled wooden top
        for x, y in [(10, 6), (11, 5), (12, 4), (12, 3), (11, 2), (10, 2), (9, 3), (9, 4)]: ic.put(x, y, WOOD[0] if y < 4 else WOOD[1])
    else:
        orb = [(x, y) for x in range(9, 16) for y in range(0, 7) if (x - 12) ** 2 + (y - 3) ** 2 <= 6.5]
        ic.shade(orb, ['#cfe2ff', '#5b8fe8', '#2b4c9a'] if t == 3 else pal)   # the iron staff holds a blue gem
        ic.put(11, 2, '#ffffff')
        for x, y in [(10, 6), (9, 6), (10, 5)]: ic.put(x, y, '#b8902e' if t >= 3 else WOOD[2])
    return ic.image(sparkle=t == 4)


def helm(t):
    ic = Icon(); pal = A_TIER[t]
    cells = []
    for y in range(2, 13):
        for x in range(2, 14):
            top = y == 2 and 4 <= x <= 11 or y == 3 and 3 <= x <= 12 or 4 <= y <= 7
            face = y >= 8 and 5 <= x <= 10
            cheek = y >= 8 and (x <= 4 or x >= 11) and y <= (9 if t == 1 else 12)
            if top or (cheek and not face): cells.append((x, y))
    ic.shade(cells, pal)
    for x in range(2, 14): ic.put(x, 7, pal[2])   # brim
    if t >= 3:
        for y in (8, 9, 10): ic.put(7, y, pal[1]); ic.put(8, y, pal[2])   # nose guard
    if t == 2:
        for x in range(6, 10): ic.put(x, 1, pal[1])   # crest
    return ic.image(sparkle=t == 4)


def chest(t):
    ic = Icon(); pal = A_TIER[t]
    cells = []
    for y in range(2, 15):
        for x in range(1, 15):
            shoulder = 2 <= y <= 5 and (1 <= x <= 5 or 10 <= x <= 14)
            body = 4 <= y <= 14 and 3 <= x <= 12
            neck = y <= 4 and 6 <= x <= 9
            if (shoulder or body) and not neck: cells.append((x, y))
    ic.shade(cells, pal)
    if t == 1:
        for y in range(6, 14, 2): ic.put(7, y, pal[2]); ic.put(8, y + 1, pal[2])   # laces
    else:
        for x in range(4, 12): ic.put(x, 9, pal[2])
        for y in range(5, 14): ic.put(7, y, pal[0] if y < 9 else pal[1])
    return ic.image(sparkle=t == 4)


def legs(t):
    ic = Icon(); pal = A_TIER[t]
    cells = [(x, y) for y in range(2, 15) for x in range(3, 13) if y <= 5 or x <= 6 or x >= 9]
    ic.shade(cells, pal)
    for x in range(3, 13): ic.put(x, 2, pal[2] if t > 1 else GRIP[1])   # waistband
    if t > 1:
        for x in (3, 4, 5, 6, 9, 10, 11, 12): ic.put(x, 9, pal[2])   # knee plates
    return ic.image(sparkle=t == 4)


def boots(t):
    ic = Icon(); pal = A_TIER[t]
    cells = []
    for ox, oy in ((1, 5), (8, 6)):
        cells += [(ox + x, oy + y) for y in range(0, 9) for x in range(0, 7) if (x <= 3 and y <= 6) or (y >= 6)]
    ic.shade(cells, pal)
    for ox, oy in ((1, 5), (8, 6)):
        for x in range(0, 7): ic.put(ox + x, oy + 8, pal[2] if t > 1 else GRIP[2])   # sole
        for x in range(0, 4): ic.put(ox + x, oy, pal[0])   # cuff
    return ic.image(sparkle=t == 4)


def build():
    made = {}
    for k, f in (('sword', sword), ('mace', mace), ('bow', bow), ('staff', staff)):
        for t in range(5): made[f'g_{k}{t}'] = f(t)
    for k, f in (('helm', helm), ('chest', chest), ('legs', legs), ('boots', boots)):
        for t in range(1, 5): made[f'g_{k}{t}'] = f(t)
    return made


if __name__ == '__main__':
    made = build()
    if '--sheet' in sys.argv:
        out = sys.argv[sys.argv.index('--sheet') + 1]
        sheet = Image.new('RGBA', (5 * 112, 8 * 112), (40, 34, 28, 255))
        rows = ['sword', 'mace', 'bow', 'staff', 'helm', 'chest', 'legs', 'boots']
        for r, k in enumerate(rows):
            for t in range(5):
                n = f'g_{k}{t}'
                if n in made: sheet.alpha_composite(made[n].resize((96, 96), Image.NEAREST), (t * 112 + 8, r * 112 + 8))
        sheet.save(out)
    else:
        for n, im in made.items(): im.save(os.path.join(OUT, n + '.png'))
        print('made', len(made))
