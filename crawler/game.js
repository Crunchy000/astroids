// Lanternfall: a first-person, step-and-turn dungeon crawler.
// Software-rendered on a small canvas (textured walls, floors, ceilings, torch light and billboard sprites),
// real-time monsters on a grid, a party of four with weapon and skill buttons, and touch-first controls.
'use strict';
(() => {
const VW = 192, VH = 160, FOV = 0.75, P = VW / (2 * FOV), CAMZ = 0.5, BACK = 0.42, TS = 64;
const DX = [0, 1, 0, -1], DY = [-1, 0, 1, 0], DIRN = ['N', 'E', 'S', 'W'];
const $ = id => document.getElementById(id);
const rnd = (a, b) => a + Math.floor(Math.random() * (b - a + 1));
const clamp = (v, a, b) => v < a ? a : v > b ? b : v;

// ---------------------------------------------------------------- content
const ITEMS = {
  heal: { name: 'Healing draught', desc: 'Restores 30 health to one hero.', use: 'hero' },
  mana: { name: 'Mana draught', desc: 'Restores 18 mana to Oswin or Ilsa.', use: 'caster' },
  ration: { name: 'Trail ration', desc: 'Bread and hard cheese. Everyone regains 12 health.', use: 'party' },
  iron_key: { name: 'Iron key', desc: 'Opens a locked door in the Old Cellars.', key: true },
  bone_key: { name: 'Bone key', desc: 'Opens a locked door in the Bone Halls.', key: true },
  ember_key: { name: 'Ember key', desc: 'Opens the door of the Ember Sanctum.', key: true },
  chain_shirt: { name: 'Chain shirt', desc: 'Armour for whoever stands at the front. Party armour +1.', use: 'wear' },
  ward_amulet: { name: 'Warding amulet', desc: 'Party armour +1, and Oswin and Ilsa gain 6 mana.', use: 'wear' },
  runed_sword: { name: 'Runed sword', desc: 'For Brann. Sword damage becomes 9 to 14.', use: 'equip', hero: 0 },
  yew_bow: { name: 'Yew longbow', desc: 'For Sylka. Bow and aimed shots hit much harder.', use: 'equip', hero: 2 },
  scroll_flame: { name: 'Scroll of flame', desc: 'Read it to burn whatever stands in front of you for 24 to 34.', use: 'read' },
  scroll_mend: { name: 'Scroll of mending', desc: 'Read it to heal the whole party for 25 and raise the fallen.', use: 'read' },
  sun_rune: { name: 'Sun rune', desc: 'A heavy golden disc. Something in these halls is shaped to hold it.' },
  gold: { name: 'Gold coins', desc: 'Treasure. Brindle will remember your generosity.', gold: true },
  everflame: { name: 'The Everflame', desc: 'The lantern of Brindle, burning bright again.' },
};
const MONSTERS = {
  rat: { name: 'Tunnel rat', hp: 11, dmg: [1, 4], atk: 1.2, move: 0.7, xp: 4, h: 0.42 },
  ooze: { name: 'Bog ooze', hp: 26, dmg: [2, 6], atk: 1.7, move: 1.6, xp: 9, h: 0.55 },
  goblin: { name: 'Mire goblin', hp: 20, dmg: [3, 6], atk: 1.3, move: 0.95, xp: 10, h: 0.75, drop: 0.3 },
  skeleton: { name: 'Bone sentry', hp: 38, dmg: [4, 9], atk: 1.4, move: 1.1, xp: 16, h: 0.92, armor: 1, drop: 0.25 },
  spider: { name: 'Crypt spider', hp: 26, dmg: [4, 8], atk: 1.0, move: 0.6, xp: 14, h: 0.5 },
  shambler: { name: 'Spore shambler', hp: 60, dmg: [6, 12], atk: 1.9, move: 1.7, xp: 24, h: 0.95, drop: 0.4 },
  imp: { name: 'Ember imp', hp: 32, dmg: [5, 9], atk: 1.1, move: 0.65, xp: 20, h: 0.55, fly: 0.25 },
  knight: { name: 'Grave knight', hp: 95, dmg: [8, 14], atk: 1.6, move: 1.3, xp: 40, h: 1.0, armor: 2, drop: 0.5 },
  lich: { name: 'The Ashen Lich', hp: 340, dmg: [10, 17], atk: 1.4, move: 1.6, xp: 0, h: 1.05, armor: 2, boss: true, ranged: 4.2, fly: 0.04 },
};
const HEROES = [
  { name: 'Brann', cls: 'Fighter', pic: 'p_fighter', hp: 44, mp: 0, front: true,
    acts: [{ id: 'melee', icon: 'w_sword', label: 'Sword', cd: 1.1, dmg: [5, 9] }, { id: 'guard', icon: 's_guard', label: 'Guard', cd: 14 }] },
  { name: 'Oswin', cls: 'Cleric', pic: 'p_cleric', hp: 36, mp: 20, front: true,
    acts: [{ id: 'melee', icon: 'w_mace', label: 'Mace', cd: 1.2, dmg: [3, 7] }, { id: 'heal', icon: 's_heal', label: 'Heal', cd: 2.5, mp: 6 }] },
  { name: 'Sylka', cls: 'Ranger', pic: 'p_ranger', hp: 32, mp: 0,
    acts: [{ id: 'shoot', icon: 'w_bow', label: 'Bow', cd: 1.3, dmg: [4, 7] }, { id: 'aimed', icon: 's_aim', label: 'Aimed shot', cd: 9, dmg: [10, 16] }] },
  { name: 'Ilsa', cls: 'Mage', pic: 'p_mage', hp: 24, mp: 26,
    acts: [{ id: 'shoot', icon: 'w_staff', label: 'Spark', cd: 1.4, dmg: [2, 5] }, { id: 'fire', icon: 's_fire', label: 'Firebolt', cd: 2.2, mp: 5, dmg: [11, 16] }] },
];
const XP_LEVELS = [0, 30, 80, 150, 240, 360, 520, 720];
const DECAL_TEXT = {
  banner: 'A tattered banner of Brindle hangs here, scorched at the edges.', grate: 'An iron grate. Cold air and the sound of dripping water come through it.',
  chains: 'Rusted shackles. Whoever wore them is long gone.', skulls: 'Skulls, stacked with care. Their empty eyes follow you.',
  torch: 'A torch burns in an iron sconce.',
};

// ---------------------------------------------------------------- assets
const TEX = {};    // name -> {w, h, px: Uint32Array, url}
const ASSET_NAMES = ['stone', 'moss', 'crypt', 'bones', 'ember', 'obsidian', 'floor1', 'floor2', 'floor3', 'ceil1', 'ceil2', 'ceil3',
  'door_wood', 'door_iron', 'stairs', 'stairs_up', 'torch', 'banner', 'fountain', 'lever', 'niche', 'plaque', 'grate', 'chains', 'skulls',
  ...Object.keys(MONSTERS), ...Object.keys(ITEMS), 'w_sword', 'w_bow', 'w_mace', 'w_staff', 's_guard', 's_aim', 's_heal', 's_fire',
  'p_fighter', 'p_cleric', 'p_ranger', 'p_mage', 'title'];

function canvasOf(w, h) { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; }
function texFromCanvas(c, url) {
  const d = c.getContext('2d').getImageData(0, 0, c.width, c.height);
  return { w: c.width, h: c.height, px: new Uint32Array(d.data.buffer.slice(0)), url: url || c.toDataURL() };
}
function loadImg(src) {
  return new Promise(res => { const im = new Image(); im.onload = () => res(im); im.onerror = () => res(null); im.src = src; });
}
// Placeholder art, used only if a PNG is missing.
function placeholder(name) {
  const isTex = /^(stone|moss|crypt|bones|ember|obsidian|floor|ceil|door|stairs)/.test(name);
  const c = canvasOf(isTex ? 64 : 48, isTex ? 64 : 48), g = c.getContext('2d');
  let h = 0; for (const ch of name) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  const col = `hsl(${h % 360},35%,${isTex ? 30 : 50}%)`;
  if (isTex) {
    g.fillStyle = col; g.fillRect(0, 0, 64, 64); g.fillStyle = '#0006';
    for (let y = 0; y < 64; y += 16) { g.fillRect(0, y, 64, 2); for (let x = (y / 16) % 2 * 16; x < 64; x += 32) g.fillRect(x, y, 2, 16); }
  } else { g.fillStyle = col; g.beginPath(); g.arc(24, 26, 18, 0, 7); g.fill(); g.fillStyle = '#fff'; g.font = '10px monospace'; g.fillText(name.slice(0, 6), 4, 46); }
  return c;
}
async function loadAssets() {
  await Promise.all(ASSET_NAMES.map(async n => {
    const im = await loadImg(`assets/${n}.png`);
    let c;
    if (im) { c = canvasOf(im.width, im.height); c.getContext('2d').drawImage(im, 0, 0); }
    else c = placeholder(n);
    TEX[n] = texFromCanvas(c, im ? `assets/${n}.png` : null);
  }));
  makeGate(); makeFx();
}
function makeGate() {   // portcullis: drawn here so the gaps are exactly transparent
  const c = canvasOf(64, 64), g = c.getContext('2d');
  for (let x = 4; x < 64; x += 12) { g.fillStyle = '#2b2622'; g.fillRect(x, 0, 6, 64); g.fillStyle = '#6b625a'; g.fillRect(x + 1, 0, 2, 64); g.fillStyle = '#151210'; g.fillRect(x + 5, 0, 1, 64); }
  for (const y of [8, 30, 52]) { g.fillStyle = '#2b2622'; g.fillRect(0, y, 64, 5); g.fillStyle = '#7d736a'; g.fillRect(0, y + 1, 64, 1); g.fillStyle = '#151210'; g.fillRect(0, y + 4, 64, 1); }
  g.fillStyle = '#8a3a1f'; for (let i = 0; i < 18; i++) g.fillRect(rnd(0, 62), rnd(0, 62), 1, 1);
  TEX.gate = texFromCanvas(c);
}
function makeFx() {
  const ball = (name, inner, outer) => {
    const c = canvasOf(16, 16), g = c.getContext('2d');
    for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) {
      const d = Math.hypot(x - 7.5, y - 7.5);
      if (d < 7.5 - Math.random() * 1.5) { g.fillStyle = d < 3.5 ? inner : outer; g.fillRect(x, y, 1, 1); }
    }
    TEX[name] = texFromCanvas(c);
  };
  ball('fx_fire', '#fff3b0', '#ff7a1a'); ball('fx_spark', '#ffffff', '#6fc3ff'); ball('fx_lich', '#ffd6ff', '#b03cff');
  const c = canvasOf(16, 16), g = c.getContext('2d'); g.fillStyle = '#c9a26a'; g.fillRect(7, 2, 2, 12); g.fillStyle = '#ddd'; g.fillRect(6, 1, 4, 3);
  TEX.fx_arrow = texFromCanvas(c);
}
// Wall texture with a decal drawn over it (cached). Lever pulled = decal flipped upside down.
const COMPOSITE = {};
function wallWith(base, decal, flip, flicker) {
  const key = base + '|' + decal + '|' + (flip ? 1 : 0) + '|' + (flicker || 0);
  if (COMPOSITE[key]) return COMPOSITE[key];
  const b = TEX[base], d = TEX[decal], out = new Uint32Array(b.px);
  if (d) {
    for (let y = 0; y < TS; y++) for (let x = 0; x < TS; x++) {
      const sy = flip ? TS - 1 - y : y, c = d.px[(sy * d.h / TS | 0) * d.w + (x * d.w / TS | 0)];
      if ((c >>> 24) > 127) {
        let o = c;
        if (flicker) {   // brighten or dim the flame pixels for a two-frame torch flicker
          const r = c & 255, gg = (c >> 8) & 255, bb = (c >> 16) & 255;
          if (r > 170 && r > bb + 60) { const f = flicker === 1 ? 1.18 : 0.82; o = 0xff000000 | (Math.min(255, bb * f) << 16) | (Math.min(255, gg * f) << 8) | Math.min(255, r * f); }
        }
        out[y * TS + x] = o;
      }
    }
  }
  return (COMPOSITE[key] = { w: TS, h: TS, px: out });
}
function crackedOf(base) {
  const key = base + '|cracked';
  if (COMPOSITE[key]) return COMPOSITE[key];
  const out = new Uint32Array(TEX[base].px);
  let x = 30, y = 4;
  const dark = 0xff0a0a0a;
  for (let i = 0; i < 70; i++) {
    out[(y & 63) * TS + (x & 63)] = dark; if (i % 3 === 0) out[(y & 63) * TS + ((x + 1) & 63)] = 0xff1d1d1d;
    y += 1; x += [-1, 0, 0, 1][(i * 7 + (i >> 2)) & 3];
    if (i === 30) { x = 18; y = 22; } if (i === 50) { x = 44; y = 30; }
  }
  return (COMPOSITE[key] = { w: TS, h: TS, px: out });
}

// ---------------------------------------------------------------- state
let G = null;     // the whole game state (saved as JSON)
let L = null;     // the current floor's static data (derived from G and LEVELS)
const view = $('view'), vctx = view.getContext('2d');
const IMG = vctx.createImageData(VW, VH), BUF = new Uint32Array(IMG.data.buffer), DEPTH = new Float32Array(VW * VH);

function newGame() {
  G = { fx: [], shake: 0, guard: 0,
    floor: 0, xp: 0, lvl: 1, dmgBonus: 0, armor: 0, gold: 0, bag: [], time: 0, kills: 0, steps: 0,
    heroes: HEROES.map(h => ({ hp: h.hp, maxHp: h.hp, mp: h.mp, maxMp: h.mp, cd: [0, 0], weapon: null })),
  };
  enterFloor(0, true);
}
function enterFloor(i, fresh) {
  const lv = LEVELS[i];
  G.floor = i;
  const w = lv.map[0].length, h = lv.map.length;
  const st = { cells: [], doors: {}, items: {}, monsters: [], decals: {}, seen: new Array(w * h).fill(0), x: 0, y: 0, dir: lv.startDir };
  let mid = 0;
  lv.map.forEach((row, y) => [...row].forEach((ch, x) => {
    const idx = y * w + x; let t = 'floor';
    if (ch === '#') t = 'wall'; else if (ch === '%') t = 'wall2'; else if (ch === 'S') t = 'secret';
    else if (ch === '>') t = 'stairs'; else if (ch === '<') t = 'stairs_up';
    else if ('DLG'.includes(ch)) { t = 'door'; st.doors[idx] = { kind: { D: 'door', L: 'locked', G: 'gate' }[ch], open: 0, target: 0 }; }
    else if (ch === '@') { st.x = x; st.y = y; }
    else if (lv.monsters[ch]) { const type = lv.monsters[ch], m = MONSTERS[type]; st.monsters.push({ id: mid++, type, x, y, hp: m.hp, cdA: 1, cdM: 1 + Math.random(), awake: false }); }
    else if (lv.items[ch]) (st.items[idx] = st.items[idx] || []).push(lv.items[ch]);
    st.cells.push(t);
  }));
  lv.decals.forEach(d => { st.decals[(d.y * w + d.x) + d.face] = { type: d.type, on: false, gate: d.gate, item: d.item, text: d.text }; });
  G.st = st;
  buildLevel();
  checkpoint();
}
function buildLevel() {
  const lv = LEVELS[G.floor], st = G.st, w = lv.map[0].length, h = lv.map.length;
  L = { lv, w, h, light: new Float32Array(w * h), axis: {} };
  for (const k in st.doors) {   // a door's panel spans the corridor: walls left and right means a north-south corridor
    const i = +k, x = i % w, y = (i / w) | 0;
    L.axis[i] = solidType(st.cells[i - 1]) && solidType(st.cells[i + 1]) ? 'h' : 'v';
  }
  // static light from wall torches, spread through open cells
  for (const key in st.decals) {
    const d = st.decals[key]; if (d.type !== 'torch') continue;
    const idx = parseInt(key), face = key.slice(-1), f = 'NESW'.indexOf(face);
    const sx = idx % w + DX[f], sy = ((idx / w) | 0) + DY[f];
    const q = [[sx, sy, 0]], seen = new Set([sx + ',' + sy]);
    while (q.length) {
      const [x, y, dd] = q.shift();
      L.light[y * w + x] += Math.max(0, 0.75 - dd * 0.2);
      if (dd >= 4) continue;
      for (let k = 0; k < 4; k++) {
        const nx = x + DX[k], ny = y + DY[k], t = st.cells[ny * w + nx];
        if (t && !solidType(t) && t !== 'door' && !seen.has(nx + ',' + ny)) { seen.add(nx + ',' + ny); q.push([nx, ny, dd + 1]); }
      }
    }
  }
  for (let i = 0; i < L.light.length; i++) L.light[i] = Math.min(0.85, L.light[i]);
  G.anim = null; G.cam = { x: st.x + 0.5, y: st.y + 0.5, a: st.dir * Math.PI / 2 - Math.PI / 2 };
  $('floorname').textContent = lv.name;
  markSeen();
  renderFloorItems();
}
const solidType = t => t === 'wall' || t === 'wall2' || t === 'secret' || t === 'stairs' || t === 'stairs_up';
const cellAt = (x, y) => (x < 0 || y < 0 || x >= L.w || y >= L.h) ? 'wall' : G.st.cells[y * L.w + x];
function checkpoint() { try { localStorage.setItem('lanternfall', JSON.stringify(G)); } catch (e) { /* storage may be blocked */ } }
function loadSave() { try { const s = localStorage.getItem('lanternfall'); return s ? JSON.parse(s) : null; } catch (e) { return null; } }

// ---------------------------------------------------------------- rendering
function camera() {
  const c = G.cam, dx = Math.cos(c.a), dy = Math.sin(c.a);
  let shx = 0, shy = 0;
  if (G.shake > 0) { shx = (Math.random() - 0.5) * G.shake * 0.08; shy = (Math.random() - 0.5) * G.shake * 0.08; }
  return { x: c.x - dx * BACK + shx, y: c.y - dy * BACK + shy, dx, dy, plx: -dy * FOV, ply: dx * FOV };
}
function lightAt(x, y) {   // bilinear sample of the static torch lightmap
  const fx = x - 0.5, fy = y - 0.5, x0 = Math.floor(fx), y0 = Math.floor(fy), tx = fx - x0, ty = fy - y0, w = L.w, lm = L.light;
  if (x0 < 0 || y0 < 0 || x0 + 1 >= w || y0 + 1 >= L.h) return 0;
  const i = y0 * w + x0;
  return (lm[i] * (1 - tx) + lm[i + 1] * tx) * (1 - ty) + (lm[i + w] * (1 - tx) + lm[i + w + 1] * tx) * ty;
}
let flick = 1;
function lightFor(d, s) {   // party torch + static light, banded into steps for a retro look
  const v = L.lv.ambient + Math.max(0, 1.1 - d * 0.26) * flick + s * 0.8;
  return Math.round(clamp(v, 0, 1.25) * 12) / 12;
}
function shade(c, l, warm) {
  const r = (c & 255) * l, g = ((c >> 8) & 255) * l * (warm ? 0.9 : 1), b = ((c >> 16) & 255) * l * (warm ? 0.78 : 1);
  return 0xff000000 | ((b > 255 ? 255 : b) << 16) | ((g > 255 ? 255 : g) << 8) | (r > 255 ? 255 : r);
}

function render(t) {
  const cam = camera(), lv = L.lv, st = G.st, w = L.w;
  flick = 0.94 + Math.sin(t * 9.1) * 0.03 + Math.sin(t * 23.7) * 0.03;
  const floorT = TEX[lv.floor].px, ceilT = TEX[lv.ceil].px;
  const rx0 = cam.dx - cam.plx, ry0 = cam.dy - cam.ply, rx1 = cam.dx + cam.plx, ry1 = cam.dy + cam.ply;
  // floor and ceiling, row by row
  for (let y = 0; y < VH; y++) {
    const isFloor = y >= VH / 2, p = isFloor ? y - VH / 2 + 0.5 : VH / 2 - y - 0.5;
    const dist = (isFloor ? CAMZ : 1 - CAMZ) * P / p;
    let fx = cam.x + dist * rx0, fy = cam.y + dist * ry0;
    const sx = dist * (rx1 - rx0) / VW, sy = dist * (ry1 - ry0) / VW, tex = isFloor ? floorT : ceilT;
    let row = y * VW;
    for (let x = 0; x < VW; x++, fx += sx, fy += sy) {
      const cx = Math.floor(fx), cy = Math.floor(fy);
      const tx = ((fx - cx) * TS) & 63, ty = ((fy - cy) * TS) & 63;
      const s = lightAt(fx, fy);
      const l = lightFor(dist, s) * (isFloor ? 1 : 0.8);
      BUF[row + x] = shade(tex[ty * TS + tx], l, true);
      DEPTH[row + x] = dist;
    }
  }
  // walls, one ray per column; doors and gates are drawn over whatever is behind them
  const frame = (t * 5 | 0) % 2 + 1;
  for (let x = 0; x < VW; x++) {
    const camX = 2 * x / VW - 1, rdx = cam.dx + cam.plx * camX, rdy = cam.dy + cam.ply * camX;
    let mx = Math.floor(cam.x), my = Math.floor(cam.y);
    const ddx = Math.abs(1 / rdx), ddy = Math.abs(1 / rdy), stx = rdx < 0 ? -1 : 1, sty = rdy < 0 ? -1 : 1;
    let sdx = rdx < 0 ? (cam.x - mx) * ddx : (mx + 1 - cam.x) * ddx, sdy = rdy < 0 ? (cam.y - my) * ddy : (my + 1 - cam.y) * ddy;
    let side = 0, layers = null, hit = null;
    for (let n = 0; n < 48; n++) {
      if (sdx < sdy) { sdx += ddx; mx += stx; side = 0; } else { sdy += ddy; my += sty; side = 1; }
      const t2 = cellAt(mx, my), idx = my * w + mx;
      if (idx >= 0 && idx < st.seen.length) st.seen[idx] = 1;
      if (solidType(t2)) {
        const perp = side === 0 ? sdx - ddx : sdy - ddy;
        let u = side === 0 ? cam.y + perp * rdy : cam.x + perp * rdx; u -= Math.floor(u);
        if ((side === 0 && rdx < 0) || (side === 1 && rdy > 0)) u = 1 - u;
        const face = side === 0 ? (stx > 0 ? 'W' : 'E') : (sty > 0 ? 'N' : 'S');
        const prevX = side === 0 ? mx - stx : mx, prevY = side === 1 ? my - sty : my;
        hit = { perp, u, tex: wallTex(t2, idx, face, frame), side, light: lightAt(prevX + 0.5, prevY + 0.5) };
        break;
      }
      if (t2 === 'door') {
        const dr = st.doors[idx], ax = L.axis[idx];
        let tt, uu;
        if (ax === 'h') { tt = (my + 0.5 - cam.y) / rdy; uu = cam.x + tt * rdx - mx; }
        else { tt = (mx + 0.5 - cam.x) / rdx; uu = cam.y + tt * rdy - my; }
        if (tt > 0 && uu >= 0 && uu < 1 && dr.open < 0.999) {
          const tex = dr.kind === 'gate' ? TEX.gate : TEX[lv.door];
          (layers = layers || []).push({ perp: tt, u: uu, tex, open: dr.open, light: lightAt(mx + 0.5, my + 0.5) });
          if (dr.open < 0.001 && dr.kind !== 'gate') { hit = null; break; }
        }
      }
    }
    if (hit) drawColumn(x, hit.perp, hit.u, hit.tex, 0, hit.light, hit.side ? 0.82 : 1);
    if (layers) for (let i = layers.length - 1; i >= 0; i--) { const l = layers[i]; drawColumn(x, l.perp, l.u, l.tex, l.open, l.light, 0.95); }
  }
  drawSprites(cam, t);
  vctx.putImageData(IMG, 0, 0);
}
function wallTex(type, idx, face, frame) {
  const lv = L.lv, base = type === 'wall2' ? lv.wall2 : lv.wall;
  if (type === 'secret') return crackedOf(lv.wall);
  if (type === 'stairs') return TEX.stairs;
  if (type === 'stairs_up') return TEX.stairs_up;
  const d = G.st.decals[idx + face];
  if (!d) return TEX[base];
  if (d.type === 'lever') return wallWith(base, 'lever', d.on);
  if (d.type === 'niche') return d.on ? nicheFull(base) : wallWith(base, 'niche');
  if (d.type === 'text') return wallWith(base, 'plaque');
  if (d.type === 'torch') return wallWith(base, 'torch', false, frame);
  return wallWith(base, d.type);
}
function nicheFull(base) {
  const key = base + '|nichefull';
  if (COMPOSITE[key]) return COMPOSITE[key];
  const out = new Uint32Array(wallWith(base, 'niche').px), r = TEX.sun_rune;
  for (let y = 0; y < 22; y++) for (let x = 0; x < 22; x++) {
    const c = r.px[(y * r.h / 22 | 0) * r.w + (x * r.w / 22 | 0)];
    if ((c >>> 24) > 127) out[(30 + y) * TS + 21 + x] = c;
  }
  return (COMPOSITE[key] = { w: TS, h: TS, px: out });
}
function drawColumn(x, perp, u, tex, open, sl, sideMul) {
  if (perp < 0.05) return;
  const ph = P / perp, top = VH / 2 - (1 - CAMZ) * ph, bot = VH / 2 + (CAMZ - open) * ph;
  const y0 = Math.max(0, Math.ceil(top)), y1 = Math.min(VH, Math.ceil(bot));
  const tx = Math.min(tex.w - 1, (u * tex.w) | 0), l = lightFor(perp, sl) * sideMul, px = tex.px, tw = tex.w, th = tex.h;
  for (let y = y0; y < y1; y++) {
    const v = (y - top) / ph + open;   // a rising door shows its lower part
    const c = px[((v * th) | 0) % th * tw + tx];
    if ((c >>> 24) < 128) continue;
    const i = y * VW + x;
    BUF[i] = shade(c, l, true); DEPTH[i] = perp;
  }
}
function drawSprites(cam, t) {
  const list = [], st = G.st, w = L.w;
  for (const m of st.monsters) {
    if (m.dead && m.dieT <= 0) continue;
    const def = MONSTERS[m.type];
    let x = (m.rx ?? m.x) + 0.5, y = (m.ry ?? m.y) + 0.5, z = 0;
    if (m.lunge > 0) { const k = Math.sin((1 - m.lunge / 0.35) * Math.PI) * 0.3; x += (G.cam.x - x) * k; y += (G.cam.y - y) * k; }
    if (def.fly) z = def.fly + Math.sin(t * 3 + m.id) * 0.04;
    let sq = 1 + Math.sin(t * 2.6 + m.id * 1.7) * 0.012; if (m.type === 'ooze') sq = 1 + Math.sin(t * 4 + m.id) * 0.05;
    list.push({ x, y, z, h: def.h * sq, tex: TEX[m.type], m });
  }
  const r = 7;
  for (let yy = Math.max(0, Math.floor(cam.y) - r); yy <= Math.min(L.h - 1, Math.floor(cam.y) + r); yy++)
    for (let xx = Math.max(0, Math.floor(cam.x) - r); xx <= Math.min(w - 1, Math.floor(cam.x) + r); xx++) {
      const its = st.items[yy * w + xx]; if (!its) continue;
      its.forEach((it, k) => list.push({ x: xx + 0.5 + [0, 0.22, -0.22, 0.1][k % 4], y: yy + 0.5 + [0, 0.15, 0.12, -0.2][k % 4], z: 0, h: it === 'everflame' ? 0.34 : 0.22, tex: TEX[it], item: true, glow: it === 'everflame' }));
    }
  for (const f of G.fx) list.push({ x: f.x, y: f.y, z: f.z, h: f.h, tex: TEX[f.tex], glow: true });
  for (const s of list) { const rx = s.x - cam.x, ry = s.y - cam.y; s.d = rx * cam.dx + ry * cam.dy; s.cx = (rx * cam.plx + ry * cam.ply) / (FOV * FOV); }
  list.sort((a, b) => b.d - a.d);
  for (const s of list) {
    if (s.d < 0.12 || !s.tex) continue;
    const sxc = (1 + s.cx / s.d) * VW / 2, hp = s.h * P / s.d, wp = hp * s.tex.w / s.tex.h;
    const bottom = VH / 2 + (CAMZ - s.z) * P / s.d, top = bottom - hp, left = sxc - wp / 2;
    const x0 = Math.max(0, Math.ceil(left)), x1 = Math.min(VW, Math.ceil(left + wp)), y0 = Math.max(0, Math.ceil(top)), y1 = Math.min(VH, Math.ceil(bottom));
    if (x0 >= x1 || y0 >= y1) continue;
    const m = s.m, tw = s.tex.w, th = s.tex.h, px = s.tex.px;
    const l = s.glow ? 1.1 : lightFor(s.d, lightAt(s.x, s.y)), flash = m && m.hurt > 0, dying = m && m.dead ? 1 - m.dieT / 0.6 : 0;
    if (m) { m.sx = sxc; m.sy = top; m.sd = s.d; }
    for (let x = x0; x < x1; x++) {
      const tx = ((x - left) / wp * tw) | 0;
      for (let y = y0; y < y1; y++) {
        const i = y * VW + x; if (DEPTH[i] < s.d) continue;
        const c = px[((y - top) / hp * th | 0) * tw + tx];
        if ((c >>> 24) < 128) continue;
        if (dying && ((x * 7 + y * 13) % 17) / 17 < dying) continue;   // dissolve
        BUF[i] = flash ? (m.hurt > 0.12 ? 0xffffffff : shade(c | 0x000000ff, 1.2, false)) : shade(c, l, !s.glow);
        DEPTH[i] = s.d;
      }
    }
  }
}

// ---------------------------------------------------------------- movement
function passable(x, y, forMonster) {
  const t = cellAt(x, y);
  if (t === 'floor') return true;
  if (t === 'door') { const d = G.st.doors[y * L.w + x]; return d.open > 0.85; }
  return false;
}
const monsterAt = (x, y) => G.st.monsters.find(m => !m.dead && m.x === x && m.y === y);
function tryAct(a) {
  if (G.mode !== 'play' || G.anim) return false;
  const st = G.st;
  if (a === 'turnL' || a === 'turnR') {
    const nd = (st.dir + (a === 'turnL' ? 3 : 1)) % 4;
    startAnim(st.x, st.y, G.cam.a + (a === 'turnL' ? -1 : 1) * Math.PI / 2, 0.16); st.dir = nd; sfx('turn');
    return true;
  }
  const off = { fwd: 0, right: 1, back: 2, left: 3 }[a], d = (st.dir + off) % 4, nx = st.x + DX[d], ny = st.y + DY[d];
  const t = cellAt(nx, ny);
  if (t === 'stairs') { if (off === 0) descend(); else bump(); return true; }
  if (!passable(nx, ny)) {
    if (t === 'door') say(G.st.doors[ny * L.w + nx].kind === 'gate' ? 'Iron bars block the way.' : 'The door is shut. Tap the view to open it.');
    if (t === 'stairs_up') say('The way back up has collapsed.');
    bump(); return false;
  }
  if (monsterAt(nx, ny)) { say(`A ${MONSTERS[monsterAt(nx, ny).type].name.toLowerCase()} blocks the way.`); bump(); return false; }
  st.x = nx; st.y = ny; G.steps++;
  startAnim(nx, ny, G.cam.a, 0.2); sfx('step');
  return true;
}
function startAnim(x, y, a, dur) {
  G.anim = { fx: G.cam.x, fy: G.cam.y, fa: G.cam.a, tx: x + 0.5, ty: y + 0.5, ta: a, t: 0, dur };
}
function bump() { G.shake = 0.5; sfx('bump'); }
function afterMove() {
  markSeen(); renderFloorItems(); distField = null;
  const its = G.st.items[G.st.y * L.w + G.st.x];
  if (its && its.length) say(`On the floor: ${its.map(i => ITEMS[i].name.toLowerCase()).join(', ')}. Tap to pick up.`);
}
function markSeen() {
  const st = G.st; for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const i = (st.y + dy) * L.w + st.x + dx; if (i >= 0 && i < st.seen.length) st.seen[i] = 1; }
}
function descend() {
  if (G.floor + 1 >= LEVELS.length) return;
  sfx('stairs'); fade(() => { enterFloor(G.floor + 1, true); say(`You descend to ${L.lv.name}. (Progress saved.)`, 'gold'); });
}
function fade(fn) {
  const f = $('flash'); f.style.background = '#000'; f.style.transition = 'opacity .35s'; f.style.opacity = 1;
  G.mode = 'fade';
  setTimeout(() => { fn(); G.mode = 'play'; f.style.opacity = 0; }, 380);
}

// ---------------------------------------------------------------- interaction
function interact() {
  if (G.mode !== 'play') return;
  const st = G.st, fx = st.x + DX[st.dir], fy = st.y + DY[st.dir], idx = fy * L.w + fx, t = cellAt(fx, fy);
  if (t === 'door') {
    const d = st.doors[idx];
    if (d.kind === 'gate') { say(d.target ? 'The gate is raised.' : 'Iron bars. There must be a mechanism somewhere.'); return; }
    if (d.kind === 'locked') {
      const key = L.lv.key, k = G.bag.indexOf(key);
      if (k < 0) { say(`Locked. It needs the ${ITEMS[key].name.toLowerCase()}.`); sfx('bump'); return; }
      G.bag.splice(k, 1); d.kind = 'door'; say(`The ${ITEMS[key].name.toLowerCase()} turns in the lock.`); sfx('lever');
    }
    if (d.target && monsterAt(fx, fy)) { say('Something is in the way.'); return; }
    d.target = d.target ? 0 : 1; sfx('door'); return;
  }
  if (t === 'secret') { st.cells[idx] = 'floor'; say('The cracked wall crumbles away. A hidden room!', 'gold'); sfx('crumble'); G.shake = 1; return; }
  if (t === 'stairs') { descend(); return; }
  const face = DIRN[(st.dir + 2) % 4], dec = st.decals[idx + face];
  if (dec) {
    if (dec.type === 'lever') {
      dec.on = !dec.on; sfx('lever');
      const gi = dec.gate[1] * L.w + dec.gate[0]; st.doors[gi].target = dec.on ? 1 : 0;
      say(dec.on ? 'You pull the lever. Somewhere, iron grinds against stone.' : 'You push the lever back. A gate rattles down.');
      setTimeout(() => sfx('door'), 250); return;
    }
    if (dec.type === 'niche') {
      if (dec.on) { say('The sun rune sits in the niche, warm to the touch.'); return; }
      const k = G.bag.indexOf(dec.item);
      if (k < 0) { say('An empty niche with a sun carved above it. Something round belongs here.'); return; }
      G.bag.splice(k, 1); dec.on = true; st.doors[dec.gate[1] * L.w + dec.gate[0]].target = 1;
      say('You set the sun rune into the niche. It flares, and a gate rises nearby.', 'gold'); sfx('magic'); setTimeout(() => sfx('door'), 300); return;
    }
    if (dec.type === 'fountain') {
      let n = 0;
      G.heroes.forEach((h, i) => { if (h.hp < h.maxHp || h.mp < h.maxMp) n++; h.hp = h.maxHp; h.mp = h.maxMp; });
      say(n ? 'The cold water restores everyone. (Progress saved.)' : 'The water is cold and clear. (Progress saved.)', 'gold'); sfx('heal'); checkpoint(); updateParty(true); return;
    }
    if (dec.type === 'text') { showDialog(dec.text); return; }
    say(DECAL_TEXT[dec.type] || 'Nothing happens.'); return;
  }
  if (solidType(t)) { say('Solid stone.'); return; }
  const its = st.items[idx];
  if (its && its.length) { say('Step closer to pick that up.'); return; }
  if (monsterAt(fx, fy)) { say('Use a hero’s weapon to attack.'); return; }
  say('Nothing here.');
}
function pickUp(k) {
  const st = G.st, idx = st.y * L.w + st.x, its = st.items[idx]; if (!its || !its[k]) return;
  const it = its[k];
  if (ITEMS[it].gold) { G.gold += rnd(15, 40); its.splice(k, 1); say(`Gold! The purse now holds ${G.gold} coins.`, 'gold'); sfx('coin'); renderFloorItems(); return; }
  if (it === 'everflame') { its.splice(k, 1); G.bag.push(it); sfx('levelup'); win(); return; }
  if (G.bag.length >= 16) { say('The bag is full.'); return; }
  its.splice(k, 1); G.bag.push(it); say(`Picked up: ${ITEMS[it].name}.`); sfx('pickup'); renderFloorItems();
}
function renderFloorItems() {
  const box = $('floor'); box.innerHTML = '';
  if (!G || !G.st) return;
  const its = G.st.items[G.st.y * L.w + G.st.x] || [];
  its.forEach((it, k) => {
    const b = document.createElement('button'); b.innerHTML = `<img src="${TEX[it].url}" alt="${ITEMS[it].name}">`;
    b.addEventListener('pointerdown', e => { e.stopPropagation(); e.preventDefault(); pickUp(k); });
    box.appendChild(b);
  });
}

// ---------------------------------------------------------------- combat
function frontCell() { const st = G.st; return [st.x + DX[st.dir], st.y + DY[st.dir]]; }
function lineTarget(range) {   // first monster straight ahead, stopped by walls and closed doors
  const st = G.st; let x = st.x, y = st.y;
  for (let i = 1; i <= range; i++) {
    x += DX[st.dir]; y += DY[st.dir];
    const m = monsterAt(x, y); if (m) return { m, dist: i };
    if (!passable(x, y)) return { m: null, dist: i };
  }
  return { m: null, dist: range };
}
function heroAct(hi, ai) {
  if (G.mode !== 'play') return;
  const h = G.heroes[hi], def = HEROES[hi], a = def.acts[ai];
  if (h.hp <= 0) { say(`${def.name} has fallen. A fountain or a scroll of mending can raise them.`); return; }
  if (h.cd[ai] > 0) return;
  if (a.mp && h.mp < a.mp) { say(`${def.name} needs ${a.mp} mana.`); return; }
  const bonus = G.dmgBonus;
  let dmg = a.dmg ? rnd(a.dmg[0], a.dmg[1]) + bonus : 0;
  if (a.id === 'melee' && hi === 0 && h.weapon === 'runed_sword') dmg = rnd(9, 14) + bonus;
  if (hi === 2 && h.weapon === 'yew_bow') dmg = a.id === 'aimed' ? rnd(16, 24) + bonus : rnd(6, 11) + bonus;
  if (a.id === 'melee') {
    const [fx, fy] = frontCell(), m = monsterAt(fx, fy);
    h.cd[ai] = a.cd;
    if (!m) { say(`${def.name} swings at the air.`); sfx('swing'); h.cd[ai] = 0.5; return; }
    if (Math.random() < 0.12) { floatAt(m, 'miss', '#ccc'); sfx('swing'); return; }
    sfx('hit'); damageMonster(m, dmg); return;
  }
  if (a.id === 'shoot' || a.id === 'aimed' || a.id === 'fire') {
    const tg = lineTarget(6);
    if (a.mp) h.mp -= a.mp;
    h.cd[ai] = a.cd;
    const fxName = a.id === 'fire' ? 'fx_fire' : hi === 3 ? 'fx_spark' : 'fx_arrow';
    shoot(fxName, tg.dist, () => {
      if (!tg.m || tg.m.dead) { if (a.id === 'fire') say('The firebolt bursts against the stone.'); return; }
      if (a.id === 'shoot' && Math.random() < 0.1) { floatAt(tg.m, 'miss', '#ccc'); return; }
      sfx(a.id === 'fire' ? 'fire' : 'hit'); damageMonster(tg.m, dmg);
    });
    sfx(a.id === 'fire' ? 'cast' : 'shoot');
    return;
  }
  if (a.id === 'guard') { G.guard = 5; h.cd[ai] = a.cd; say('Brann raises his shield. The party takes half damage for 5 seconds.'); sfx('guard'); return; }
  if (a.id === 'heal') {
    const hurt = G.heroes.map((x, i) => [x, i]).filter(([x]) => x.hp > 0 && x.hp < x.maxHp).sort((p, q) => p[0].hp / p[0].maxHp - q[0].hp / q[0].maxHp)[0];
    if (!hurt) { say('Everyone standing is unhurt.'); return; }
    const amt = rnd(13, 19) + G.lvl * 2;
    h.mp -= a.mp; h.cd[ai] = a.cd; hurt[0].hp = Math.min(hurt[0].maxHp, hurt[0].hp + amt);
    heroFloat(hurt[1], '+' + amt, '#7dff7a'); sfx('heal'); say(`Oswin heals ${HEROES[hurt[1]].name} for ${amt}.`);
  }
}
function shoot(tex, dist, onHit) {
  const c = G.cam, dx = Math.cos(c.a), dy = Math.sin(c.a);
  G.fx.push({ tex, x: c.x, y: c.y, z: 0.42, h: tex === 'fx_arrow' ? 0.14 : 0.16, vx: dx, vy: dy, life: (dist - 0.1) / 9, onHit, speed: 9 });
}
function damageMonster(m, dmg) {
  const def = MONSTERS[m.type];
  dmg = Math.max(1, dmg - (def.armor || 0));
  m.hp -= dmg; m.hurt = 0.22; m.awake = true;
  floatAt(m, String(dmg), '#ffd34e');
  if (def.boss && !m.summoned && m.hp > 0 && m.hp < def.hp / 2) {
    m.summoned = true; let n = 0;
    for (let k = 0; k < 8 && n < 2; k++) {
      const x = m.x + [1, -1, 0, 0, 2, -2, 0, 0][k], y = m.y + [0, 0, 1, -1, 0, 0, 2, -2][k];
      if (cellAt(x, y) === 'floor' && !monsterAt(x, y) && !(x === G.st.x && y === G.st.y)) {
        G.st.monsters.push({ id: 100 + k, type: 'imp', x, y, hp: MONSTERS.imp.hp, cdA: 1.5, cdM: 1, awake: true }); n++;
      }
    }
    say('The Lich howls, and embers in the air take the shape of imps!', 'bad'); sfx('cast'); flashView('#ff7a1a');
  }
  if (m.hp <= 0) {
    m.dead = true; m.dieT = 0.6; G.kills++; sfx('mdie');
    say(def.boss ? 'The Ashen Lich crumbles into ash. Something bright falls to the floor!' : `The ${def.name.toLowerCase()} is slain. +${def.xp} xp`, def.boss ? 'gold' : '');
    const idx = m.y * L.w + m.x, drop = def.boss ? 'everflame' : (Math.random() < (def.drop || 0) ? ['heal', 'ration', 'gold', 'mana'][rnd(0, 3)] : null);
    if (drop) (G.st.items[idx] = G.st.items[idx] || []).push(drop);
    if (idx === G.st.y * L.w + G.st.x) renderFloorItems();
    gainXp(def.xp);
  } else sfx('mhurt');
}
function gainXp(n) {
  G.xp += n;
  while (G.lvl < XP_LEVELS.length && G.xp >= XP_LEVELS[G.lvl]) {
    G.lvl++; if (G.lvl % 2 === 0) G.dmgBonus++;
    G.heroes.forEach(h => { const add = Math.round(h.maxHp * 0.15) + 2; h.maxHp += add; if (h.hp > 0) h.hp += add; if (h.maxMp) { h.maxMp += 3; h.mp += 3; } });
    say(`The party reaches level ${G.lvl}! Stronger and hardier.`, 'gold'); sfx('levelup'); updateParty(true);
  }
}
function monsterAttack(m, ranged) {
  const def = MONSTERS[m.type];
  const alive = G.heroes.map((h, i) => i).filter(i => G.heroes[i].hp > 0);
  if (!alive.length) return;
  const front = alive.filter(i => HEROES[i].front);
  let i = (!ranged && front.length && Math.random() < 0.75) ? front[rnd(0, front.length - 1)] : alive[rnd(0, alive.length - 1)];
  let dmg = ranged ? rnd(10, 15) : rnd(def.dmg[0], def.dmg[1]);
  dmg = Math.max(1, dmg - G.armor);
  if (G.guard > 0) dmg = Math.max(1, Math.round(dmg / 2));
  const h = G.heroes[i]; h.hp = Math.max(0, h.hp - dmg);
  heroFloat(i, '-' + dmg, '#ff6b5a'); heroHurt(i);
  if (ranged) { G.shake = 0.8; flashView('#b03cff'); sfx('cast'); } else { m.lunge = 0.35; G.shake = 0.6; flashView('#ff2a1a'); sfx('hurt'); }
  // warn about attacks from the side or behind
  const st = G.st, rel = ((dirTo(st.x, st.y, m.x, m.y) - st.dir) + 4) % 4;
  if (rel !== 0) warn(rel);
  if (h.hp <= 0) { say(`${HEROES[i].name} falls!`, 'bad'); sfx('die'); }
  if (G.heroes.every(x => x.hp <= 0)) lose();
}
function dirTo(x0, y0, x1, y1) {
  const dx = x1 - x0, dy = y1 - y0;
  if (Math.abs(dx) > Math.abs(dy)) return dx > 0 ? 1 : 3;
  return dy > 0 ? 2 : 0;
}

let distField = null, distT = 0;
function buildDist() {   // distance from the party through open cells, for monster pathing
  const w = L.w, d = new Int16Array(w * L.h).fill(-1), q = [G.st.y * w + G.st.x];
  d[q[0]] = 0;
  for (let h = 0; h < q.length; h++) {
    const i = q[h], x = i % w, y = (i / w) | 0;
    if (d[i] > 14) continue;
    for (let k = 0; k < 4; k++) {
      const nx = x + DX[k], ny = y + DY[k], j = ny * w + nx;
      if (d[j] === -1 && passable(nx, ny)) { d[j] = d[i] + 1; q.push(j); }
    }
  }
  distField = d;
}
function updateMonsters(dt) {
  if (!distField || (distT -= dt) <= 0) { buildDist(); distT = 0.3; }
  const st = G.st, w = L.w;
  for (const m of st.monsters) {
    if (m.dead) { if (m.dieT > 0) m.dieT -= dt; continue; }
    const def = MONSTERS[m.type];
    m.cdA -= dt; m.cdM -= dt; if (m.hurt > 0) m.hurt -= dt; if (m.lunge > 0) m.lunge -= dt;
    if (m.rx !== undefined) { const k = Math.min(1, dt * 6); m.rx += (m.x - m.rx) * k; m.ry += (m.y - m.ry) * k; }
    const dist = distField[m.y * w + m.x];
    if (!m.awake) {
      if (dist >= 0 && dist <= (def.boss ? 5 : 4)) { m.awake = true; m.cdA = Math.max(m.cdA, 0.8); if (def.boss) { say('A voice like dry leaves: “The flame is mine.”', 'bad'); sfx('cast'); } }
      continue;
    }
    if (G.mode !== 'play') continue;
    const adj = Math.abs(m.x - st.x) + Math.abs(m.y - st.y) === 1 && dist === 1;
    if (adj) { if (m.cdA <= 0) { monsterAttack(m, false); m.cdA = def.atk * (0.85 + Math.random() * 0.3); } continue; }
    if (def.ranged && m.cdR === undefined) m.cdR = 2;
    if (def.ranged && (m.cdR -= dt) <= 0 && clearLine(m.x, m.y, st.x, st.y)) {
      m.cdR = def.ranged; m.lunge = 0.35;
      const c = G.cam; G.fx.push({ tex: 'fx_lich', x: m.x + 0.5, y: m.y + 0.5, z: 0.5, h: 0.22, vx: c.x - m.x - 0.5, vy: c.y - m.y - 0.5, speed: 0, life: 0.5, t0: 0.5, enemy: true, onHit: () => monsterAttack(m, true) });
      continue;
    }
    if (m.cdM <= 0 && dist > 0) {
      let best = null, bd = dist;
      for (let k = 0; k < 4; k++) {
        const nx = m.x + DX[k], ny = m.y + DY[k], dd = distField[ny * w + nx];
        if (dd >= 0 && dd < bd && !monsterAt(nx, ny) && !(nx === st.x && ny === st.y)) { bd = dd; best = [nx, ny]; }
      }
      if (best) { if (m.rx === undefined) { m.rx = m.x; m.ry = m.y; } m.x = best[0]; m.y = best[1]; }
      m.cdM = def.move * (0.9 + Math.random() * 0.2);
    }
  }
}
function clearLine(x0, y0, x1, y1) {
  if (x0 !== x1 && y0 !== y1) return false;
  const dx = Math.sign(x1 - x0), dy = Math.sign(y1 - y0); let x = x0 + dx, y = y0 + dy;
  for (let n = 0; n < 7 && !(x === x1 && y === y1); n++, x += dx, y += dy) if (!passable(x, y) || monsterAt(x, y)) return false;
  return x === x1 && y === y1;
}
function updateFx(dt) {
  for (const f of G.fx) {
    if (f.enemy) { const k = 1 - f.life / f.t0; f.x += f.vx * dt / f.t0; f.y += f.vy * dt / f.t0; }
    else { f.x += f.vx * f.speed * dt; f.y += f.vy * f.speed * dt; }
    f.life -= dt;
    if (f.life <= 0 && f.onHit) { f.onHit(); f.onHit = null; }
  }
  G.fx = G.fx.filter(f => f.life > 0);
}

// ---------------------------------------------------------------- items
let selItem = -1;
function openBag() {
  selItem = -1; renderBag(); $('bag').classList.add('open'); sfx('turn');
}
function renderBag() {
  const grid = $('baggrid'); grid.innerHTML = '';
  for (let i = 0; i < 16; i++) {
    const it = G.bag[i], s = document.createElement('button');
    s.className = 'slot' + (i === selItem ? ' sel' : '');
    if (it) s.innerHTML = `<img src="${TEX[it].url}" alt="${ITEMS[it].name}">`;
    s.addEventListener('click', () => { selItem = it ? i : -1; renderBag(); });
    grid.appendChild(s);
  }
  const info = $('iteminfo'), it = G.bag[selItem];
  if (!it) info.innerHTML = '<p>Tap an item to see what it does.</p>';
  else {
    const d = ITEMS[it];
    let btns = '';
    if (d.use === 'hero') btns = G.heroes.map((h, i) => `<button class="btn" data-use="${i}">${HEROES[i].name} ${h.hp}/${h.maxHp}</button>`).join('');
    else if (d.use === 'caster') btns = [1, 3].map(i => `<button class="btn" data-use="${i}">${HEROES[i].name} ${G.heroes[i].mp}/${G.heroes[i].maxMp}</button>`).join('');
    else if (d.use) btns = `<button class="btn primary" data-use="-1">${{ party: 'Share it out', wear: 'Wear it', equip: 'Equip', read: 'Read it' }[d.use]}</button>`;
    btns += `<button class="btn" data-drop>Drop</button>`;
    info.innerHTML = `<b>${d.name}</b><p>${d.desc}</p><div class="btns">${btns}</div>`;
    info.querySelectorAll('[data-use]').forEach(b => b.addEventListener('click', () => useItem(selItem, +b.dataset.use)));
    info.querySelector('[data-drop]').addEventListener('click', () => {
      const idx = G.st.y * L.w + G.st.x; (G.st.items[idx] = G.st.items[idx] || []).push(it); G.bag.splice(selItem, 1); selItem = -1;
      renderBag(); renderFloorItems();
    });
  }
  const eq = [G.heroes[0].weapon && 'runed sword', G.heroes[2].weapon && 'yew longbow'].filter(Boolean);
  $('stats').innerHTML = `Party level ${G.lvl} &middot; xp ${G.xp}${G.lvl < XP_LEVELS.length ? '/' + XP_LEVELS[G.lvl] : ''} &middot; armour ${G.armor} &middot; gold ${G.gold}` +
    (eq.length ? `<br>Equipped: ${eq.join(', ')}` : '') + `<br>Floor ${G.floor + 1} of ${LEVELS.length}: ${L.lv.name}`;
}
function useItem(i, target) {
  const it = G.bag[i], d = ITEMS[it]; if (!d) return;
  const done = () => { G.bag.splice(i, 1); selItem = -1; renderBag(); updateParty(true); };
  if (d.use === 'hero') {
    const h = G.heroes[target];
    if (h.hp <= 0) { say(`${HEROES[target].name} is beyond a potion's help. Find a fountain.`); return; }
    const amt = Math.min(30, h.maxHp - h.hp); h.hp += amt; heroFloat(target, '+' + amt, '#7dff7a'); sfx('drink'); say(`${HEROES[target].name} drinks. +${amt} health.`); done(); return;
  }
  if (d.use === 'caster') { const h = G.heroes[target]; const amt = Math.min(18, h.maxMp - h.mp); h.mp += amt; sfx('drink'); say(`${HEROES[target].name} drinks. +${amt} mana.`); done(); return; }
  if (d.use === 'party') { G.heroes.forEach((h, k) => { if (h.hp > 0) { h.hp = Math.min(h.maxHp, h.hp + 12); heroFloat(k, '+12', '#7dff7a'); } }); sfx('eat'); say('The party shares the ration.'); done(); return; }
  if (d.use === 'wear') { G.armor++; if (it === 'ward_amulet') [1, 3].forEach(k => { G.heroes[k].maxMp += 6; G.heroes[k].mp += 6; }); sfx('equip'); say(`${d.name} worn. Party armour is now ${G.armor}.`); done(); return; }
  if (d.use === 'equip') { G.heroes[d.hero].weapon = it; sfx('equip'); say(`${HEROES[d.hero].name} takes up the ${d.name.toLowerCase()}.`); done(); return; }
  if (it === 'scroll_flame') {
    const [fx, fy] = frontCell(), m = monsterAt(fx, fy);
    if (!m) { say('There is nothing in front of you to burn.'); return; }
    $('bag').classList.remove('open'); damageMonster(m, rnd(24, 34)); sfx('fire'); flashView('#ff8a1a'); say('Flames roar from the scroll!'); done(); return;
  }
  if (it === 'scroll_mend') { G.heroes.forEach((h, k) => { h.hp = Math.min(h.maxHp, Math.max(h.hp, 0) + 25); heroFloat(k, '+25', '#7dff7a'); }); sfx('heal'); say('Warm light washes over the party. The fallen rise.', 'gold'); done(); return; }
}

// ---------------------------------------------------------------- party UI
const partyEls = [];
function buildParty() {
  const box = $('party'); box.innerHTML = '';
  [0, 1, 2, 3].forEach(i => {
    const def = HEROES[i], el = document.createElement('div');
    el.className = 'hero' + (def.front ? ' front' : '');
    el.innerHTML = `<img class="pic" src="${TEX[def.pic].url}" alt="${def.name}"><div class="lv"></div>
      <div class="name">${def.name} <small>${def.cls}</small></div>
      <div class="bars"><div class="bar"><i></i><b></b></div>${def.mp ? '<div class="bar mp"><i></i><b></b></div>' : ''}</div>
      <div class="acts">${def.acts.map((a, k) => `<button class="act" data-h="${i}" data-a="${k}"><img src="${TEX[a.icon].url}" alt=""><span>${a.label}</span><div class="cd"></div></button>`).join('')}</div>`;
    box.appendChild(el);
    const bars = el.querySelectorAll('.bar');
    partyEls[i] = { el, hp: bars[0], mp: bars[1], acts: [...el.querySelectorAll('.act')], lv: el.querySelector('.lv'), last: '' };
  });
  box.querySelectorAll('.act').forEach(b => b.addEventListener('pointerdown', e => { e.preventDefault(); audioStart(); heroAct(+b.dataset.h, +b.dataset.a); }));
}
function updateParty(force) {
  G.heroes.forEach((h, i) => {
    const e = partyEls[i], def = HEROES[i];
    const sig = `${h.hp}|${h.maxHp}|${h.mp}|${h.maxMp}|${G.lvl}`;
    if (force || sig !== e.last) {
      e.last = sig;
      e.hp.querySelector('i').style.transform = `scaleX(${h.hp / h.maxHp})`; e.hp.querySelector('b').textContent = `${h.hp}/${h.maxHp}`;
      if (e.mp) { e.mp.querySelector('i').style.transform = `scaleX(${h.mp / h.maxMp})`; e.mp.querySelector('b').textContent = `${h.mp}/${h.maxMp}`; }
      e.el.classList.toggle('dead', h.hp <= 0); e.lv.textContent = 'L' + G.lvl;
    }
    def.acts.forEach((a, k) => {
      const frac = h.cd[k] > 0 ? h.cd[k] / a.cd : 0;
      e.acts[k].querySelector('.cd').style.transform = `scaleY(${frac})`;
      e.acts[k].classList.toggle('off', h.hp <= 0 || (a.mp && h.mp < a.mp));
    });
  });
  $('guard').textContent = G.guard > 0 ? `GUARD ${Math.ceil(G.guard)}` : '';
  const cd = DIRN[G.st.dir]; if ($('compass').textContent !== cd) $('compass').textContent = cd;
}
function heroFloat(i, text, color) {
  const e = partyEls[i].el, f = document.createElement('div');
  f.className = 'float'; f.textContent = text; f.style.color = color; f.style.left = '30px'; f.style.top = '8px';
  e.appendChild(f); setTimeout(() => f.remove(), 900);
}
function heroHurt(i) { const e = partyEls[i].el; e.classList.remove('hurt'); void e.offsetWidth; e.classList.add('hurt'); }
function floatAt(m, text, color) {
  const f = document.createElement('div'), wrap = $('viewwrap');
  f.className = 'float'; f.textContent = text; f.style.color = color;
  const x = m.sx !== undefined && m.sd < 8 ? m.sx / VW * 100 : 50, y = m.sy !== undefined && m.sd < 8 ? clamp(m.sy / VH * 100, 8, 70) : 35;
  f.style.left = x + '%'; f.style.top = y + '%';
  wrap.appendChild(f); setTimeout(() => f.remove(), 900);
}
function flashView(color) { const f = $('flash'); f.style.transition = 'none'; f.style.background = color; f.style.opacity = 0.35; requestAnimationFrame(() => { f.style.transition = 'opacity .3s'; f.style.opacity = 0; }); }
let warnTimer = 0;
function warn(rel) {
  const w = $('warn'); w.className = rel === 1 ? 'r' : rel === 3 ? 'l' : 'b';
  w.innerHTML = rel === 1 ? '&#9654;' : rel === 3 ? '&#9664;' : '&#9660;'; w.style.opacity = 1;
  clearTimeout(warnTimer); warnTimer = setTimeout(() => (w.style.opacity = 0), 700);
}
const logLines = [];
function say(text, kind) {
  logLines.push({ text, kind }); while (logLines.length > 2) logLines.shift();
  $('log').innerHTML = logLines.map(l => `<div style="${l.kind === 'gold' ? 'color:var(--gold)' : l.kind === 'bad' ? 'color:#ff7b6b' : ''}">${l.text}</div>`).join('');
}
function showDialog(text, buttons) {
  $('dialogtext').textContent = text;
  const b = $('dialogbtns'); b.innerHTML = '';
  (buttons || [['OK', () => {}]]).forEach(([label, fn], k) => {
    const el = document.createElement('button'); el.className = 'btn' + (k === 0 ? ' primary' : ''); el.textContent = label;
    el.addEventListener('click', () => { $('dialog').classList.remove('open'); fn(); }); b.appendChild(el);
  });
  $('dialog').classList.add('open');
}

// ---------------------------------------------------------------- map
function openMap() {
  const sheet = $('mapsheet'); sheet.classList.add('open');
  const c = $('mapcanvas'), st = G.st, w = L.w, h = L.h;
  $('mapname').textContent = L.lv.name;
  const cs = 12; c.width = w * cs; c.height = h * cs;
  const g = c.getContext('2d'); g.fillStyle = '#000'; g.fillRect(0, 0, c.width, c.height);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x; if (!st.seen[i]) continue;
    const t = st.cells[i];
    g.fillStyle = solidType(t) ? (t === 'stairs' ? '#f2c14e' : '#4a4036') : t === 'door' ? (st.doors[i].kind === 'gate' ? '#7d8a99' : st.doors[i].kind === 'locked' ? '#c9402f' : '#8a5a2b') : '#1f1a14';
    if (t === 'secret') g.fillStyle = '#4a4036';
    g.fillRect(x * cs, y * cs, cs, cs);
    if (!solidType(t)) { g.strokeStyle = '#2c251d'; g.strokeRect(x * cs + 0.5, y * cs + 0.5, cs - 1, cs - 1); }
    if (st.items[i] && st.items[i].length) { g.fillStyle = '#f2c14e'; g.fillRect(x * cs + 4, y * cs + 4, 4, 4); }
  }
  for (const key in st.decals) {
    const i = parseInt(key); if (!st.seen[i]) continue;
    const d = st.decals[key], x = i % w, y = (i / w) | 0, f = 'NESW'.indexOf(key.slice(-1));
    g.fillStyle = { lever: '#9fd3ff', fountain: '#3f7fd6', niche: '#f2c14e', text: '#efe2c6', torch: '#ff8a1a' }[d.type] || '#6b5a48';
    g.fillRect(x * cs + 3 + DX[f] * 4, y * cs + 3 + DY[f] * 4, 6, 6);
  }
  // party arrow
  const px = st.x * cs + cs / 2, py = st.y * cs + cs / 2, a = st.dir * Math.PI / 2;
  g.save(); g.translate(px, py); g.rotate(a); g.fillStyle = '#7dff7a';
  g.beginPath(); g.moveTo(0, -5); g.lineTo(4, 4); g.lineTo(-4, 4); g.closePath(); g.fill(); g.restore();
  sfx('turn');
}

// ---------------------------------------------------------------- end states
function lose() {
  G.mode = 'dead'; sfx('die');
  setTimeout(() => showDialog('Your party has fallen in the dark. The torches gutter out…', [['Rise again (last save)', () => { const s = loadSave(); if (s) { G = s; resume(); } else newGameStart(); }], ['Main menu', showTitle]]), 600);
}
function win() {
  G.mode = 'won'; checkpointClear();
  const mins = Math.round(G.time / 60);
  setTimeout(() => showDialog(`You lift the Everflame and its light fills the Sanctum. You carry it up through three floors of dark, and Brindle burns bright again.\n\nParty level ${G.lvl}, ${G.kills} foes defeated, ${G.gold} gold, ${mins} minutes.`, [['Play again', newGameStart], ['Main menu', showTitle]]), 400);
}
function checkpointClear() { try { localStorage.removeItem('lanternfall'); } catch (e) { /* ignore */ } }

// ---------------------------------------------------------------- audio (synthesised)
let AC = null, master = null, muted = false;
try { muted = localStorage.getItem('lanternfall-mute') === '1'; } catch (e) { /* ignore */ }
function audioStart() {
  if (AC || muted) { if (AC && AC.state === 'suspended') AC.resume(); return; }
  try {
    AC = new (window.AudioContext || window.webkitAudioContext)(); master = AC.createGain(); master.gain.value = 0.5; master.connect(AC.destination);
    // a low drone for atmosphere
    const g = AC.createGain(); g.gain.value = 0.035; g.connect(master);
    [55, 55.6, 82.4].forEach(f => { const o = AC.createOscillator(); o.type = 'sine'; o.frequency.value = f; o.connect(g); o.start(); });
  } catch (e) { AC = null; }
}
function env(node, t0, a, d, v) { node.gain.setValueAtTime(0.0001, t0); node.gain.exponentialRampToValueAtTime(v, t0 + a); node.gain.exponentialRampToValueAtTime(0.0001, t0 + a + d); }
function tone(f, d, type, v, f2, delay) {
  const t0 = AC.currentTime + (delay || 0), o = AC.createOscillator(), g = AC.createGain();
  o.type = type || 'square'; o.frequency.setValueAtTime(f, t0); if (f2) o.frequency.exponentialRampToValueAtTime(f2, t0 + d);
  env(g, t0, 0.005, d, v || 0.2); o.connect(g); g.connect(master); o.start(t0); o.stop(t0 + d + 0.05);
}
let noiseBuf = null;
function noise(d, v, freq, type, delay, q) {
  const t0 = AC.currentTime + (delay || 0);
  if (!noiseBuf) { noiseBuf = AC.createBuffer(1, AC.sampleRate, AC.sampleRate); const a = noiseBuf.getChannelData(0); for (let i = 0; i < a.length; i++) a[i] = Math.random() * 2 - 1; }
  const s = AC.createBufferSource(), f = AC.createBiquadFilter(), g = AC.createGain();
  s.buffer = noiseBuf; f.type = type || 'lowpass'; f.frequency.value = freq || 800; if (q) f.Q.value = q;
  env(g, t0, 0.005, d, v || 0.3); s.connect(f); f.connect(g); g.connect(master); s.start(t0); s.stop(t0 + d + 0.05);
}
function sfx(n) {
  if (!AC || muted) return;
  switch (n) {
    case 'step': noise(0.09, 0.25, 300); break;
    case 'turn': noise(0.06, 0.08, 1200, 'bandpass'); break;
    case 'bump': tone(70, 0.15, 'sine', 0.4, 40); break;
    case 'swing': noise(0.14, 0.18, 2500, 'bandpass', 0, 2); break;
    case 'hit': noise(0.1, 0.4, 1400); tone(140, 0.1, 'square', 0.15, 60); break;
    case 'shoot': noise(0.12, 0.15, 3000, 'highpass'); break;
    case 'cast': tone(300, 0.35, 'sawtooth', 0.08, 900); noise(0.3, 0.12, 2000, 'bandpass'); break;
    case 'fire': noise(0.45, 0.4, 700); tone(90, 0.3, 'sawtooth', 0.12, 40); break;
    case 'mhurt': tone(220, 0.12, 'square', 0.1, 120); break;
    case 'mdie': tone(300, 0.5, 'sawtooth', 0.12, 40); noise(0.4, 0.2, 500); break;
    case 'hurt': tone(180, 0.2, 'sawtooth', 0.18, 70); noise(0.1, 0.3, 900); break;
    case 'die': tone(220, 0.9, 'triangle', 0.25, 55); break;
    case 'door': noise(0.7, 0.35, 220); tone(50, 0.7, 'sine', 0.2, 35); break;
    case 'lever': tone(900, 0.04, 'square', 0.15); tone(500, 0.06, 'square', 0.12, 300, 0.06); break;
    case 'crumble': noise(1.1, 0.5, 400); noise(0.6, 0.3, 1500, 'bandpass', 0.2); break;
    case 'pickup': tone(660, 0.08, 'square', 0.1); tone(990, 0.12, 'square', 0.1, 0, 0.07); break;
    case 'coin': tone(1320, 0.07, 'square', 0.08); tone(1760, 0.15, 'square', 0.08, 0, 0.06); break;
    case 'heal': [523, 659, 784, 1046].forEach((f, i) => tone(f, 0.25, 'triangle', 0.12, 0, i * 0.07)); break;
    case 'drink': noise(0.25, 0.15, 900, 'bandpass', 0, 5); tone(400, 0.2, 'sine', 0.1, 700, 0.1); break;
    case 'eat': noise(0.08, 0.2, 1500, 'bandpass', 0); noise(0.08, 0.2, 1500, 'bandpass', 0.15); break;
    case 'equip': tone(300, 0.06, 'square', 0.12); noise(0.15, 0.2, 3000, 'highpass', 0.04); break;
    case 'guard': tone(200, 0.3, 'square', 0.1, 260); break;
    case 'magic': [392, 523, 659, 784, 1046].forEach((f, i) => tone(f, 0.4, 'sine', 0.1, 0, i * 0.08)); break;
    case 'levelup': [523, 659, 784, 1046, 1318].forEach((f, i) => tone(f, 0.3, 'square', 0.08, 0, i * 0.09)); break;
    case 'stairs': [0, 0.15, 0.3, 0.45].forEach(d => noise(0.08, 0.25, 300, 'lowpass', d)); break;
  }
}

// ---------------------------------------------------------------- input
const held = new Map();   // pointerId -> action, so holding a button keeps walking
function bindPad() {
  document.querySelectorAll('.pb').forEach(b => {
    const act = b.dataset.act;
    b.addEventListener('pointerdown', e => { e.preventDefault(); audioStart(); b.setPointerCapture(e.pointerId); held.set(e.pointerId, act); b.classList.add('on'); queueAct(act); });
    const up = e => { held.delete(e.pointerId); b.classList.remove('on'); };
    b.addEventListener('pointerup', up); b.addEventListener('pointercancel', up); b.addEventListener('lostpointercapture', up);
  });
  document.querySelectorAll('.sb').forEach(b => b.addEventListener('click', () => {
    audioStart(); if (G.mode !== 'play') return;
    const u = b.dataset.ui; if (u === 'bag') openBag(); else if (u === 'map') openMap(); else interact();
  }));
  document.querySelectorAll('[data-close]').forEach(b => b.addEventListener('click', () => { b.closest('.sheet').classList.remove('open'); renderFloorItems(); }));
  // swipe and tap on the view
  const vw = $('viewwrap'); let start = null;
  vw.addEventListener('pointerdown', e => { if (e.target.closest('button')) return; start = { x: e.clientX, y: e.clientY, t: performance.now() }; audioStart(); });
  vw.addEventListener('pointerup', e => {
    if (!start) return;
    const dx = e.clientX - start.x, dy = e.clientY - start.y, d = Math.hypot(dx, dy); start = null;
    if (d < 18) { interact(); return; }
    if (Math.abs(dx) > Math.abs(dy)) queueAct(dx < 0 ? 'turnR' : 'turnL'); else queueAct(dy < 0 ? 'fwd' : 'back');
  });
  vw.addEventListener('pointercancel', () => (start = null));
  // keyboard for desktop
  const keys = { ArrowUp: 'fwd', w: 'fwd', W: 'fwd', ArrowDown: 'back', s: 'back', S: 'back', q: 'turnL', Q: 'turnL', e: 'turnR', E: 'turnR',
    ArrowLeft: 'turnL', ArrowRight: 'turnR', a: 'left', A: 'left', d: 'right', D: 'right' };
  addEventListener('keydown', e => {
    audioStart();
    if (!G || G.mode !== 'play') return;
    if ($('bag').classList.contains('open') || $('mapsheet').classList.contains('open')) { if (e.key === 'Escape') document.querySelectorAll('.sheet').forEach(s => s.classList.remove('open')); return; }
    if (keys[e.key]) { e.preventDefault(); queueAct(keys[e.key]); return; }
    if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); interact(); }
    if (e.key === 'i' || e.key === 'b') openBag();
    if (e.key === 'm') openMap();
    const n = '12345678'.indexOf(e.key); if (n >= 0) heroAct(n >> 1, n & 1);
  });
}
let queued = null;
function queueAct(a) { if (!G || G.mode !== 'play') return; if (!tryAct(a)) queued = G.anim ? a : null; }

// ---------------------------------------------------------------- main loop
let last = 0;
function loop(now) {
  const dt = Math.min(0.05, (now - last) / 1000 || 0); last = now;
  if (G && L) {
    if (G.mode === 'play' || G.mode === 'fade') {
      G.time += dt;
      if (G.anim) {
        const a = G.anim; a.t += dt; const k = Math.min(1, a.t / a.dur), e = k < 0.5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
        G.cam.x = a.fx + (a.tx - a.fx) * e; G.cam.y = a.fy + (a.ty - a.fy) * e; G.cam.a = a.fa + (a.ta - a.fa) * e;
        if (k >= 1) {
          G.anim = null; G.cam.a = Math.atan2(Math.sin(G.cam.a), Math.cos(G.cam.a)); afterMove();
          const next = queued || [...held.values()].pop(); queued = null;
          if (next) tryAct(next);
        }
      }
      for (const k in G.st.doors) { const d = G.st.doors[k]; if (d.open !== d.target) d.open = d.target ? Math.min(1, d.open + dt * 1.6) : Math.max(0, d.open - dt * 1.6); }
      G.heroes.forEach(h => {
        h.cd = h.cd.map(c => Math.max(0, c - dt));
        if (h.maxMp && h.hp > 0 && h.mp < h.maxMp) { h.regen = (h.regen || 0) + dt; if (h.regen > 3) { h.regen = 0; h.mp++; } }
      });
      if (G.guard > 0) G.guard -= dt;
      if (G.shake > 0) G.shake = Math.max(0, G.shake - dt * 3);
      updateMonsters(dt); updateFx(dt); updateParty();
    }
    render(now / 1000);
  }
  requestAnimationFrame(loop);
}

// ---------------------------------------------------------------- layout & screens
function layout() {
  const app = $('app'), vw = $('viewwrap');
  const other = $('log').offsetHeight + $('party').offsetHeight + 130 + 5 * 4 + 14;
  const wide = innerWidth >= 560 && innerWidth > innerHeight;
  if (wide) { vw.style.width = ''; return; }
  const maxW = Math.min(app.clientWidth - 12, 508), byH = (innerHeight - other) * 1.2;
  vw.style.width = Math.max(150, Math.min(maxW, byH)) + 'px';
}
function showTitle() {
  G = G && G.mode === 'won' ? null : G;
  $('title').style.display = 'flex';
  $('continue').style.display = loadSave() ? '' : 'none';
}
function newGameStart() { $('title').style.display = 'none'; newGame(); G.mode = 'play'; logLines.length = 0; say(`${L.lv.name}. Find the stairs down.`, 'gold'); updateParty(true); }
function resume() {
  $('title').style.display = 'none'; G.mode = 'play'; G.fx = []; G.shake = 0; G.guard = 0; G.anim = null;
  buildLevel(); distField = null; logLines.length = 0; say(`${L.lv.name}. You gather your wits.`, 'gold'); updateParty(true);
}
async function main() {
  await loadAssets();
  $('title').style.backgroundImage = `url(${TEX.title.url})`;
  buildParty(); bindPad(); layout();
  addEventListener('resize', layout);
  $('newgame').addEventListener('click', () => { audioStart(); newGameStart(); });
  $('continue').addEventListener('click', () => { audioStart(); const s = loadSave(); if (s) { G = s; resume(); } });
  const sb = $('soundbtn'); sb.textContent = 'Sound: ' + (muted ? 'off' : 'on');
  sb.addEventListener('click', () => {
    muted = !muted; sb.textContent = 'Sound: ' + (muted ? 'off' : 'on');
    try { localStorage.setItem('lanternfall-mute', muted ? '1' : '0'); } catch (e) { /* ignore */ }
    if (muted && AC) { AC.close(); AC = null; } else audioStart();
  });
  $('loading').style.display = 'none';
  showTitle();
  requestAnimationFrame(loop);
  const q = new URLSearchParams(location.search);   // ?play skips the title (used for screenshots and tests)
  if (q.has('play')) { newGameStart(); if (q.get('floor')) enterFloor(+q.get('floor'), true); }
  window.LF = { get G() { return G; }, tryAct, interact, heroAct, enterFloor, openBag, openMap, pickUp, useItem,
    tp(x, y, dir) { G.st.x = x; G.st.y = y; G.st.dir = dir; G.anim = null; G.cam = { x: x + 0.5, y: y + 0.5, a: dir * Math.PI / 2 - Math.PI / 2 }; afterMove(); distField = null; } };
}
main();
})();
