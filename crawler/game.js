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
const HEROES_NAMES = ['Brynja', 'Oswin', 'Sylka', 'Alder'];
const ITEMS = {
  heal: { name: 'Healing draught', desc: 'Restores 30 health to one hero.', use: 'hero' },
  mana: { name: 'Mana draught', desc: 'Restores 18 mana to Oswin or Alder.', use: 'caster' },
  ration: { name: 'Trail ration', desc: 'Bread and hard cheese. Everyone regains 12 health.', use: 'party' },
  iron_key: { name: 'Iron key', desc: 'Opens a locked door in the Old Cellars.', key: true },
  bone_key: { name: 'Bone key', desc: 'Opens a locked door in the Bone Halls.', key: true },
  ember_key: { name: 'Ember key', desc: 'Opens the door of the Ember Sanctum.', key: true },
  scroll_flame: { name: 'Scroll of flame', desc: 'Read it to burn whatever stands in front of you for 24 to 34.', use: 'read' },
  scroll_mend: { name: 'Scroll of mending', desc: 'Read it to heal the whole party for 25 and raise the fallen.', use: 'read' },
  sun_rune: { name: 'Sun rune', desc: 'A heavy golden disc. Something in these halls is shaped to hold it.' },
  gold: { name: 'Gold coins', desc: 'Treasure. Brindle will remember your generosity.', gold: true },
  everflame: { name: 'The Everflame', desc: 'The lantern of Brindle, burning bright again.' },
};
// Gear: weapons come in five tiers, armour in four, and every hero has a weapon and four armour slots.
const W_TIERS = ['Wooden', 'Stone', 'Copper', 'Iron', 'Crystal'], A_TIERS = [null, 'Leather', 'Copper', 'Iron', 'Crystal'];
const TIER_COLORS = ['#a0703c', '#9a9a9a', '#e08a45', '#d4d8de', '#6fe8f5'];
const WEAPONS = {
  sword: { noun: 'sword', dmg: [[4, 7], [5, 9], [7, 11], [9, 14], [12, 18]], hero: 0, names: ['Wooden sword', 'Stone sword', 'Copper sword', 'Iron sword', 'Crystal sword'] },
  mace: { noun: 'mace', dmg: [[3, 6], [4, 8], [6, 10], [8, 12], [10, 16]], hero: 1, names: ['Wooden club', 'Stone mace', 'Copper mace', 'Iron mace', 'Crystal mace'] },
  bow: { noun: 'bow', dmg: [[3, 6], [4, 8], [6, 10], [8, 13], [11, 17]], hero: 2, names: ['Wooden bow', 'Sinew bow', 'Copper bow', 'Iron bow', 'Crystal bow'] },
  staff: { noun: 'staff', dmg: [[2, 4], [3, 5], [4, 7], [5, 9], [7, 12]], hero: 3, names: ['Wooden staff', 'Stone staff', 'Copper staff', 'Iron staff', 'Crystal staff'] },
};
const ARMOUR = {
  helm: { label: 'Helmet', pts: [0, 1, 2, 2, 3], names: [null, 'Leather cap', 'Copper helmet', 'Iron helmet', 'Crystal helmet'] },
  chest: { label: 'Chest', pts: [0, 3, 4, 6, 8], names: [null, 'Leather tunic', 'Copper chestplate', 'Iron chestplate', 'Crystal chestplate'] },
  legs: { label: 'Legs', pts: [0, 2, 3, 5, 6], names: [null, 'Leather trousers', 'Copper leggings', 'Iron leggings', 'Crystal leggings'] },
  boots: { label: 'Boots', pts: [0, 1, 1, 2, 3], names: [null, 'Leather boots', 'Copper boots', 'Iron boots', 'Crystal boots'] },
};
const SLOTS = ['weapon', 'helm', 'chest', 'legs', 'boots'];
for (const [k, w] of Object.entries(WEAPONS)) w.names.forEach((n, t) => {
  ITEMS[k + t] = { name: n, gear: 'weapon', kind: k, tier: t, desc: `${HEROES_NAMES[w.hero]}'s weapon. ${w.dmg[t][0]} to ${w.dmg[t][1]} damage${k === 'staff' && t ? `, and Firebolt +${t * 2}` : ''}${k === 'bow' ? ' (aimed shots double it)' : ''}.` };
});
for (const [k, a] of Object.entries(ARMOUR)) a.names.forEach((n, t) => {
  if (t) ITEMS[k + t] = { name: n, gear: k, tier: t, desc: `${a.label} armour for any hero. +${a.pts[t]} armour (each point blocks 3% of damage, up to 60%).` };
});
const MONSTERS = {
  rat: { name: 'Tunnel rat', hp: 11, dmg: [1, 4], atk: 1.2, move: 0.7, xp: 4, h: 0.5 },
  slime: { name: 'Bone slime', hp: 26, dmg: [2, 6], atk: 1.7, move: 1.6, xp: 9, h: 0.6, drop: 0.25 },
  orc: { name: 'Cave orc', hp: 22, dmg: [3, 7], atk: 1.3, move: 0.95, xp: 11, h: 0.86, drop: 0.4 },
  skeleton: { name: 'Skeleton archer', hp: 34, dmg: [3, 7], atk: 1.4, move: 1.1, xp: 16, h: 0.92, armor: 1, drop: 0.4, ranged: 3.4, rdmg: [3, 7], rfx: 'fx_bolt', rflash: '#e8e0c8' },
  spider: { name: 'Crypt spider', hp: 26, dmg: [4, 8], atk: 1.0, move: 0.6, xp: 14, h: 0.5, drop: 0.25 },
  golem: { name: 'Moss golem', hp: 70, dmg: [6, 12], atk: 1.9, move: 1.7, xp: 26, h: 1.05, armor: 1, drop: 0.55 },
  mimic: { name: 'Mimic', hp: 70, dmg: [6, 11], atk: 1.3, move: 1.3, xp: 30, h: 0.55, mimic: true, drop: 1, gearDrop: true },
  drake: { name: 'Moss drake', hp: 170, dmg: [7, 13], atk: 1.5, move: 0.9, xp: 70, h: 0.9, armor: 1, ranged: 5.5, rdmg: [8, 13], rfx: 'fx_acid', rflash: '#5cff7a', loot: 'chest3' },
  imp: { name: 'Ember imp', hp: 32, dmg: [5, 9], atk: 1.1, move: 0.65, xp: 20, h: 0.6, fly: 0.25, drop: 0.3 },
  magma: { name: 'Magma golem', hp: 100, dmg: [8, 14], atk: 1.6, move: 1.3, xp: 40, h: 1.05, armor: 2, drop: 0.75 },
  vampire: { name: 'Lord Vesper', hp: 340, dmg: [10, 17], atk: 1.4, move: 1.6, xp: 0, h: 1.0, armor: 2, boss: true, ranged: 4.2, rdmg: [10, 15], rfx: 'fx_blood', rflash: '#c0142a' },
};
const HEROES = [
  { name: 'Brynja', cls: 'Shieldmaiden', pic: 'b_fighter', pf: 'pf_fighter', hp: 44, mp: 0, front: true, wkind: 'sword', look: { skin: '#d49a72', hair: '#a4532a', braids: true, eye: '#3d7a3a', cloth: '#6a7480', trim: '#4a3020', shield: true },
    acts: [{ id: 'melee', label: 'Sword', cd: 1.1 }, { id: 'guard', icon: 's_guard', label: 'Guard', cd: 14 }] },
  { name: 'Oswin', cls: 'Cleric', pic: 'b_cleric', pf: 'pf_cleric', hp: 36, mp: 20, front: true, wkind: 'mace', look: { skin: '#c98d66', hair: '#1d1712', eye: '#2a1a12', cloth: '#ece6d6', trim: '#d4a531', sun: true },
    acts: [{ id: 'melee', label: 'Mace', cd: 1.2 }, { id: 'heal', icon: 's_heal', label: 'Heal', cd: 2.5, mp: 6 }] },
  { name: 'Sylka', cls: 'Ranger', pic: 'b_ranger', pf: 'pf_ranger', hp: 32, mp: 0, wkind: 'bow', look: { skin: '#dca57c', hair: '#5a3a1e', hood: '#2f6b3a', eye: '#3d7a3a', cloth: '#6b4a2e', trim: '#3a2a1c', strap: true },
    acts: [{ id: 'shoot', label: 'Bow', cd: 1.3 }, { id: 'aimed', icon: 's_aim', label: 'Aimed shot', cd: 9 }] },
  { name: 'Alder', cls: 'Wizard', pic: 'b_mage', pf: 'pf_mage', hp: 24, mp: 26, wkind: 'staff', look: { skin: '#e2b48e', hair: '#c9c9cf', beard: '#dcdce2', longBeard: true, eye: '#6a3fb0', cloth: '#26357e', trim: '#d4a531', hat: '#2a3c8c', robe: true },
    acts: [{ id: 'shoot', label: 'Spark', cd: 1.4 }, { id: 'fire', icon: 's_fire', label: 'Firebolt', cd: 2.2, mp: 5 }] },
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
  ...Object.keys(MONSTERS), ...Object.keys(MONSTERS).flatMap(k => [k + '_s', k + '_b']), 'mimic_c', 'pf_fighter', 'pf_cleric', 'pf_ranger', 'pf_mage', ...Object.keys(ITEMS).filter(k => !ITEMS[k].gear), 's_guard', 's_aim', 's_heal', 's_fire',
  ...Object.keys(ITEMS).filter(k => ITEMS[k].gear).map(k => 'g_' + k), 'b_fighter', 'b_cleric', 'b_ranger', 'b_mage', 'title'];
const itex = it => TEX[ITEMS[it] && ITEMS[it].gear ? 'g_' + it : it];
const icon = it => (itex(it) || {}).url;

const BUILD = 'dev';   // the site build stamps the commit here, so a new version never mixes with cached files
function canvasOf(w, h) { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; }
function texFromCanvas(c, url) {
  const d = c.getContext('2d').getImageData(0, 0, c.width, c.height);
  return { w: c.width, h: c.height, px: new Uint32Array(d.data.buffer.slice(0)), url: url || c.toDataURL(), cv: c };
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
    const im = await loadImg(`assets/${n}.png?v=${BUILD}`);
    if (!im && /_[sbc]$|^pf_/.test(n)) return;
    let c;
    if (im) { c = canvasOf(im.width, im.height); c.getContext('2d').drawImage(im, 0, 0); }
    else c = placeholder(n);
    TEX[n] = texFromCanvas(c, im ? `assets/${n}.png?v=${BUILD}` : null);
  }));
  makeGate(); makeFx();
  for (const k of Object.keys(MONSTERS)) if (TEX[k + '_s']) {   // mirrored side view, for monsters walking to the left
    const t = TEX[k + '_s'], c = canvasOf(t.w, t.h), g = c.getContext('2d'); g.translate(t.w, 0); g.scale(-1, 1); g.drawImage(t.cv, 0, 0);
    TEX[k + '_l'] = texFromCanvas(c);
  }
}
// Which view of a monster the party sees: front when it faces the camera, back when it faces away, else a side.
function monTex(m) {
  if (MONSTERS[m.type].mimic && !m.awake && TEX.mimic_c) return TEX.mimic_c;
  const t = TEX[m.type]; if (!TEX[m.type + '_s'] || m.face === undefined) return t;
  const c = G.cam, fx = DX[m.face], fy = DY[m.face], vx = c.x - (m.rx ?? m.x) - 0.5, vy = c.y - (m.ry ?? m.y) - 0.5;
  const a = Math.atan2(fx * vy - fy * vx, fx * vx + fy * vy);
  if (Math.abs(a) < Math.PI / 4) return t;
  if (Math.abs(a) > Math.PI * 3 / 4) return TEX[m.type + '_b'] || t;
  return (fx * -Math.sin(c.a) + fy * Math.cos(c.a)) > 0 ? TEX[m.type + '_s'] : TEX[m.type + '_l'];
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
  ball('fx_fire', '#fff3b0', '#ff7a1a'); ball('fx_spark', '#ffffff', '#6fc3ff'); ball('fx_lich', '#ffd6ff', '#b03cff'); ball('fx_acid', '#eaffb0', '#4fd13a'); ball('fx_blood', '#ffd0d0', '#c0142a'); ball('fx_bolt', '#ffffff', '#cfc6a8');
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
        if (flicker) {   // brighten or dim the flame pixels a little: four steps of a slow torch glow
          const r = c & 255, gg = (c >> 8) & 255, bb = (c >> 16) & 255;
          if (r > 170 && r > bb + 60) { const f = [0.92, 0.97, 1.02, 1.07][flicker - 1]; o = 0xff000000 | (Math.min(255, bb * f) << 16) | (Math.min(255, gg * f) << 8) | Math.min(255, r * f); }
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
    heroes: HEROES.map(h => ({ hp: h.hp, maxHp: h.hp, mp: h.mp, maxMp: h.mp, cd: [0, 0], kills: 0, gear: { weapon: h.wkind + '0', helm: null, chest: null, legs: null, boots: null } })),
  };
  enterFloor(0, true);
}
function enterFloor(i, fresh) {
  const lv = LEVELS[i];
  G.floor = i;
  ambience(i);
  const w = lv.map[0].length, h = lv.map.length;
  const st = { cells: [], doors: {}, items: {}, monsters: [], decals: {}, seen: new Array(w * h).fill(0), x: 0, y: 0, dir: lv.startDir };
  let mid = 0;
  lv.map.forEach((row, y) => [...row].forEach((ch, x) => {
    const idx = y * w + x; let t = 'floor';
    if (ch === '#') t = 'wall'; else if (ch === '%') t = 'wall2'; else if (ch === 'S') t = 'secret';
    else if (ch === '>') t = 'stairs'; else if (ch === '<') t = 'stairs_up';
    else if ('DLG'.includes(ch)) { t = 'door'; st.doors[idx] = { kind: { D: 'door', L: 'locked', G: 'gate' }[ch], open: 0, target: 0 }; }
    else if (ch === '@') { st.x = x; st.y = y; }
    else if (lv.monsters[ch]) { const type = lv.monsters[ch], m = MONSTERS[type]; st.monsters.push({ id: mid++, type, x, y, hp: m.hp, cdA: 1, cdM: 1 + Math.random(), awake: false, face: rnd(0, 3), turnT: 2 + Math.random() * 4 }); }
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
function checkpoint() { try { localStorage.setItem('lanternfall2', JSON.stringify(G)); } catch (e) { /* storage may be blocked */ } }
function loadSave() { try { const s = localStorage.getItem('lanternfall2'); return s ? JSON.parse(s) : null; } catch (e) { return null; } }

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
  const v = L.lv.ambient + Math.max(0, 1.1 - d * 0.26) + s * 0.8;
  return Math.round(clamp(v, 0, 1.25) * 12) / 12 * flick;   // the flicker scales the whole band, so band edges never jump
}
function shade(c, l, warm) {
  const r = (c & 255) * l, g = ((c >> 8) & 255) * l * (warm ? 0.9 : 1), b = ((c >> 16) & 255) * l * (warm ? 0.78 : 1);
  return 0xff000000 | ((b > 255 ? 255 : b) << 16) | ((g > 255 ? 255 : g) << 8) | (r > 255 ? 255 : r);
}

function render(t) {
  const cam = camera(), lv = L.lv, st = G.st, w = L.w;
  flick = 0.975 + Math.sin(t * 1.1) * 0.015 + Math.sin(t * 1.9 + 1) * 0.01;   // a slow, gentle breathing of the torchlight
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
  const frame = 1 + Math.round((Math.sin(t * 1.6) * 0.5 + 0.5) * 3);   // wall torches swell and fade slowly through four steps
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
    const sq = m.type === 'slime' ? 1 + Math.sin(t * 4 + m.id) * 0.05 : 1;   // only the slime wobbles; other sprites hold still so their pixels never shimmer
    list.push({ x, y, z, h: def.h * sq, tex: monTex(m), m });
  }
  const r = 7;
  for (let yy = Math.max(0, Math.floor(cam.y) - r); yy <= Math.min(L.h - 1, Math.floor(cam.y) + r); yy++)
    for (let xx = Math.max(0, Math.floor(cam.x) - r); xx <= Math.min(w - 1, Math.floor(cam.x) + r); xx++) {
      const its = st.items[yy * w + xx]; if (!its) continue;
      its.forEach((it, k) => list.push({ x: xx + 0.5 + [0, 0.22, -0.22, 0.1][k % 4], y: yy + 0.5 + [0, 0.15, 0.12, -0.2][k % 4], z: 0, h: it === 'everflame' ? 0.34 : 0.22, tex: itex(it), item: true, glow: it === 'everflame' }));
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
      G.bag.splice(k, 1); d.kind = 'door'; say(`The ${ITEMS[key].name.toLowerCase()} turns in the lock.`); sfx('unlock');
    }
    if (d.target && monsterAt(fx, fy)) { say('Something is in the way.'); return; }
    d.target = d.target ? 0 : 1; sfx(d.kind === 'gate' ? 'gate' : 'door'); return;
  }
  if (t === 'secret') { st.cells[idx] = 'floor'; say('The cracked wall crumbles away. A hidden room!', 'gold'); sfx('crumble'); G.shake = 1; return; }
  if (t === 'stairs') { descend(); return; }
  const face = DIRN[(st.dir + 2) % 4], dec = st.decals[idx + face];
  if (dec) {
    if (dec.type === 'lever') {
      dec.on = !dec.on; sfx('lever');
      const gi = dec.gate[1] * L.w + dec.gate[0]; st.doors[gi].target = dec.on ? 1 : 0;
      say(dec.on ? 'You pull the lever. Somewhere, iron grinds against stone.' : 'You push the lever back. A gate rattles down.');
      setTimeout(() => sfx('gate'), 250); return;
    }
    if (dec.type === 'niche') {
      if (dec.on) { say('The sun rune sits in the niche, warm to the touch.'); return; }
      const k = G.bag.indexOf(dec.item);
      if (k < 0) { say('An empty niche with a sun carved above it. Something round belongs here.'); return; }
      G.bag.splice(k, 1); dec.on = true; st.doors[dec.gate[1] * L.w + dec.gate[0]].target = 1;
      say('You set the sun rune into the niche. It flares, and a gate rises nearby.', 'gold'); sfx('magic'); setTimeout(() => sfx('gate'), 300); return;
    }
    if (dec.type === 'fountain') {
      let n = 0;
      G.heroes.forEach((h, i) => { if (h.hp < h.maxHp || h.mp < h.maxMp) n++; h.hp = h.maxHp; h.mp = h.maxMp; });
      say(n ? 'The cold water restores everyone. (Progress saved.)' : 'The water is cold and clear. (Progress saved.)', 'gold'); sfx('fountain'); checkpoint(); updateParty(true); return;
    }
    if (dec.type === 'text') { showDialog(dec.text); return; }
    say(DECAL_TEXT[dec.type] || 'Nothing happens.'); return;
  }
  if (solidType(t)) { say('Solid stone.'); return; }
  const its = st.items[idx];
  if (its && its.length) { say('Step closer to pick that up.'); return; }
  const mm = monsterAt(fx, fy);
  if (mm && MONSTERS[mm.type].mimic && !mm.awake) { wakeMimic(mm); return; }
  if (mm) { say('Use a hero’s weapon to attack.'); return; }
  say('Nothing here.');
}
function pickUp(k) {
  const st = G.st, idx = st.y * L.w + st.x, its = st.items[idx]; if (!its || !its[k]) return;
  const it = its[k];
  if (ITEMS[it].gold) { G.gold += rnd(15, 40); its.splice(k, 1); say(`Gold! The purse now holds ${G.gold} coins.`, 'gold'); sfx('coin'); renderFloorItems(); return; }
  if (it === 'everflame') { its.splice(k, 1); G.bag.push(it); sfx('levelup'); win(); return; }
  if (G.bag.length >= 16) { say('The bag is full.'); return; }
  its.splice(k, 1); G.bag.push(it); sfx(ITEMS[it].gear ? 'pickup_gear' : 'pickup'); renderFloorItems();
  const up = upgradeFor(it);
  say(ITEMS[it].gear ? `Picked up: ${ITEMS[it].name}.` + (up.length ? ` An upgrade for ${up.map(i => HEROES[i].name).join(' and ')}: tap a portrait to equip it.` : '') : `Picked up: ${ITEMS[it].name}.`, ITEMS[it].gear && up.length ? 'gold' : '');
}
// UI panels are patched in place, never torn down and rebuilt, so nothing blinks while images reload.
function setImg(img, url) { if (url && img.getAttribute('src') !== url) img.src = url; }
function patch(el, html) { if (el._html !== html) { el._html = html; el.innerHTML = html; } }
function renderFloorItems() {
  const box = $('floor');
  const its = G && G.st ? G.st.items[G.st.y * L.w + G.st.x] || [] : [];
  while (box.children.length > its.length) box.lastChild.remove();
  while (box.children.length < its.length) {
    const k = box.children.length, b = document.createElement('button'); b.appendChild(document.createElement('img'));
    b.addEventListener('pointerdown', e => { e.stopPropagation(); e.preventDefault(); pickUp(k); });
    box.appendChild(b);
  }
  its.forEach((it, k) => { const img = box.children[k].firstChild; setImg(img, icon(it)); img.alt = ITEMS[it].name; });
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
  const w = ITEMS[h.gear.weapon], wr = WEAPONS[w.kind].dmg[w.tier];
  let dmg = rnd(wr[0], wr[1]) + G.dmgBonus;
  if (a.id === 'aimed') dmg = rnd(wr[0], wr[1]) * 2 + G.dmgBonus;
  if (a.id === 'fire') dmg = rnd(11, 16) + w.tier * 2 + G.dmgBonus;
  if (a.id === 'melee') {
    const [fx, fy] = frontCell(), m = monsterAt(fx, fy);
    h.cd[ai] = a.cd;
    if (!m) { say(`${def.name} swings at the air.`); sfx('swing_' + w.kind); h.cd[ai] = 0.5; return; }
    if (Math.random() < 0.12) { floatAt(m, 'miss', '#ccc'); sfx('swing_' + w.kind); return; }
    sfx('hit_' + w.kind); if (MONSTERS[m.type].armor) sfx('clank'); damageMonster(m, dmg, hi); return;
  }
  if (a.id === 'shoot' || a.id === 'aimed' || a.id === 'fire') {
    const tg = lineTarget(6);
    if (a.mp) h.mp -= a.mp;
    h.cd[ai] = a.cd;
    const fxName = a.id === 'fire' ? 'fx_fire' : hi === 3 ? 'fx_spark' : 'fx_arrow';
    shoot(fxName, tg.dist, () => {
      if (!tg.m || tg.m.dead) { if (a.id === 'fire') say('The firebolt bursts against the stone.'); return; }
      if (a.id === 'shoot' && Math.random() < 0.1) { floatAt(tg.m, 'miss', '#ccc'); return; }
      sfx(a.id === 'fire' ? 'fire' : w.kind === 'bow' ? 'arrowhit' : 'zaphit', tg.m); damageMonster(tg.m, dmg, hi);
    });
    sfx(a.id === 'fire' ? 'firebolt' : a.id === 'aimed' ? 'bow_aimed' : w.kind === 'bow' ? 'bow' : 'zap');
    return;
  }
  if (a.id === 'guard') { G.guard = 5; h.cd[ai] = a.cd; say('Brynja raises her shield. The party takes half damage for 5 seconds.'); sfx('guard'); return; }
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
function wakeMimic(m) {
  m.awake = true; m.face = dirTo(m.x, m.y, G.st.x, G.st.y); m.cdA = 0.5;
  say('The chest creaks open. Teeth! It is a mimic!', 'bad'); sfx('mspot', m); G.shake = 0.5;
}
function damageMonster(m, dmg, hi) {
  const def = MONSTERS[m.type];
  if (def.mimic && !m.awake) wakeMimic(m);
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
    say('Vesper hisses and calls imps out of the brazier fire!', 'bad'); sfx('summon', m); flashView('#ff7a1a');
  }
  if (m.hp <= 0) {
    m.dead = true; m.dieT = 0.6; G.kills++; sfx('mdie', m);
    if (hi !== undefined) G.heroes[hi].kills = (G.heroes[hi].kills || 0) + 1;
    say(def.boss ? 'Lord Vesper crumbles to dust. Something bright falls to the floor!' : `The ${def.name.toLowerCase()} is slain. +${def.xp} xp`, def.boss ? 'gold' : '');
    const table = L.lv.drops || [];
    const idx = m.y * L.w + m.x, drop = def.boss ? 'everflame' : def.loot ? def.loot : def.gearDrop && table.length ? table[rnd(0, table.length - 1)] : (Math.random() < (def.drop || 0)
      ? (table.length && Math.random() < 0.55 ? table[rnd(0, table.length - 1)] : ['heal', 'ration', 'gold', 'mana'][rnd(0, 3)]) : null);
    if (drop) (G.st.items[idx] = G.st.items[idx] || []).push(drop);
    if (idx === G.st.y * L.w + G.st.x) renderFloorItems();
    gainXp(def.xp);
  } else sfx('mhurt', m);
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
  const rd = def.rdmg || [10, 15];
  let dmg = ranged ? rnd(rd[0], rd[1]) : rnd(def.dmg[0], def.dmg[1]);
  const h = G.heroes[i];
  dmg = Math.max(1, Math.round(dmg * (1 - armourCut(h))));
  if (G.guard > 0) dmg = Math.max(1, Math.round(dmg / 2));
  h.hp = Math.max(0, h.hp - dmg);
  heroFloat(i, '-' + dmg, '#ff6b5a'); heroHurt(i);
  if (ranged) { G.shake = 0.8; flashView(def.rflash || '#b03cff'); sfx(m.type === 'skeleton' ? 'arrowhit' : m.type === 'drake' ? 'fire' : 'zaphit'); } else { m.lunge = 0.35; G.shake = 0.6; flashView('#ff2a1a'); sfx('mattack', m); }
  sfx('hurt'); sfx('ouch' + i); if (G.guard > 0) sfx('shield'); else if (armourCut(h) >= 0.2) sfx('block');
  // warn about attacks from the side or behind
  const st = G.st, rel = ((dirTo(st.x, st.y, m.x, m.y) - st.dir) + 4) % 4;
  if (rel !== 0) warn(rel);
  if (h.hp <= 0) { say(`${HEROES[i].name} falls!`, 'bad'); sfx('fall'); }
  if (G.heroes.every(x => x.hp <= 0)) lose();
}
function armourPts(h) { return ['helm', 'chest', 'legs', 'boots'].reduce((s, k) => s + (h.gear[k] ? ARMOUR[k].pts[ITEMS[h.gear[k]].tier] : 0), 0); }
function armourCut(h) { return Math.min(0.6, armourPts(h) * 0.03); }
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
    if (!m.awake && def.mimic) { if (dist === 1) wakeMimic(m); continue; }
    if (!m.awake) {
      if ((m.turnT = (m.turnT ?? 3) - dt) <= 0) { m.turnT = 3 + Math.random() * 4; m.face = (m.face + (Math.random() < 0.5 ? 1 : 3)) % 4; }
      if (dist >= 0 && dist <= (def.boss ? 5 : 4)) { m.awake = true; m.face = dirTo(m.x, m.y, st.x, st.y); m.cdA = Math.max(m.cdA, 0.8); sfx('mspot', m); if (def.boss) say('A cold voice: “Brindle will stay dark. The flame is mine.”', 'bad'); }
      continue;
    }
    if (G.mode !== 'play') continue;
    const adj = Math.abs(m.x - st.x) + Math.abs(m.y - st.y) === 1 && dist === 1;
    if (adj) m.face = dirTo(m.x, m.y, st.x, st.y);
    if (adj) { if (m.cdA <= 0) { monsterAttack(m, false); m.cdA = def.atk * (0.85 + Math.random() * 0.3); } continue; }
    if (def.ranged && m.cdR === undefined) m.cdR = 2;
    if (def.ranged && (m.cdR -= dt) <= 0 && clearLine(m.x, m.y, st.x, st.y)) {
      m.cdR = def.ranged; m.lunge = 0.35; m.face = dirTo(m.x, m.y, st.x, st.y); sfx('mshoot', m);
      const c = G.cam; G.fx.push({ tex: def.rfx || 'fx_lich', x: m.x + 0.5, y: m.y + 0.5, z: 0.5, h: 0.22, vx: c.x - m.x - 0.5, vy: c.y - m.y - 0.5, speed: 0, life: 0.5, t0: 0.5, enemy: true, onHit: () => monsterAttack(m, true) });
      continue;
    }
    if (m.cdM <= 0 && dist > 0) {
      let best = null, bd = dist;
      for (let k = 0; k < 4; k++) {
        const nx = m.x + DX[k], ny = m.y + DY[k], dd = distField[ny * w + nx];
        if (dd >= 0 && dd < bd && !monsterAt(nx, ny) && !(nx === st.x && ny === st.y)) { bd = dd; best = [nx, ny]; }
      }
      if (best) { if (m.rx === undefined) { m.rx = m.x; m.ry = m.y; } m.face = dirTo(m.x, m.y, best[0], best[1]); m.x = best[0]; m.y = best[1]; if (dist <= 5) sfx('mmove', m); }
      else m.face = dirTo(m.x, m.y, st.x, st.y);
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
  selItem = -1; renderBag(); $('bag').classList.add('open'); sfx('open');
}
let bagSlots = null;
function renderBag() {
  const grid = $('baggrid');
  if (!bagSlots) {
    bagSlots = [];
    for (let i = 0; i < 16; i++) {
      const s = document.createElement('button'); s.className = 'slot'; s.innerHTML = '<img alt=""><i class="up">&#9650;</i>';
      s.addEventListener('click', () => { selItem = G.bag[i] ? i : -1; renderBag(); if (G.bag[i]) sfx('tick'); });
      grid.appendChild(s); bagSlots.push({ s, img: s.firstChild, up: s.lastChild });
    }
    $('iteminfo').addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b) return;
      const it = G.bag[selItem]; if (!it) return;
      if (b.dataset.use !== undefined) useItem(selItem, +b.dataset.use);
      else if (b.dataset.give !== undefined) { equipGear(selItem, +b.dataset.give); selItem = -1; renderBag(); }
      else if (b.dataset.drop !== undefined) {
        const idx = G.st.y * L.w + G.st.x; (G.st.items[idx] = G.st.items[idx] || []).push(it); G.bag.splice(selItem, 1); selItem = -1;
        renderBag(); renderFloorItems();
      }
    });
  }
  bagSlots.forEach(({ s, img, up }, i) => {
    const it = G.bag[i];
    s.classList.toggle('sel', i === selItem);
    img.style.visibility = it ? '' : 'hidden'; if (it) { setImg(img, icon(it)); img.alt = ITEMS[it].name; }
    up.style.display = it && upgradeFor(it).length ? '' : 'none';
    s.style.borderColor = it && ITEMS[it].gear ? TIER_COLORS[ITEMS[it].tier] : '';
  });
  const info = $('iteminfo'), it = G.bag[selItem];
  if (!it) patch(info, '<p>Tap an item to see what it does.</p>');
  else {
    const d = ITEMS[it];
    let btns = '';
    if (d.use === 'hero') btns = G.heroes.map((h, i) => `<button class="btn" data-use="${i}">${HEROES[i].name} ${h.hp}/${h.maxHp}</button>`).join('');
    else if (d.use === 'caster') btns = [1, 3].map(i => `<button class="btn" data-use="${i}">${HEROES[i].name} ${G.heroes[i].mp}/${G.heroes[i].maxMp}</button>`).join('');
    else if (d.use) btns = `<button class="btn primary" data-use="-1">${{ party: 'Share it out', read: 'Read it' }[d.use]}</button>`;
    else if (d.gear) btns = gearTargets(it).map(i => `<button class="btn${upgradeFor(it).includes(i) ? ' primary' : ''}" data-give="${i}">${HEROES[i].name}: ${gearDiff(it, i)}</button>`).join('');
    btns += `<button class="btn" data-drop>Drop</button>`;
    patch(info, `<b${d.gear ? ` style="color:${TIER_COLORS[d.tier]}"` : ''}>${d.name}</b><p>${d.desc}</p><div class="btns">${btns}</div>`);
  }
  patch($('stats'), `Party level ${G.lvl} &middot; xp ${G.xp}${G.lvl < XP_LEVELS.length ? '/' + XP_LEVELS[G.lvl] : ''} &middot; gold ${G.gold}` +
    `<br>Tap a hero's portrait to see their gear.<br>Floor ${G.floor + 1} of ${LEVELS.length}: ${L.lv.name}`);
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
  if (it === 'scroll_flame') {
    const [fx, fy] = frontCell(), m = monsterAt(fx, fy);
    if (!m) { say('There is nothing in front of you to burn.'); return; }
    $('bag').classList.remove('open'); damageMonster(m, rnd(24, 34)); sfx('fire'); flashView('#ff8a1a'); say('Flames roar from the scroll!'); done(); return;
  }
  if (it === 'scroll_mend') { G.heroes.forEach((h, k) => { h.hp = Math.min(h.maxHp, Math.max(h.hp, 0) + 25); heroFloat(k, '+25', '#7dff7a'); }); sfx('heal'); say('Warm light washes over the party. The fallen rise.', 'gold'); done(); return; }
}

// ---------------------------------------------------------------- gear and hero profiles
const gearTier = (h, slot) => h.gear[slot] ? ITEMS[h.gear[slot]].tier : 0;
function gearTargets(it) { const d = ITEMS[it]; return d.gear === 'weapon' ? [WEAPONS[d.kind].hero] : [0, 1, 2, 3]; }
function upgradeFor(it) { const d = ITEMS[it]; if (!d || !d.gear) return []; return gearTargets(it).filter(i => d.tier > gearTier(G.heroes[i], d.gear)); }
function gearDiff(it, i) {   // short comparison for a button, e.g. "+3 armour" or "7-11 (now 5-9)"
  const d = ITEMS[it], h = G.heroes[i];
  if (d.gear === 'weapon') { const now = WEAPONS[d.kind].dmg[gearTier(h, 'weapon')], nw = WEAPONS[d.kind].dmg[d.tier]; return `${nw[0]}-${nw[1]} dmg (now ${now[0]}-${now[1]})`; }
  const diff = ARMOUR[d.gear].pts[d.tier] - ARMOUR[d.gear].pts[gearTier(h, d.gear)];
  return diff > 0 ? `+${diff} armour` : diff < 0 ? `${diff} armour` : 'no change';
}
function equipGear(bi, hi) {
  const it = G.bag[bi], d = ITEMS[it], h = G.heroes[hi];
  if (!d || !d.gear || !gearTargets(it).includes(hi)) return;
  const old = h.gear[d.gear]; h.gear[d.gear] = it; G.bag.splice(bi, 1); if (old) G.bag.push(old);
  sfx(d.gear === 'weapon' ? 'equip_weapon' : 'equip'); say(`${HEROES[hi].name} ${d.gear === 'weapon' ? 'takes up' : 'puts on'} the ${d.name.toLowerCase()}.`); updateParty(true);
}
function unequip(hi, slot) {
  const h = G.heroes[hi]; if (!h.gear[slot] || slot === 'weapon') return;
  if (G.bag.length >= 16) { say('The bag is full.'); return; }
  G.bag.push(h.gear[slot]); h.gear[slot] = null; sfx('equip');
}
let heroSel = 0, slotSel = 'weapon';
function openHero(i) {
  heroSel = i; slotSel = 'weapon';
  document.querySelectorAll('.sheet').forEach(s => s.classList.remove('open'));
  renderHero(); $('herosheet').classList.add('open'); sfx('open');
}
function renderHero() {
  const i = heroSel, h = G.heroes[i], def = HEROES[i], w = ITEMS[h.gear.weapon], wr = WEAPONS[w.kind].dmg[w.tier], b = G.dmgBonus;
  patch($('hname'), `${def.name} <small>${def.cls}</small>`);
  const pf = TEX[def.pf]; $('hbanner').style.display = pf ? '' : 'none'; if (pf) setImg($('hbanner'), pf.url);
  drawDoll($('doll'), i);
  const pts = armourPts(h), bar = (v, m, c) => `<div class="hbar"><i style="width:${m ? v / m * 100 : 0}%;background:${c}"></i><b>${v}/${m}</b></div>`;
  const xpNext = G.lvl < XP_LEVELS.length ? XP_LEVELS[G.lvl] : G.xp, xpPrev = XP_LEVELS[G.lvl - 1] || 0;
  let atk = `${wr[0] + b}-${wr[1] + b}`;
  if (w.kind === 'bow') atk += ` <small>aimed ${wr[0] * 2 + b}-${wr[1] * 2 + b}</small>`;
  if (w.kind === 'staff') atk += ` <small>firebolt ${11 + w.tier * 2 + b}-${16 + w.tier * 2 + b}</small>`;
  patch($('hstats'), `<div class="hrow"><span>Level</span><b>${G.lvl} <small>${def.front ? 'front rank' : 'back rank'}</small></b></div>
    <div class="hrow"><span>Health</span>${bar(h.hp, h.maxHp, 'var(--hp)')}</div>
    ${h.maxMp ? `<div class="hrow"><span>Mana</span>${bar(h.mp, h.maxMp, 'var(--mp)')}</div>` : ''}
    <div class="hrow"><span>Attack</span><b>${atk}</b></div>
    <div class="hrow"><span>Armour</span><b>${pts} <small>blocks ${Math.round(armourCut(h) * 100)}%</small></b></div>
    <div class="hrow"><span>Slain</span><b>${h.kills || 0}</b></div>
    <div class="hrow"><span>XP</span><div class="hbar xp"><i style="width:${xpNext > xpPrev ? (G.xp - xpPrev) / (xpNext - xpPrev) * 100 : 100}%"></i><b>${G.xp}${G.lvl < XP_LEVELS.length ? '/' + xpNext : ''}</b></div></div>`);
  if (!gearSlots) {
    gearSlots = {};
    SLOTS.forEach(sl => {
      const t = document.createElement('button'); t.className = 'gslot'; t.innerHTML = `<img alt=""><em>${SLOT_GLYPH[sl]}</em><i class="up">&#9650;</i><span></span>`;
      t.addEventListener('click', () => { slotSel = sl; renderHero(); sfx('tick'); });
      $('hslots').appendChild(t); gearSlots[sl] = { t, img: t.querySelector('img'), em: t.querySelector('em'), up: t.querySelector('.up'), span: t.querySelector('span') };
    });
    $('hinfo').addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b) return;
      if (b.dataset.wear !== undefined) { equipGear(+b.dataset.wear, heroSel); renderHero(); }
      else if (b.dataset.off !== undefined) { unequip(heroSel, slotSel); renderHero(); }
    });
  }
  SLOTS.forEach(sl => {
    const it = h.gear[sl], g = gearSlots[sl];
    const fits = G.bag.some(x => ITEMS[x] && ITEMS[x].gear === sl && gearTargets(x).includes(i) && ITEMS[x].tier > gearTier(h, sl));
    g.t.classList.toggle('sel', sl === slotSel); g.t.classList.toggle('empty', !it);
    g.t.style.setProperty('--tc', it ? TIER_COLORS[ITEMS[it].tier] : '');
    g.img.style.display = it ? '' : 'none'; if (it) setImg(g.img, icon(it));
    g.em.style.display = it ? 'none' : '';
    g.up.style.display = fits ? '' : 'none';
    const label = it ? (sl === 'weapon' ? W_TIERS : A_TIERS)[ITEMS[it].tier] : (sl === 'weapon' ? 'Weapon' : ARMOUR[sl].label);
    if (g.span.textContent !== label) g.span.textContent = label;
  });
  const it = h.gear[slotSel], info = $('hinfo');
  const cands = G.bag.map((x, bi) => [x, bi]).filter(([x]) => ITEMS[x] && ITEMS[x].gear === slotSel && gearTargets(x).includes(i));
  let html = it ? `<b style="color:${TIER_COLORS[ITEMS[it].tier]}">${ITEMS[it].name}</b><p>${ITEMS[it].desc}</p>`
    : `<b>No ${ARMOUR[slotSel].label.toLowerCase()}</b><p>Nothing worn here yet. Armour turns up on every floor, and fallen foes sometimes drop it.</p>`;
  html += '<div class="btns">';
  if (it && slotSel !== 'weapon') html += `<button class="btn" data-off>Take off</button>`;
  html += cands.map(([x, bi]) => `<button class="btn wear${ITEMS[x].tier > gearTier(h, slotSel) ? ' primary' : ''}" data-wear="${bi}"><img src="${icon(x)}" alt="">${ITEMS[x].name}<small>${gearDiff(x, i)}</small></button>`).join('');
  html += '</div>';
  if (!cands.length) html += `<p class="none">Nothing in the bag fits this slot.</p>`;
  patch(info, html);
}
let gearSlots = null;
const SLOT_GLYPH = { weapon: '&#9876;', helm: '&#9650;', chest: '&#9632;', legs: '&#9646;&#9646;', boots: '&#9604;&#9604;' };

// A blocky paper doll: boxes drawn in an oblique view, two pixels per block, wearing whatever the hero has on.
const SHADE = { 1: ['#c08a52', '#93602e', '#61401f'], 2: ['#f4aa6c', '#d9803a', '#9a5226'], 3: ['#f3f5f7', '#c3c7cd', '#81878f'], 4: ['#d2fdff', '#62e2f0', '#2595a8'] };
function hash3(x, y, z) { let h = Math.imul(x + 101, 374761393) ^ Math.imul(y + 37, 668265263) ^ Math.imul(z + 7, 2246822519); h = Math.imul(h ^ (h >>> 13), 1274126177); return ((h ^ (h >>> 16)) >>> 0) / 4294967296; }
function tint(hex, f) {
  const n = parseInt(hex.slice(1), 16), c = [n >> 16, (n >> 8) & 255, n & 255].map(v => Math.max(0, Math.min(255, Math.round(f > 1 ? v * f + 10 * (f - 1) : v * f))));
  return '#' + c.map(v => v.toString(16).padStart(2, '0')).join('');
}
function metal(t, x, y, z) { const r = hash3(x, y, z), s = SHADE[t]; return r < 0.16 ? s[0] : r > 0.86 ? s[2] : s[1]; }
function cloth(hex, x, y, z) { const r = hash3(x, y, z); return r < 0.2 ? tint(hex, 1.12) : r > 0.85 ? tint(hex, 0.84) : hex; }
function drawDoll(cv, hi) {
  const c = cv.getContext('2d'), U = 2, look = HEROES[hi].look, hero = G.heroes[hi];
  const tH = gearTier(hero, 'helm'), tC = gearTier(hero, 'chest'), tL = gearTier(hero, 'legs'), tB = gearTier(hero, 'boots');
  c.clearRect(0, 0, cv.width, cv.height);
  c.fillStyle = 'rgba(0,0,0,.45)'; c.beginPath(); c.ellipse(23.5 * U, 38.5 * U, 11 * U, 2 * U, 0, 0, Math.PI * 2); c.fill();
  const box = (x0, y0, w, h, d, col) => {   // (drawn three blocks lower than the numbers below, to leave room for a hat)
    y0 += 3;   // front face from col(i, j); the right side and top are shaded from its edges
    const dd = Math.round(d / 2);
    for (let k = dd - 1; k >= 0; k--) for (let j = 0; j < h; j++) { c.fillStyle = tint(col(w - 1, j), 0.62 - k * 0.04); c.fillRect((x0 + w + k) * U, (y0 + j - k - 1) * U, U, U); }
    for (let k = dd - 1; k >= 0; k--) for (let i = 0; i < w; i++) { c.fillStyle = tint(col(i, 0), 1.22 - k * 0.04); c.fillRect((x0 + i + k + 1) * U, (y0 - k - 1) * U, U, U); }
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) { c.fillStyle = col(i, j); c.fillRect((x0 + i) * U, (y0 + j) * U, U, U); }
  };
  const legCol = look.legs || tint(look.cloth, 0.6), shoe = '#3b2a1c';
  const leg = seed => (i, j) => j >= 5 ? (tB ? (j === 5 ? SHADE[tB][0] : metal(tB, i, j, seed)) : cloth(shoe, i, j, seed))
    : tL ? (j === 0 ? SHADE[tL][2] : metal(tL, i, j, seed + 3)) : cloth(legCol, i, j, seed);
  const arm = seed => (i, j) => j >= 8 ? cloth(look.skin, i, j, seed) : tC && j < 4 ? (j === 3 ? SHADE[tC][2] : metal(tC, i, j, seed)) : cloth(look.cloth, i, j, seed);
  const body = (i, j) => {
    if (j === 8) return i === 4 || i === 5 ? '#d8b04a' : cloth(look.trim, i, j, 9);
    if (tC && j < 8) return (i === 0 || i === 9 || j === 7) ? SHADE[tC][2] : (tC > 1 && j === 3 && i > 1 && i < 8) ? SHADE[tC][2] : metal(tC, i, j, 5);
    if (look.sun && (((i === 4 || i === 5) && (j === 3 || j === 4)) || ((i === 3 || i === 6) && (j === 2 || j === 5)))) return look.trim;
    if (look.strap && i === j + 1) return cloth(look.trim, i, j, 4);
    if (look.robe && (i === 4 || i === 5)) return cloth(look.trim, i, j, 4);
    if (look.longBeard && j <= 3 && i >= 2 && i <= 7) return cloth(look.beard, i, j, 14);
    return cloth(look.cloth, i, j, 5);
  };
  const head = (i, j) => {
    if (tH && (j <= 2 || ((i === 0 || i === 9) && j <= 6))) return j === 2 && i > 0 && i < 9 ? SHADE[tH][2] : metal(tH, i, j, 11);
    if (look.hood && (j <= 1 || i === 0 || i === 9 || (j <= 3 && (i === 1 || i === 8)))) return cloth(look.hood, i, j, 12);
    if (look.hair && (look.braids || look.longBeard) && (j <= 1 || i === 0 || i === 9)) return cloth(look.hair, i, j, 13);
    if (look.hair && (j <= 1 || (j === 2 && (i === 0 || i === 9)))) return cloth(look.hair, i, j, 13);
    if (j === 5 && (i === 2 || i === 7)) return '#f4f0e8';
    if (j === 5 && (i === 3 || i === 6)) return look.eye || '#2a3a5a';
    if (j === 4 && (i === 2 || i === 3 || i === 6 || i === 7)) return tint(look.hair || look.skin, 0.8);
    if (look.beard && j >= 7 && i >= 1 && i <= 8) return (j === 7 && (i === 4 || i === 5)) ? '#5a2a22' : cloth(look.beard, i, j, 14);
    if (j === 7 && (i === 4 || i === 5)) return tint(look.skin, 0.7);
    if (j === 6 && (i === 4 || i === 5)) return tint(look.skin, 0.88);
    return cloth(look.skin, i, j, 15);
  };
  box(17, 27, 5, 8, 5, leg(21)); box(22, 27, 5, 8, 5, leg(22));
  box(13, 17, 4, 10, 5, arm(31));
  box(17, 17, 10, 10, 6, body);
  box(17, 7, 10, 10, 8, head);
  box(27, 17, 4, 10, 5, arm(32));
  if (look.braids && !tH) { box(16, 14, 1, 9, 2, (i, j) => cloth(look.hair, i, j, 40)); box(27, 14, 1, 9, 2, (i, j) => cloth(look.hair, i, j, 41)); }
  if (look.hat && !tH) {   // a tall wizard's hat, with a gold moon
    box(15, 5, 14, 2, 10, (i, j) => cloth(look.hat, i, j, 50));
    box(18, 1, 8, 4, 7, (i, j) => j === 1 && i === 5 ? '#e8c25a' : cloth(look.hat, i, j, 51));
    box(20, -2, 4, 3, 4, (i, j) => cloth(look.hat, i, j, 52));
  }
  if (look.shield) box(29, 18, 6, 9, 2, (i, j) => i === 0 || i === 5 || j === 0 || j === 8 ? '#9aa0a8' : (i === 2 || i === 3) && j >= 3 && j <= 5 ? '#d8b04a' : cloth('#7a4a24', i, j, 60));
  const wt = itex(hero.gear.weapon);   // the weapon icon, mirrored, held in the hand on the left
  if (wt && wt.cv) { c.save(); c.imageSmoothingEnabled = false; c.translate(15 * U + 8, 29 * U - 26); c.scale(-1, 1); c.drawImage(wt.cv, 0, 0, 32, 32); c.restore(); }
  if (tH === 4 || tC === 4 || tL === 4 || tB === 4) { c.fillStyle = '#ffffff'; for (let k = 0; k < 5; k++) c.fillRect(Math.floor(hash3(k, hi, 3) * 24 + 16) * U, Math.floor(hash3(hi, k, 9) * 26 + 6) * U, U, U); }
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
      <div class="acts">${def.acts.map((a, k) => `<button class="act" data-h="${i}" data-a="${k}"><img src="${a.icon ? TEX[a.icon].url : icon(HEROES[i].wkind + '0')}" alt=""><span>${a.label}</span><div class="cd"></div></button>`).join('')}</div>`;
    el.querySelector('.pic').addEventListener('click', () => { audioStart(); if (G.mode === 'play') openHero(i); });
    box.appendChild(el);
    const bars = el.querySelectorAll('.bar');
    partyEls[i] = { el, hp: bars[0], mp: bars[1], acts: [...el.querySelectorAll('.act')], lv: el.querySelector('.lv'), last: '' };
  });
  box.querySelectorAll('.act').forEach(b => b.addEventListener('pointerdown', e => { e.preventDefault(); audioStart(); heroAct(+b.dataset.h, +b.dataset.a); }));
}
function updateParty(force) {
  G.heroes.forEach((h, i) => {
    const e = partyEls[i], def = HEROES[i];
    const sig = `${h.hp}|${h.maxHp}|${h.mp}|${h.maxMp}|${G.lvl}|${h.gear.weapon}`;
    if (force || sig !== e.last) {
      e.last = sig;
      e.hp.querySelector('i').style.transform = `scaleX(${h.hp / h.maxHp})`; e.hp.querySelector('b').textContent = `${h.hp}/${h.maxHp}`;
      if (e.mp) { e.mp.querySelector('i').style.transform = `scaleX(${h.mp / h.maxMp})`; e.mp.querySelector('b').textContent = `${h.mp}/${h.maxMp}`; }
      e.el.classList.toggle('dead', h.hp <= 0); e.lv.textContent = 'L' + G.lvl;
      const wi = e.acts[0].querySelector('img'), wu = icon(h.gear.weapon); if (wi.getAttribute('src') !== wu) wi.src = wu;
    }
    def.acts.forEach((a, k) => {
      const frac = h.cd[k] > 0 ? Math.ceil(h.cd[k] / a.cd * 40) / 40 : 0, b = e.acts[k];   // 40 steps is smooth enough and skips most writes
      if (b._cd !== frac) { b._cd = frac; (b._cdEl = b._cdEl || b.querySelector('.cd')).style.transform = `scaleY(${frac})`; }
      const off = h.hp <= 0 || !!(a.mp && h.mp < a.mp); if (b._off !== off) { b._off = off; b.classList.toggle('off', off); }
    });
  });
  const gt = G.guard > 0 ? `GUARD ${Math.ceil(G.guard)}` : ''; if ($('guard').textContent !== gt) $('guard').textContent = gt;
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
  sfx('open');
}

// ---------------------------------------------------------------- end states
function lose() {
  G.mode = 'dead'; sfx('lose');
  setTimeout(() => showDialog('Your party has fallen in the dark. The torches gutter out…', [['Rise again (last save)', () => { const s = loadSave(); if (s) { G = s; resume(); } else newGameStart(); }], ['Main menu', showTitle]]), 600);
}
function win() {
  G.mode = 'won'; checkpointClear(); setTimeout(() => sfx('win'), 300);
  const mins = Math.round(G.time / 60);
  setTimeout(() => showDialog(`You lift the Everflame and its light fills the Sanctum. You carry it up through three floors of dark, and Brindle burns bright again.\n\nParty level ${G.lvl}, ${G.kills} foes defeated, ${G.gold} gold, ${mins} minutes.`, [['Play again', newGameStart], ['Main menu', showTitle]]), 400);
}
function checkpointClear() { try { localStorage.removeItem('lanternfall2'); } catch (e) { /* ignore */ } }

// ---------------------------------------------------------------- audio (synthesised)
// Every sound is built here from oscillators and filtered noise. The master bus has a compressor and a stone-room echo,
// a monster's sounds are panned and quietened by where it stands, and each floor has its own ambience.
let AC = null, master = null, sfxIn = null, verbIn = null, OUT = null, muted = false;
try { muted = localStorage.getItem('lanternfall-mute') === '1'; } catch (e) { /* ignore */ }
function audioStart() {
  if (AC || muted) { if (AC && AC.state === 'suspended') AC.resume(); return; }
  try {
    AC = new (window.AudioContext || window.webkitAudioContext)();
    const comp = AC.createDynamicsCompressor();
    comp.threshold.value = -18; comp.knee.value = 12; comp.ratio.value = 5; comp.attack.value = 0.002; comp.release.value = 0.25;
    master = AC.createGain(); master.gain.value = 0.8; master.connect(comp); comp.connect(AC.destination);
    sfxIn = AC.createGain(); sfxIn.gain.value = 3; sfxIn.connect(master);   // sound effects sit well above the ambience
    verbIn = AC.createBiquadFilter(); verbIn.type = 'lowpass'; verbIn.frequency.value = 3200;   // a dark echo, no hiss
    const verb = AC.createConvolver(); verb.buffer = roomIR(2.4, 3.4);
    const wet = AC.createGain(); wet.gain.value = 0.55; verbIn.connect(verb); verb.connect(wet); wet.connect(sfxIn);
    OUT = bus(0, 1, 0.2);
    ambience(G && G.floor ? G.floor : 0);
  } catch (e) { AC = null; }
}
function roomIR(sec, decay) {   // impulse response of a stone corridor: a few early reflections, then a fading tail
  const r = AC.sampleRate, n = r * sec | 0, b = AC.createBuffer(2, n, r);
  for (let c = 0; c < 2; c++) {
    const a = b.getChannelData(c);
    for (let i = 0; i < n; i++) a[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / n, decay) * Math.min(1, i / (r * 0.012));
    [0.013, 0.021, 0.034, 0.047].forEach((s, k) => { a[s * r * (1 + c * 0.08) | 0] += (k % 2 ? -0.5 : 0.6) - k * 0.08; });
  }
  return b;
}
function bus(pan, vol, wet) {   // a destination for one sound: loudness, stereo position and how much echo
  const g = AC.createGain(); g.gain.value = vol;
  let n = g;
  if (pan && AC.createStereoPanner) { const p = AC.createStereoPanner(); p.pan.value = clamp(pan, -1, 1); g.connect(p); n = p; }
  n.connect(sfxIn);
  if (wet) { const s = AC.createGain(); s.gain.value = wet; n.connect(s); s.connect(verbIn); }
  return g;
}
let noiseBuf = null;
function noiseBuffer() {
  if (!noiseBuf) { noiseBuf = AC.createBuffer(1, AC.sampleRate * 2, AC.sampleRate); const a = noiseBuf.getChannelData(0); for (let i = 0; i < a.length; i++) a[i] = Math.random() * 2 - 1; }
  return noiseBuf;
}
// One voice: an oscillator (f, type) or noise, with an optional pitch glide (f2), vibrato (vib Hz deep at vibF),
// a filter (filt, ff, sweeping to ff2, q), an attack (a), a hold and a decay (d), starting `at` seconds from now.
function syn(o) {
  const t0 = AC.currentTime + (o.at || 0), d = o.d || 0.2, a = o.a || 0.004, hold = o.hold || 0, end = t0 + a + hold + d;
  let src;
  if (o.noise) { src = AC.createBufferSource(); src.buffer = noiseBuffer(); src.loop = true; src.playbackRate.value = o.rate || 1; }
  else {
    src = AC.createOscillator(); src.type = o.type || 'square'; src.frequency.setValueAtTime(o.f, t0);
    if (o.f2) src.frequency.exponentialRampToValueAtTime(o.f2, t0 + (o.glide || a + hold + d));
    if (o.vib) { const l = AC.createOscillator(), lg = AC.createGain(); l.frequency.value = o.vibF || 6; lg.gain.value = o.vib; l.connect(lg); lg.connect(src.frequency); l.start(t0); l.stop(end + 0.05); }
  }
  let node = src;
  if (o.filt) {
    const f = AC.createBiquadFilter(); f.type = o.filt; f.frequency.setValueAtTime(o.ff || 1000, t0);
    if (o.ff2) f.frequency.exponentialRampToValueAtTime(o.ff2, end); if (o.q) f.Q.value = o.q;
    node.connect(f); node = f;
  }
  const g = AC.createGain(), v = o.v || 0.2;
  g.gain.setValueAtTime(0.0001, t0); g.gain.exponentialRampToValueAtTime(v, t0 + a);
  if (hold) g.gain.setValueAtTime(v, t0 + a + hold);
  g.gain.exponentialRampToValueAtTime(0.0001, end);
  node.connect(g); g.connect(OUT || sfxIn);
  if (o.noise) src.start(t0, Math.random() * 1.5); else src.start(t0);
  src.stop(end + 0.05);
}
const tone = (f, d, type, v, f2, at) => syn({ f, d, type, v, f2, at });
const noise = (d, v, ff, filt, at, q, ff2) => syn({ noise: 1, d, v, ff, filt: filt || 'lowpass', at, q, ff2 });
function thump(f, d, v, at) {   // a body blow or a footfall, with an overtone so small phone speakers still hear it
  syn({ f: f * 2.4, f2: f, glide: 0.05, d, type: 'sine', v, at });
  syn({ f: f * 5, f2: f * 2.2, glide: 0.04, d: d * 0.6, type: 'triangle', v: v * 0.35, at });
}
const pluck = (f, d, v, at) => syn({ f, d, type: 'sawtooth', v, at, filt: 'lowpass', ff: f * 14, ff2: f * 1.2, q: 5 });   // a bowstring
function ring(f, d, v, at) { [1, 2.76, 5.4, 8.93].forEach((r, k) => syn({ f: f * r, d: d / (1 + k * 0.7), type: 'sine', v: v / (1 + k * 0.8), at })); }   // struck metal
function clicks(n, spread, v, ff, at) { for (let i = 0; i < n; i++) noise(0.01 + Math.random() * 0.02, v * (0.55 + Math.random() * 0.45), ff * (0.8 + Math.random() * 0.5), 'bandpass', (at || 0) + Math.random() * spread, 7); }
function bubbles(n, f, spread, v, at) { for (let i = 0; i < n; i++) { const ff = f * (0.7 + Math.random() * 0.7); syn({ f: ff, f2: ff * 1.9, d: 0.05, type: 'sine', v, at: (at || 0) + Math.random() * spread }); } }
function rocks(n, spread, v, at) { for (let i = 0; i < n; i++) { const k = Math.random(); noise(0.05 + k * 0.12, v * (0.5 + k * 0.5), 250 + Math.random() * 700, 'lowpass', (at || 0) + Math.random() * spread); } }
const whoosh = (lo, hi, d, v, at) => syn({ noise: 1, d, v, filt: 'bandpass', ff: lo, ff2: hi, q: 1.6, a: d * 0.35, at });

function where(x, y) {   // stereo position and loudness of a map cell, heard from the party
  const c = G.cam, dx = Math.cos(c.a), dy = Math.sin(c.a), rx = x + 0.5 - c.x, ry = y + 0.5 - c.y, dist = Math.hypot(rx, ry) || 1;
  const side = (rx * -dy + ry * dx) / dist, behind = (rx * dx + ry * dy) / dist < -0.3;
  return { pan: side * 0.8, vol: Math.min(1, 1.7 / (0.7 + dist)) * (behind ? 0.75 : 1), wet: Math.min(0.7, 0.16 + dist * 0.07), dist };
}
function sfx(n, at) {
  if (!AC || muted) return;
  const prev = OUT;
  if (at && G && G.cam) {
    const p = where(at.x, at.y); if (p.dist > 11) return;
    const b = OUT = bus(p.pan, p.vol, p.wet); setTimeout(() => b.disconnect(), 5000);
  }
  try { play(n, at); } catch (e) { /* a sound never stops the game */ } finally { OUT = prev; }
}
function play(n, m) {
  const r = 0.92 + Math.random() * 0.16;   // a little variety every time
  if (m && m.type && (n === 'mhurt' || n === 'mdie' || n === 'mspot' || n === 'mattack' || n === 'mshoot' || n === 'mmove')) { voice(m.type, n.slice(1), r); return; }
  if (n.startsWith('ouch')) { const f = [250, 150, 270, 130][+n[4]] * r; syn({ f, f2: f * 0.72, d: 0.16, type: 'sawtooth', v: 0.14, filt: 'lowpass', ff: 1100, q: 2, vib: 9, vibF: 22 }); return; }
  switch (n) {
    // moving about
    case 'step': { const f = (G && G.steps % 2 ? 62 : 54) * r; thump(f, 0.09, 0.28); noise(0.07, 0.12, 380 * r, 'lowpass'); noise(0.06, 0.07, 900 * r, 'bandpass', 0.01, 1.5); noise(0.03, 0.05, 2400, 'bandpass', 0.02, 3); break; }
    case 'turn': whoosh(500, 1300, 0.14, 0.09); break;
    case 'bump': thump(52, 0.18, 0.3); noise(0.12, 0.12, 220); break;
    case 'stairs': [0, 0.22, 0.44, 0.66, 0.88].forEach((at, k) => { thump(58 - k * 3, 0.1, 0.2 - k * 0.03, at); noise(0.06, 0.07 - k * 0.01, 360, 'lowpass', at); }); break;
    // the party's attacks
    case 'swing_sword': whoosh(700, 3200, 0.17, 0.22); break;
    case 'swing_mace': whoosh(350, 1500, 0.22, 0.26); break;
    case 'hit_sword': whoosh(900, 3600, 0.1, 0.09); thump(95, 0.12, 0.24, 0.03); noise(0.08, 0.16, 1500, 'bandpass', 0.03, 2); ring(1450 * r, 0.12, 0.03, 0.03); break;
    case 'hit_mace': whoosh(400, 1400, 0.12, 0.1); thump(70, 0.2, 0.32, 0.04); noise(0.12, 0.2, 700, 'lowpass', 0.04); clicks(3, 0.05, 0.08, 1300, 0.05); break;
    case 'clank': ring(520 * r, 0.3, 0.06, 0.04); break;   // the blow lands on armour or stone skin
    case 'bow': pluck(170 * r, 0.28, 0.2); whoosh(2000, 6000, 0.18, 0.1, 0.02); break;
    case 'bow_aimed': syn({ f: 90, f2: 140, d: 0.25, type: 'sawtooth', v: 0.03, filt: 'bandpass', ff: 900, q: 6 }); pluck(150, 0.35, 0.16, 0.24); whoosh(2500, 7000, 0.2, 0.08, 0.26); break;
    case 'arrowhit': noise(0.05, 0.35, 1800, 'bandpass', 0, 3); thump(110, 0.1, 0.22); break;
    case 'zap': syn({ f: 1500, f2: 400, d: 0.18, type: 'square', v: 0.05, filt: 'lowpass', ff: 4000 }); noise(0.16, 0.06, 5000, 'highpass'); syn({ f: 2400, f2: 3600, d: 0.12, type: 'sine', v: 0.04, at: 0.02 }); break;
    case 'zaphit': noise(0.12, 0.12, 4000, 'highpass'); syn({ f: 900, f2: 200, d: 0.15, type: 'square', v: 0.05, filt: 'lowpass', ff: 2500 }); break;
    case 'firebolt': whoosh(250, 2600, 0.35, 0.26); syn({ f: 80, f2: 160, d: 0.35, type: 'sawtooth', v: 0.06, filt: 'lowpass', ff: 600 }); clicks(6, 0.3, 0.04, 3000); break;
    case 'fire': noise(0.6, 0.35, 1400, 'lowpass', 0, 1, 180); thump(45, 0.4, 0.3); clicks(10, 0.5, 0.05, 2600, 0.05); break;
    case 'guard': ring(330, 0.5, 0.08); thump(80, 0.14, 0.2); break;
    case 'heal': [523, 659, 784, 1046].forEach((f, i) => syn({ f, d: 0.5, type: 'sine', v: 0.035, at: i * 0.07, vib: 4, vibF: 5 })); noise(0.5, 0.02, 6000, 'highpass', 0.05); break;
    // the party gets hurt
    case 'hurt': thump(85 * r, 0.14, 0.3); noise(0.1, 0.2, 900, 'lowpass'); break;
    case 'block': ring(600 * r, 0.22, 0.05); break;   // armour turns part of a blow
    case 'shield': ring(300 * r, 0.45, 0.09); thump(70, 0.12, 0.2); break;
    case 'fall': thump(50, 0.4, 0.35); syn({ f: 220, f2: 70, d: 0.9, type: 'triangle', v: 0.1 }); break;
    case 'heartbeat': thump(46, 0.11, 0.14); thump(42, 0.1, 0.1, 0.17); break;
    // the world
    case 'door': syn({ f: 85 * r, f2: 125, d: 0.65, type: 'sawtooth', v: 0.05, filt: 'bandpass', ff: 650, q: 9, vib: 10, vibF: 13, a: 0.08 }); noise(0.6, 0.12, 260, 'lowpass', 0.05); thump(48, 0.25, 0.22, 0.62); break;
    case 'gate': for (let i = 0; i < 9; i++) ring((900 + Math.random() * 500), 0.08, 0.025, i * 0.07 + Math.random() * 0.03); noise(0.8, 0.14, 180, 'lowpass', 0, 2); thump(55, 0.3, 0.25, 0.75); break;
    case 'lever': thump(90, 0.1, 0.22); ring(800, 0.08, 0.04); noise(0.05, 0.1, 1500, 'bandpass', 0.07, 4); thump(70, 0.12, 0.2, 0.1); break;
    case 'unlock': ring(1800, 0.09, 0.03); ring(2300, 0.09, 0.025, 0.06); clicks(2, 0.04, 0.12, 2200, 0.14); thump(120, 0.06, 0.15, 0.2); break;
    case 'crumble': rocks(16, 1.0, 0.3); noise(1.2, 0.25, 160, 'lowpass', 0, 2); thump(40, 0.6, 0.3); break;
    case 'fountain': bubbles(8, 700, 0.35, 0.05); noise(0.6, 0.08, 1800, 'bandpass', 0, 1.5); [523, 659, 784, 1046].forEach((f, i) => syn({ f, d: 0.6, type: 'sine', v: 0.05, at: 0.2 + i * 0.08 })); break;
    case 'magic': [392, 523, 659, 784, 1046].forEach((f, i) => syn({ f, d: 0.6, type: 'sine', v: 0.06, at: i * 0.09, vib: 5, vibF: 6 })); noise(0.8, 0.03, 7000, 'highpass', 0.1); break;
    case 'summon': whoosh(200, 2000, 0.6, 0.2); syn({ f: 60, f2: 120, d: 0.6, type: 'sawtooth', v: 0.08, filt: 'lowpass', ff: 500 }); clicks(12, 0.6, 0.05, 2800); break;
    // things in the bag
    case 'pickup': noise(0.06, 0.09, 900, 'bandpass', 0, 2); syn({ f: 880, d: 0.1, type: 'triangle', v: 0.06, at: 0.04 }); syn({ f: 1320, d: 0.16, type: 'triangle', v: 0.05, at: 0.1 }); break;
    case 'pickup_gear': noise(0.06, 0.09, 900, 'bandpass', 0, 2); ring(700 * r, 0.25, 0.05, 0.03); break;
    case 'coin': for (let i = 0; i < 5; i++) ring(2200 + Math.random() * 900, 0.12, 0.025, i * 0.045 + Math.random() * 0.02); break;
    case 'drink': for (let i = 0; i < 4; i++) syn({ f: 260 - i * 25, f2: 520 - i * 40, d: 0.07, type: 'sine', v: 0.08, at: i * 0.11 }); break;
    case 'eat': clicks(6, 0.08, 0.35, 1800); clicks(6, 0.08, 0.3, 1600, 0.2); break;
    case 'equip': ring(500 * r, 0.18, 0.05); noise(0.12, 0.08, 1200, 'bandpass', 0.02, 2); thump(110, 0.06, 0.12, 0.03); break;
    case 'equip_weapon': syn({ noise: 1, d: 0.3, v: 0.07, filt: 'bandpass', ff: 3000, ff2: 6500, q: 4, a: 0.05 }); ring(1700, 0.4, 0.03, 0.2); break;
    // menus
    case 'open': noise(0.08, 0.12, 700, 'bandpass', 0, 1.5); syn({ f: 520, d: 0.06, type: 'triangle', v: 0.07, at: 0.02 }); break;
    case 'close': noise(0.07, 0.1, 500, 'bandpass', 0, 1.5); syn({ f: 390, d: 0.06, type: 'triangle', v: 0.06, at: 0.02 }); break;
    case 'tick': syn({ f: 1200, d: 0.04, type: 'triangle', v: 0.08 }); break;
    // big moments
    case 'levelup': [523, 659, 784, 1046, 1318].forEach((f, i) => { syn({ f, d: 0.35, type: 'square', v: 0.04, at: i * 0.09, filt: 'lowpass', ff: 3000 }); syn({ f: f * 2, d: 0.3, type: 'sine', v: 0.03, at: i * 0.09 }); }); break;
    case 'lose': [110, 130.8, 164.8].forEach((f, i) => syn({ f, f2: f * 0.94, d: 2.4, type: 'sawtooth', v: 0.05, a: 0.3, at: i * 0.15, filt: 'lowpass', ff: 600, ff2: 200 })); break;
    case 'win': [[523, 659, 784], [587, 740, 880], [659, 831, 988, 1318]].forEach((ch, k) => ch.forEach(f => syn({ f, d: k === 2 ? 1.6 : 0.4, type: 'triangle', v: 0.05, at: k * 0.32, vib: k === 2 ? 5 : 0, vibF: 5 }))); break;
    case 'drip': { const f = 1400 + Math.random() * 1200; syn({ f, f2: f * 0.55, glide: 0.04, d: 0.08, type: 'sine', v: 0.08 }); if (Math.random() < 0.4) syn({ f: f * 1.3, f2: f * 0.7, glide: 0.03, d: 0.05, type: 'sine', v: 0.02, at: 0.12 }); break; }
    case 'rumble': noise(2.6, 0.16, 90, 'lowpass', 0, 1); break;
    case 'crackle': clicks(10, 0.8, 0.09, 2600); noise(0.8, 0.04, 500, 'lowpass'); break;
  }
}
// What each monster sounds like: spot (it notices you), hurt, die, attack, shoot and move (footfalls, nearby only).
function voice(type, k, r) {
  const growl = (f, d, v, at, cut) => syn({ f: f * r, f2: f * r * 0.72, d, type: 'sawtooth', v, at, filt: 'lowpass', ff: cut || 900, q: 3, vib: f * 0.08, vibF: 11 });
  switch (type) {
    case 'rat':
      if (k === 'move') { clicks(4, 0.2, 0.12, 4200); break; }
      if (k === 'die') { syn({ f: 2600 * r, f2: 800, d: 0.3, type: 'triangle', v: 0.07, vib: 200, vibF: 30 }); break; }
      [0, 0.08].forEach(at => syn({ f: 2100 * r, f2: 2900 * r, d: 0.06, type: 'triangle', v: 0.07, at, vib: 220, vibF: 38 }));
      if (k === 'attack') noise(0.04, 0.12, 2600, 'bandpass', 0.05, 3);
      break;
    case 'slime':
      if (k === 'move') { syn({ noise: 1, d: 0.16, v: 0.1, filt: 'lowpass', ff: 300, ff2: 1100, q: 4 }); break; }
      if (k === 'die') { bubbles(8, 400, 0.6, 0.06); syn({ noise: 1, d: 0.7, v: 0.16, filt: 'lowpass', ff: 1300, ff2: 140, q: 3 }); break; }
      if (k === 'attack') { syn({ noise: 1, d: 0.25, v: 0.3, filt: 'lowpass', ff: 1400, ff2: 250, q: 3 }); thump(60, 0.15, 0.2); bubbles(3, 500, 0.1, 0.06); break; }
      bubbles(k === 'spot' ? 4 : 3, 380, 0.25, 0.06); syn({ noise: 1, d: 0.14, v: 0.1, filt: 'lowpass', ff: 400, ff2: 1200, q: 5 });
      break;
    case 'orc':
      if (k === 'move') { thump(70, 0.09, 0.08); break; }
      if (k === 'spot') { growl(150, 0.5, 0.13, 0, 1200); noise(0.4, 0.04, 600, 'bandpass', 0, 1); break; }
      if (k === 'die') { growl(135, 0.8, 0.12, 0, 800); thump(50, 0.3, 0.25, 0.5); break; }
      growl(k === 'hurt' ? 140 : 120, 0.2, 0.2, 0, 1400); noise(0.14, 0.07, 500, 'bandpass', 0, 1);
      if (k === 'attack') whoosh(500, 1900, 0.18, 0.1, 0.05);
      break;
    case 'skeleton':
      if (k === 'move') { clicks(3, 0.15, 0.2, 2100); break; }
      if (k === 'shoot') { pluck(190 * r, 0.25, 0.12); whoosh(2200, 6000, 0.16, 0.05, 0.02); break; }
      if (k === 'die') { clicks(24, 0.7, 0.12, 1900); thump(80, 0.12, 0.15, 0.1); clicks(8, 0.4, 0.08, 900, 0.3); break; }
      if (k === 'spot') { clicks(10, 0.3, 0.25, 2300); syn({ f: 330, f2: 300, d: 0.5, type: 'sine', v: 0.05, vib: 6, vibF: 5 }); break; }
      clicks(8, 0.14, 0.35, 2000); thump(120, 0.06, 0.12); if (k === 'attack') whoosh(600, 2200, 0.16, 0.16);
      break;
    case 'spider':
      if (k === 'move') { clicks(6, 0.22, 0.09, 6000); break; }
      if (k === 'die') { syn({ noise: 1, d: 0.6, v: 0.16, filt: 'bandpass', ff: 5000, ff2: 1400, q: 2 }); clicks(10, 0.5, 0.06, 4000); break; }
      syn({ noise: 1, d: k === 'spot' ? 0.45 : 0.2, v: 0.08, filt: 'highpass', ff: 3500, a: 0.04 }); clicks(8, 0.3, 0.05, 5200);
      if (k === 'attack') noise(0.04, 0.14, 2500, 'bandpass', 0.06, 3);
      break;
    case 'golem': case 'magma': {
      const hot = type === 'magma';
      if (k === 'move') { thump(40, 0.25, 0.2); noise(0.2, 0.1, 150, 'lowpass'); if (hot) clicks(4, 0.3, 0.025, 3000); break; }
      if (k === 'die') { rocks(18, 1.1, 0.3); noise(1.3, 0.2, 140, 'lowpass', 0, 2); thump(38, 0.7, 0.3); if (hot) syn({ noise: 1, d: 1.4, v: 0.07, filt: 'highpass', ff: 3000, a: 0.2 }); break; }
      if (k === 'spot') { noise(0.9, 0.22, 200, 'lowpass', 0, 2); syn({ f: 45, d: 0.9, type: 'sine', v: 0.14, vib: 3, vibF: 6, a: 0.1 }); if (hot) { syn({ noise: 1, d: 0.8, v: 0.05, filt: 'highpass', ff: 4000, a: 0.1 }); clicks(10, 0.9, 0.05, 3000); } break; }
      if (k === 'attack') { thump(42, 0.35, 0.35); noise(0.4, 0.28, 400, 'lowpass', 0, 1, 100); if (hot) syn({ noise: 1, d: 0.5, v: 0.08, filt: 'highpass', ff: 3500 }); break; }
      noise(0.1, 0.3, 900, 'bandpass', 0, 2); thump(60, 0.2, 0.2); rocks(3, 0.15, 0.2, 0.03); if (hot) syn({ noise: 1, d: 0.4, v: 0.06, filt: 'highpass', ff: 3500 });
      break;
    }
    case 'mimic':
      if (k === 'move') { thump(80, 0.08, 0.12); clicks(2, 0.06, 0.05, 1500); break; }
      if (k === 'die') { clicks(16, 0.45, 0.3, 1400); syn({ f: 120, f2: 60, d: 0.5, type: 'sawtooth', v: 0.05, filt: 'bandpass', ff: 700, q: 8 }); for (let i = 0; i < 4; i++) ring(2300 + Math.random() * 800, 0.1, 0.02, 0.3 + i * 0.05); break; }
      if (k === 'spot') syn({ f: 70, f2: 115, d: 0.45, type: 'sawtooth', v: 0.06, filt: 'bandpass', ff: 700, q: 9, vib: 12, vibF: 11 });
      [k === 'spot' ? 0.45 : 0, k === 'spot' ? 0.62 : 0.16].forEach(at => { noise(0.05, 0.2, 1200, 'bandpass', at, 3); thump(95, 0.09, 0.2, at); });
      break;
    case 'drake':
      if (k === 'move') { thump(48, 0.22, 0.2); break; }
      if (k === 'shoot') { bubbles(5, 300, 0.15, 0.06); syn({ noise: 1, d: 0.35, v: 0.12, filt: 'highpass', ff: 1800, ff2: 6000, a: 0.05 }); break; }
      if (k === 'die') { growl(95, 1.6, 0.16, 0, 1100); noise(1.5, 0.12, 700, 'bandpass', 0, 1, 200); thump(38, 0.6, 0.3, 1.2); break; }
      if (k === 'attack') { noise(0.05, 0.22, 2000, 'bandpass', 0, 3); thump(60, 0.15, 0.25); growl(100, 0.3, 0.1, 0.02); break; }
      growl(k === 'spot' ? 95 : 110, k === 'spot' ? 1.1 : 0.4, 0.16, 0, 1400); syn({ noise: 1, d: k === 'spot' ? 1 : 0.35, v: 0.12, filt: 'bandpass', ff: 700, ff2: 300, q: 1, a: 0.08 });
      break;
    case 'imp':
      if (k === 'move') { noise(0.06, 0.06, 500, 'lowpass'); noise(0.06, 0.05, 500, 'lowpass', 0.1); break; }
      if (k === 'die') { syn({ f: 1400 * r, f2: 300, d: 0.4, type: 'triangle', v: 0.07, vib: 60, vibF: 20 }); noise(0.3, 0.12, 1500, 'lowpass', 0.05, 1, 300); break; }
      if (k === 'hurt') { syn({ f: 1300 * r, f2: 900, d: 0.14, type: 'triangle', v: 0.14, vib: 40, vibF: 25 }); break; }
      [0, 0.09, 0.18, 0.27].slice(0, k === 'spot' ? 4 : 2).forEach((at, i) => syn({ f: (i % 2 ? 950 : 800) * r, f2: (i % 2 ? 850 : 720) * r, d: 0.06, type: 'triangle', v: 0.06, at, vib: 30, vibF: 25 }));
      if (k === 'attack') noise(0.08, 0.1, 3000, 'bandpass', 0.05, 2);
      break;
    case 'vampire':
      if (k === 'move') { whoosh(300, 900, 0.3, 0.05); break; }
      if (k === 'shoot') { whoosh(300, 1600, 0.4, 0.16); syn({ f: 220, f2: 110, d: 0.4, type: 'sine', v: 0.07, vib: 30, vibF: 18 }); break; }
      if (k === 'spot') {   // a low laugh, then a sting
        [0, 0.22, 0.44].forEach(at => growl(88, 0.14, 0.12, at, 650));
        [55, 65.4, 82.4, 110].forEach((f, i) => syn({ f, d: 2.6, type: 'sawtooth', v: 0.045, a: 0.4, at: 0.5 + i * 0.05, filt: 'lowpass', ff: 500, ff2: 220 }));
        break;
      }
      if (k === 'die') { syn({ f: 420, f2: 60, d: 1.5, type: 'sawtooth', v: 0.09, filt: 'lowpass', ff: 2200, ff2: 300, vib: 20, vibF: 9 }); syn({ noise: 1, d: 1.6, v: 0.12, filt: 'highpass', ff: 2200, ff2: 500, a: 0.2, at: 0.2 }); break; }
      if (k === 'attack') { whoosh(400, 1300, 0.25, 0.2); noise(0.05, 0.3, 2200, 'bandpass', 0.18, 3); growl(110, 0.2, 0.1, 0.05, 900); break; }
      syn({ noise: 1, d: 0.3, v: 0.12, filt: 'highpass', ff: 3000, ff2: 1500 }); growl(100, 0.2, 0.08, 0.05, 700);
      break;
    default: if (k !== 'move') growl(200, 0.2, 0.1);
  }
}
// Each floor has its own air: a low drone, wind in the passages, and now and then a drip, a crackle, a far rumble
// or something moving out of sight.
const AMB = [
  { drone: [55, 82.4], cut: 230, wind: 520, windV: 0.045, drip: 0.6, crackle: 0 },
  { drone: [49, 73.4], cut: 190, wind: 330, windV: 0.07, drip: 0.35, crackle: 0 },
  { drone: [41.2, 49, 61.7], cut: 260, wind: 260, windV: 0.045, drip: 0.1, crackle: 0.45 },
];
let amb = null, ambNext = 2, beatNext = 0;
function ambience(floor) {
  if (!AC) return;
  const P = AMB[Math.min(floor || 0, AMB.length - 1)], t = AC.currentTime;
  if (amb && amb.P === P) return;
  if (amb) { const old = amb; old.g.gain.setTargetAtTime(0.0001, t, 0.7); setTimeout(() => old.nodes.forEach(n => { try { n.stop(); } catch (e) { /* stopped */ } }), 5000); }
  const g = AC.createGain(), nodes = [];
  g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(0.16, t + 2.5); g.connect(master);
  const lfo = (hz, depth, param) => { const o = AC.createOscillator(), og = AC.createGain(); o.frequency.value = hz; og.gain.value = depth; o.connect(og); og.connect(param); o.start(); nodes.push(o); };
  const lp = AC.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = P.cut; lp.Q.value = 2;
  const dg = AC.createGain(); dg.gain.value = 0.05; lp.connect(dg); dg.connect(g);
  P.drone.forEach(f => [0, 0.35].forEach(det => { const o = AC.createOscillator(); o.type = 'sawtooth'; o.frequency.value = f + det; o.connect(lp); o.start(); nodes.push(o); }));
  lfo(0.05, P.cut * 0.35, lp.frequency);
  const ns = AC.createBufferSource(); ns.buffer = noiseBuffer(); ns.loop = true;
  const bp = AC.createBiquadFilter(); bp.type = 'bandpass'; bp.frequency.value = P.wind; bp.Q.value = 0.9;
  const wg = AC.createGain(); wg.gain.value = P.windV; ns.connect(bp); bp.connect(wg); wg.connect(g); ns.start(); nodes.push(ns);
  const ws = AC.createGain(); ws.gain.value = 0.08; wg.connect(ws); ws.connect(verbIn);   // the wind sounds far off
  lfo(0.07, P.windV * 0.8, wg.gain); lfo(0.031, P.wind * 0.4, bp.frequency);
  amb = { g, nodes, P };
}
function audioTick(dt) {
  if (!AC || muted || !amb || !G || G.mode !== 'play') return;
  if ((ambNext -= dt) <= 0) {
    const P = amb.P, x = Math.random(); ambNext = 1.8 + Math.random() * 4.5;
    const spot = { x: G.st.x + (Math.random() - 0.5) * 8, y: G.st.y + (Math.random() - 0.5) * 8 };
    if (x < P.drip) sfx('drip', spot);
    else if (x < P.drip + P.crackle) sfx('crackle', spot);
    else if (x < 0.85) {   // something moving out of sight
      const far = G.st.monsters.filter(m => !m.dead && !m.awake && !MONSTERS[m.type].mimic && !MONSTERS[m.type].boss && Math.hypot(m.x - G.st.x, m.y - G.st.y) > 4);
      if (far.length) sfx('mspot', far[rnd(0, far.length - 1)]);
    } else sfx('rumble', spot);
  }
  const low = Math.min(...G.heroes.filter(h => h.hp > 0).map(h => h.hp / h.maxHp), 1);
  if (low < 0.25 && (beatNext -= dt) <= 0) { beatNext = 0.75 + low * 1.2; sfx('heartbeat'); }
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
  document.querySelectorAll('[data-close]').forEach(b => b.addEventListener('click', () => { b.closest('.sheet').classList.remove('open'); renderFloorItems(); sfx('close'); }));
  document.querySelectorAll('[data-hstep]').forEach(b => b.addEventListener('click', () => { heroSel = (heroSel + +b.dataset.hstep + 4) % 4; slotSel = 'weapon'; renderHero(); sfx('tick'); }));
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
    if (document.querySelector('.sheet.open')) { if (e.key === 'Escape') document.querySelectorAll('.sheet').forEach(s => s.classList.remove('open')); return; }
    if (keys[e.key]) { e.preventDefault(); queueAct(keys[e.key]); return; }
    if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); interact(); }
    if (e.key === 'i' || e.key === 'b') openBag();
    if (e.key === 'm') openMap();
    if (e.key === 'c') openHero(0);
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
    if ((G.mode === 'play' || G.mode === 'fade') && !document.querySelector('.sheet.open')) {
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
      updateMonsters(dt); updateFx(dt); updateParty(); audioTick(dt);
    }
    if (!document.querySelector('.sheet.open')) render(now / 1000);   // a sheet hides the view, so leave the last frame as it is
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
  window.LF = { get G() { return G; }, openHero, equipGear, upgradeFor, armourPts, tryAct, interact, heroAct, enterFloor, openBag, openMap, pickUp, useItem,
    tp(x, y, dir) { G.st.x = x; G.st.y = y; G.st.dir = dir; G.anim = null; G.cam = { x: x + 0.5, y: y + 0.5, a: dir * Math.PI / 2 - Math.PI / 2 }; afterMove(); distField = null; } };
}
main();
})();
