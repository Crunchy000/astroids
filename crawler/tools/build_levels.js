// Builds crawler/levels.js from the hand-drawn maps in tools/floors.js, and checks each floor can be finished.
//   node crawler/tools/build_levels.js [--print]
// Wall decorations are drawn into the map as symbols on wall cells (see floors.js). Each one faces the single open
// cell next to it, so it has to sit on a wall with exactly one floor cell beside it; the build stops if not.
const fs = require('fs');
const path = require('path');

const DECALS = { '*': 'torch', '=': 'banner', '~': 'fountain', '+': 'grate', $: 'chains', '^': 'skulls', '?': 'text', '/': 'lever', '&': 'niche' };
const SIDES = [['N', 0, -1], ['E', 1, 0], ['S', 0, 1], ['W', -1, 0]];
const SOLID = '#%S><DLG';   // not somewhere a decoration can face

function build(floor) {
  const rows = floor.map, H = rows.length, W = rows[0].length, err = m => { throw new Error(`${floor.name}: ${m}`); };
  rows.forEach((r, y) => { if (r.length !== W) err(`row ${y} is ${r.length} wide, not ${W}`); });
  const at = (x, y) => (rows[y] || '')[x];
  const decals = [], gates = [], switches = [], texts = [...(floor.texts || [])], niches = [...(floor.niches || [])];
  const out = rows.map((r, y) => [...r].map((ch, x) => {
    if (ch === 'G') gates.push([x, y]);
    if (!DECALS[ch]) {
      if (!'#%.@SDLG<>'.includes(ch) && !floor.monsters[ch] && !floor.items[ch]) err(`unknown map character '${ch}' at ${x},${y}`);
      if ((x === 0 || y === 0 || x === W - 1 || y === H - 1) && !'#%<>'.includes(ch)) err(`the edge of the map is open at ${x},${y}`);
      return ch;
    }
    const open = SIDES.filter(([, dx, dy]) => { const c = at(x + dx, y + dy); return c !== undefined && !SOLID.includes(c) && !DECALS[c]; });
    if (open.length !== 1) err(`${DECALS[ch]} at ${x},${y} must have exactly one floor cell beside it (it has ${open.length})`);
    const d = { type: DECALS[ch], x, y, face: open[0][0] };
    if (ch === '?') { d.text = texts.shift(); if (!d.text) err(`no text left for the inscription at ${x},${y}`); }
    if (ch === '&') { d.item = niches.shift(); if (!d.item) err(`no item listed for the niche at ${x},${y}`); }
    if (ch === '/' || ch === '&') switches.push(d);
    decals.push(d);
    // the decoration's wall takes the style of the walls around it
    const walls = SIDES.map(([, dx, dy]) => at(x + dx, y + dy)).filter(c => c === '#' || c === '%');
    return walls.filter(c => c === '%').length > walls.filter(c => c === '#').length ? '%' : '#';
  }).join(''));
  if (texts.length) err(`${texts.length} text(s) left over: add a ? to the map or remove them`);
  if (niches.length) err('niche item(s) left over');
  // switches (levers and niches, in reading order) open gates (in reading order); floor.opens reorders them
  const opens = floor.opens || switches.map((_, i) => i);
  if (opens.length !== switches.length) err(`${switches.length} levers/niches but ${opens.length} entries in opens`);
  switches.forEach((d, i) => { const g = gates[opens[i]]; if (!g) err(`no gate number ${opens[i]} for the ${d.type} at ${d.x},${d.y}`); d.gate = g; });
  gates.forEach((g, i) => { if (!opens.includes(i)) err(`nothing opens the gate at ${g}`); });
  return { rows: out, decals };
}

// Reachability check: doors open, locked doors need the floor's key, gates need their lever/niche,
// secret walls count as passable once found. Monsters and items stand on floor cells.
function check(name, rows, floor, decals) {
  const passable = ch => !'#%SLG><'.includes(ch);
  const find = ch => { for (let y = 0; y < rows.length; y++) { const x = rows[y].indexOf(ch); if (x >= 0) return [x, y]; } };
  const start = find('@');
  const reach = (open) => {
    const seen = new Set([start.join()]); const q = [start];
    while (q.length) {
      const [x, y] = q.shift();
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const nx = x + dx, ny = y + dy, ch = rows[ny]?.[nx];
        if (ch === undefined || seen.has(nx + ',' + ny)) continue;
        if (passable(ch) || open(ch, nx, ny)) { seen.add(nx + ',' + ny); q.push([nx, ny]); }
      }
    }
    return seen;
  };
  const itemAt = (k) => { const out = []; rows.forEach((row, y) => [...row].forEach((ch, x) => { if (floor.items[ch] === k) out.push(x + ',' + y); })); return out; };
  let have = new Set(), opened = new Set(), prev = -1, seen;
  for (let iter = 0; iter < 10; iter++) {
    seen = reach((ch, x, y) => ch === 'S' || (ch === 'L' && have.has(floor.key)) || (ch === 'G' && opened.has(x + ',' + y)));
    for (const k of Object.values(floor.items)) if (itemAt(k).some(p => seen.has(p))) have.add(k);
    for (const d of decals) {
      if (!d.gate) continue;
      const [, dx, dy] = SIDES.find(s => s[0] === d.face);
      if (!seen.has([d.x + dx, d.y + dy].join())) continue;
      if (d.type === 'lever' || (d.type === 'niche' && have.has(d.item))) opened.add(d.gate.join());
    }
    if (seen.size === prev) break; prev = seen.size;
  }
  const goal = floor.goal === 'stairs' ? find('>') : null;
  let ok;
  if (goal) ok = [[1, 0], [-1, 0], [0, 1], [0, -1]].some(([dx, dy]) => seen.has((goal[0] + dx) + ',' + (goal[1] + dy)));
  else ok = itemAt(floor.goal).some(p => seen.has(p)) || Object.entries(floor.monsters).some(([ch, m]) => m === floor.goalMonster && rows.some((row, y) => [...row].some((c, x) => c === ch && seen.has(x + ',' + y))));
  // everything on the floor should be reachable once every key, lever and secret is used
  const open = rows.reduce((n, r) => n + [...r].filter(ch => !'#%><'.includes(ch)).length, 0);
  const locked = rows.join('').split('L').length - 1;
  console.log(`${name}: ${rows[0].length}x${rows.length}, ${seen.size} of ${open} cells reachable, goal ${ok ? 'reachable' : 'NOT REACHABLE'}, ` +
    `${Object.keys(floor.monsters).reduce((n, ch) => n + rows.join('').split(ch).length - 1, 0)} monsters, items found: ${[...have].join(' ')}`);
  if (!ok || seen.size !== open || locked !== 1) { console.log(`  ${!ok ? 'goal unreachable' : seen.size !== open ? 'some cells are unreachable' : 'a floor needs exactly one locked door'}`); process.exitCode = 1; }
}

const F = require('./floors.js');
const out = [];
for (const floor of F) {
  const { rows, decals } = build(floor);
  check(floor.name, rows, floor, decals);
  const { map, texts, niches, opens, ...rest } = floor;
  out.push({ ...rest, map: rows, decals });
  if (process.argv.includes('--print')) console.log(rows.join('\n'));
}
fs.writeFileSync(path.join(__dirname, '..', 'levels.js'),
  '// Generated by tools/build_levels.js from tools/floors.js. Edit floors.js, then run: node crawler/tools/build_levels.js\n' +
  'const LEVELS = ' + JSON.stringify(out, null, 1).replace(/\n\s+(?=[\]\d"-])/g, ' ') + ';\n');
