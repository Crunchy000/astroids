// Smoke test: serves crawler/ locally, then checks levers, keys, secret walls, gear, the stairs on every floor, the rune niche,
// the boss and winning. Positions come from the level data, so it keeps working when the maps change.
//   node crawler/tools/smoke_test.js        (needs Playwright with Chromium)
const { chromium, devices } = require('playwright');
const http = require('http'), fs = require('fs'), path = require('path');
const ROOT = path.join(__dirname, '..');
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.png': 'image/png', '.json': 'application/json', '.mp3': 'audio/mpeg' };
const server = http.createServer((req, res) => {
  const f = path.join(ROOT, decodeURIComponent(req.url.split('?')[0]).replace(/\/$/, '/index.html'));
  if (!f.startsWith(ROOT) || !fs.existsSync(f)) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'Content-Type': TYPES[path.extname(f)] || 'application/octet-stream' }); fs.createReadStream(f).pipe(res);
}).listen(0);
(async () => {
  const URL = `http://localhost:${server.address().port}/`;
  let failed = 0;
  const b = await chromium.launch();
  const p = await (await b.newContext({ ...devices['iPhone 13'] })).newPage();
  const errs = [];
  p.on('pageerror', e => errs.push(String(e)));
  await p.goto(URL + '?play'); await p.waitForTimeout(1500);
  const ev = (f, ...a) => p.evaluate(f, ...a);
  const check = (name, v) => { if (!v) failed++; console.log((v ? 'PASS ' : 'FAIL ') + name); };
  // helpers in the page: find map cells, and stand in front of a cell facing it
  await ev(() => {
    const D = [[0, -1], [1, 0], [0, 1], [-1, 0]];
    window.T = {
      find(ch) { const out = [], m = LF.L().lv.map; m.forEach((r, y) => [...r].forEach((c, x) => { if (c === ch) out.push([x, y]); })); return out; },
      itemCell(item) { const lv = LF.L().lv, ch = Object.keys(lv.items).find(k => lv.items[k] === item); return T.find(ch)[0]; },
      face([x, y]) {   // stand on a floor cell next to (x, y), facing it
        for (let d = 0; d < 4; d++) { const sx = x - D[d][0], sy = y - D[d][1]; if (LF.G.st.cells[sy * LF.L().w + sx] === 'floor') { LF.tp(sx, sy, d); return [sx, sy, d]; } }
      },
      decal(type) { const d = LF.L().lv.decals.find(d => d.type === type); return d; },
      faceDecal(d) { const f = 'NESW'.indexOf(d.face); LF.tp(d.x + D[f][0], d.y + D[f][1], (f + 2) % 4); },
      idx([x, y]) { return y * LF.L().w + x; },
      clear() { LF.G.st.monsters.forEach(m => { m.dead = true; m.dieT = 0; }); },
    };
  });
  check('every monster and item on every floor has its picture', await ev(() => LEVELS.every(lv =>
    Object.values(lv.monsters).every(t => LF.TEX[t] && LF.TEX[t + '_s'] && LF.TEX[t + '_b'] && LF.TEX[t].url) && Object.values(lv.items).every(it => LF.ITEMS[it] && LF.itex(it) && LF.itex(it).url))));
  // floor 1: the lever opens the gate
  await ev(() => { T.clear(); T.faceDecal(T.decal('lever')); LF.interact(); });
  await p.waitForTimeout(1200);
  check('lever opens gate', await ev(() => LF.G.st.doors[T.idx(T.decal('lever').gate)].open === 1));
  // the locked door needs the floor's key, which is used up
  await ev(() => { T.face(T.find('L')[0]); LF.interact(); });
  check('locked without key', await ev(() => LF.G.st.doors[T.idx(T.find('L')[0])].kind === 'locked'));
  await ev(() => { LF.G.bag.push('iron_key'); LF.interact(); });
  await p.waitForTimeout(1000);
  check('key unlocks and opens', await ev(() => { const d = LF.G.st.doors[T.idx(T.find('L')[0])]; return d.kind === 'door' && d.open > 0.9 && !LF.G.bag.includes('iron_key'); }));
  // the cracked wall
  await ev(() => { T.face(T.find('S')[0]); LF.interact(); });
  check('secret wall crumbles', await ev(() => LF.G.st.cells[T.idx(T.find('S')[0])] === 'floor'));
  // pick up the copper sword in the secret room and give it to Brynja; the wooden one goes to the bag
  await ev(() => { const [x, y] = T.itemCell('sword2'); LF.tp(x, y, 0); LF.pickUp(LF.G.st.items[T.idx([x, y])].indexOf('sword2')); });
  check('pick up copper sword', await ev(() => LF.G.bag.includes('sword2') && LF.upgradeFor('sword2').join() === '0'));
  await ev(() => LF.equipGear(LF.G.bag.indexOf('sword2'), 0));
  check('equip sword swaps', await ev(() => LF.G.heroes[0].gear.weapon === 'sword2' && LF.G.bag.includes('sword0')));
  await ev(() => LF.equipGear(LF.G.bag.indexOf('sword0'), 2));
  check('a sword is not a bow', await ev(() => LF.G.heroes[2].gear.weapon === 'bow0'));
  // armour: any hero can wear it; points add up per hero
  await ev(() => { LF.G.bag.push('helm3', 'chest2'); LF.equipGear(LF.G.bag.indexOf('helm3'), 1); LF.equipGear(LF.G.bag.indexOf('chest2'), 1); });
  check('armour adds up', await ev(() => LF.armourPts(LF.G.heroes[1]) === 6 && LF.armourPts(LF.G.heroes[0]) === 0));
  // the profile screen shows five slots and pauses the world
  await ev(() => LF.openHero(1));
  check('profile has five slots', await ev(() => document.querySelectorAll('#hslots .gslot').length === 5 && document.getElementById('herosheet').classList.contains('open')));
  const t0 = await ev(() => LF.G.time); await p.waitForTimeout(400);
  check('profile pauses the game', await ev(t => LF.G.time === t, t0));
  await ev(() => document.querySelector('#herosheet [data-close]').click());
  // the stairs on every floor but the last lead down
  const floors = await ev(() => LEVELS.length);
  for (let i = 0; i < floors - 1; i++) {
    await ev(i => { if (LF.G.floor !== i) LF.enterFloor(i, true); T.clear(); T.face(T.find('>')[0]); LF.tryAct('fwd'); }, i);
    await p.waitForTimeout(1000);
    check(`floor ${i + 1} stairs lead to floor ${i + 2} (${await ev(i => LEVELS[i + 1].name, i)})`, await ev(i => LF.G.floor === i + 1, i));
  }
  // Bone Halls: the niche takes the sun rune and opens its gate
  const bone = await ev(() => LEVELS.findIndex(lv => lv.decals.some(d => d.type === 'niche')));
  await ev(i => { LF.enterFloor(i, true); T.clear(); T.faceDecal(T.decal('niche')); LF.interact(); }, bone);
  check('niche needs rune', await ev(() => LF.G.st.doors[T.idx(T.decal('niche').gate)].target === 0));
  await ev(() => { LF.G.bag.push('sun_rune'); LF.interact(); });
  await p.waitForTimeout(1000);
  check('niche opens gate', await ev(() => LF.G.st.doors[T.idx(T.decal('niche').gate)].open === 1));
  // last floor: fight Lord Vesper
  await ev(n => { LF.enterFloor(n - 1, true); LF.G.st.monsters.filter(m => m.type !== 'vampire').forEach(m => { m.dead = true; m.dieT = 0; }); }, floors);
  await ev(() => {   // stand two cells from the vampire, facing it
    const v = LF.G.st.monsters.find(m => m.type === 'vampire'), D = [[0, -1], [1, 0], [0, 1], [-1, 0]];
    for (let d = 0; d < 4; d++) { const x = v.x - D[d][0] * 2, y = v.y - D[d][1] * 2; if (LF.G.st.cells[y * LF.L().w + x] === 'floor') { LF.tp(x, y, d); return; } }
  });
  await p.waitForTimeout(2500);
  for (let i = 0; i < 300 && await ev(() => !LF.G.st.monsters.find(m => m.type === 'vampire').dead); i++) {
    await ev(() => { LF.G.heroes.forEach(h => { h.hp = h.maxHp; h.mp = h.maxMp; }); for (let h = 0; h < 4; h++) for (let a = 0; a < 2; a++) LF.heroAct(h, a); });
    await p.waitForTimeout(400);
  }
  check('vampire dies', await ev(() => LF.G.st.monsters.find(m => m.type === 'vampire').dead));
  check('vampire summoned ember whelps', await ev(() => LF.G.st.monsters.some(m => m.type === 'emberwhelp' && m.id >= 100)));
  await p.waitForTimeout(800);
  const pos = await ev(() => { const m = LF.G.st.monsters.find(m => m.type === 'vampire'); return [m.x, m.y]; });
  await ev(([x, y]) => { LF.tp(x, y, 2); }, pos);
  await p.waitForTimeout(300);
  await ev(() => LF.pickUp(LF.G.st.items[LF.G.st.y * LF.L().w + LF.G.st.x].indexOf('everflame')));
  await p.waitForTimeout(1200);
  check('win', await ev(() => LF.G.mode === 'won'));
  check('the ending counts six floors', await ev(() => /six floors/.test(document.body.innerText)));
  console.log('errors:', errs.join('\n') || 'none');
  await b.close(); server.close();
  process.exit(failed || errs.length ? 1 : 0);
})();
