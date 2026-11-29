// Smoke test: serves crawler/ locally, then checks levers, keys, secret walls, stairs, the rune niche, the boss and winning.
//   node crawler/tools/smoke_test.js        (needs Playwright with Chromium)
const { chromium, devices } = require('playwright');
const http = require('http'), fs = require('fs'), path = require('path');
const ROOT = path.join(__dirname, '..');
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.png': 'image/png' };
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
  await p.goto(URL + '?play'); await p.waitForTimeout(1000);
  const ev = (f, ...a) => p.evaluate(f, ...a);
  const check = (name, v) => { if (!v) failed++; console.log((v ? 'PASS ' : 'FAIL ') + name); };
  // floor 1: lever at west wall of room (0,1) row 2 -> wall (0,9) face E; stand at (1,9) facing W (3)
  await ev(() => { LF.G.st.monsters.forEach(m => m.dead = true); LF.tp(1, 9, 3); LF.interact(); });
  await p.waitForTimeout(1200);
  check('lever opens gate', await ev(() => LF.G.st.doors[12 * 25 + 3].open === 1));
  // locked door at (18,3): stand at (17,3) facing E without key, then with key
  await ev(() => { LF.tp(17, 3, 1); LF.interact(); });
  check('locked without key', await ev(() => LF.G.st.doors[3 * 25 + 18].kind === 'locked'));
  await ev(() => { LF.G.bag.push('iron_key'); LF.interact(); });
  await p.waitForTimeout(1000);
  check('key unlocks and opens', await ev(() => LF.G.st.doors[3 * 25 + 18].kind === 'door' && LF.G.st.doors[3 * 25 + 18].open > 0.9 && !LF.G.bag.includes('iron_key')));
  // secret wall at (15,12): stand at (15,11) facing S
  await ev(() => { LF.tp(15, 11, 2); LF.interact(); });
  check('secret wall crumbles', await ev(() => LF.G.st.cells[12 * 25 + 15] === 'floor'));
  // pick up items in room (2,2): runed sword at (14,14)
  await ev(() => { LF.tp(14, 14, 2); LF.pickUp(0); });
  check('pick up sword', await ev(() => LF.G.bag.includes('runed_sword')));
  await ev(() => LF.useItem(LF.G.bag.indexOf('runed_sword'), -1));
  check('equip sword', await ev(() => LF.G.heroes[0].weapon === 'runed_sword'));
  // stairs at (23,3): stand at (22,3) facing E, walk forward
  await ev(() => { LF.tp(22, 3, 1); LF.tryAct('fwd'); });
  await p.waitForTimeout(900);
  check('descend to floor 2', await ev(() => LF.G.floor === 1));
  // floor 2: niche at (9,6) face S; stand at (9,7) facing N with rune
  await ev(() => { LF.G.st.monsters.forEach(m => m.dead = true); LF.tp(9, 7, 0); LF.interact(); });
  check('niche needs rune', await ev(() => LF.G.st.doors[12 * 25 + 9].target === 0));
  await ev(() => { LF.G.bag.push('sun_rune'); LF.interact(); });
  await p.waitForTimeout(1000);
  check('niche opens gate', await ev(() => LF.G.st.doors[12 * 25 + 9].open === 1));
  // floor 3: fight the lich
  await ev(() => { LF.enterFloor(2, true); LF.G.st.monsters.filter(m => m.type !== 'lich').forEach(m => m.dead = true); LF.tp(21, 13, 2); });
  await p.waitForTimeout(2500);
  for (let i = 0; i < 200 && await ev(() => !LF.G.st.monsters.find(m => m.type === 'lich').dead); i++) {
    await ev(() => { LF.G.heroes.forEach(h => { h.hp = h.maxHp; h.mp = h.maxMp; }); for (let h = 0; h < 4; h++) for (let a = 0; a < 2; a++) LF.heroAct(h, a); });
    await p.waitForTimeout(400);
  }
  check('lich dies', await ev(() => LF.G.st.monsters.find(m => m.type === 'lich').dead));
  await p.waitForTimeout(800);
  const pos = await ev(() => { const m = LF.G.st.monsters.find(m => m.type === 'lich'); return [m.x, m.y]; });
  await ev(([x, y]) => { LF.tp(x, y, 2); }, pos);
  await p.waitForTimeout(300);
  await ev(() => LF.pickUp(LF.G.st.items[LF.G.st.y * 25 + LF.G.st.x].indexOf('everflame')));
  await p.waitForTimeout(800);
  check('win', await ev(() => LF.G.mode === 'won'));
  console.log('errors:', errs.join('\n') || 'none');
  await b.close(); server.close();
  process.exit(failed || errs.length ? 1 : 0);
})();
