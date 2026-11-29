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
  // pick up the copper sword in the secret room (2,2) at (14,14) and give it to Brynja; the wooden one goes to the bag
  await ev(() => { LF.tp(14, 14, 2); LF.pickUp(0); });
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
  check('the drake guards the stairs', await ev(() => LF.G.st.monsters.some(m => m.type === 'drake' && m.face >= 0)));
  // floor 3: fight Lord Vesper
  await ev(() => { LF.enterFloor(2, true); LF.G.st.monsters.filter(m => m.type !== 'vampire').forEach(m => m.dead = true); LF.tp(21, 13, 2); });
  await p.waitForTimeout(2500);
  for (let i = 0; i < 200 && await ev(() => !LF.G.st.monsters.find(m => m.type === 'vampire').dead); i++) {
    await ev(() => { LF.G.heroes.forEach(h => { h.hp = h.maxHp; h.mp = h.maxMp; }); for (let h = 0; h < 4; h++) for (let a = 0; a < 2; a++) LF.heroAct(h, a); });
    await p.waitForTimeout(400);
  }
  check('vampire dies', await ev(() => LF.G.st.monsters.find(m => m.type === 'vampire').dead));
  await p.waitForTimeout(800);
  const pos = await ev(() => { const m = LF.G.st.monsters.find(m => m.type === 'vampire'); return [m.x, m.y]; });
  await ev(([x, y]) => { LF.tp(x, y, 2); }, pos);
  await p.waitForTimeout(300);
  await ev(() => LF.pickUp(LF.G.st.items[LF.G.st.y * 25 + LF.G.st.x].indexOf('everflame')));
  await p.waitForTimeout(800);
  check('win', await ev(() => LF.G.mode === 'won'));
  console.log('errors:', errs.join('\n') || 'none');
  await b.close(); server.close();
  process.exit(failed || errs.length ? 1 : 0);
})();
