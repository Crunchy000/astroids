// Floor designs for the crawler. tools/build_levels.js turns these into levels.js.
// Rooms are keyed "col,row" on a 4x3 grid; each pattern is the 5x5 interior.
// Map characters: # wall, % second wall style, . floor, @ start, > stairs down, < stairs up (sealed),
// D door, L locked door (needs the floor's key), G gate (opened by a lever or niche), S cracked wall (tap to break).
// Lower-case letters are monsters, digits are items and the other capitals are gear (see each floor's legend).
// drops: gear that monsters on the floor can leave behind.
const side = { N: [0, -1], S: [0, 1], E: [1, 0], W: [-1, 0] };
// A decal on a room's wall: wall = which wall of the room (N/E/S/W), i = 0..4 along it.
function deco(type, c, r, wall, i, extra = {}) {
  const ox = c * 6 + 1, oy = r * 6 + 1;
  const pos = { N: [ox + i, oy - 1, 'S'], S: [ox + i, oy + 5, 'N'], W: [ox - 1, oy + i, 'E'], E: [ox + 5, oy + i, 'W'] }[wall];
  return { type, x: pos[0], y: pos[1], face: pos[2], ...extra };
}
const gateAt = (c1, r1, c2, r2, off = 2) => c2 > c1 ? [c2 * 6, r1 * 6 + 1 + off] : [c1 * 6 + 1 + off, r2 * 6];
const E = ['.....', '.....', '.....', '.....', '.....'];
const SOLID = ['#####', '#####', '#####', '#####', '#####'];

module.exports = [
  {
    name: 'The Old Cellars', wall: 'stone', wall2: 'moss', floor: 'floor1', ceil: 'ceil1', door: 'door_wood', startDir: 1,
    key: 'iron_key', goal: 'stairs', ambient: 0.10,
    monsters: { r: 'whelp', o: 'slime', g: 'orc' },
    items: { 1: 'heal', 2: 'ration', 3: 'iron_key', 6: 'scroll_flame', 7: 'gold', 8: 'mana',
      A: 'helm1', B: 'sword1', C: 'chest1', E: 'bow1', F: 'legs1', H: 'chest2', I: 'mace1', J: 'sword2', K: 'staff1', N: 'boots1' },
    drops: ['helm1', 'chest1', 'legs1', 'boots1', 'sword1', 'mace1', 'bow1', 'staff1'],
    rooms: {
      '0,0': { pattern: ['.....', '.@...', '.....', '..2A.', '.1...'] },
      '1,0': { pattern: ['.....', '.#.#.', '..r..', '.#.#.', 'r....'] },
      '2,0': { pattern: ['...g.', '.....', '..%..', '.....', '.7.B.'] },
      '3,0': { pattern: ['.....', '.%.%.', '..o.>', '.%.%.', '.....'] },
      '0,1': { pattern: ['.....', '..o..', '.....', '...C.', '.....'] },
      '1,1': { pattern: ['.....', '.....', '..N..', '.....', '.....'] },
      '2,1': { pattern: ['.....', '.###.', '.#o#.', '.....', '.....'] },
      '3,1': { pattern: ['r...r', '.....', '..8..', '.r.E.', '....1'] },
      '0,2': { pattern: ['.....', '.H...', '.....', '...7.', '.F1..'] },
      '1,2': { pattern: ['.#...', '.#.g.', '...#.', '.3.#I', 'g....'] },
      '2,2': { pattern: ['.....', '.J.6.', '.....', '..7K.', '.....'] },
      '3,2': { pattern: SOLID },
    },
    links: [[0, 0, 1, 0, 'D'], [1, 0, 2, 0, 'D'], [2, 0, 3, 0, 'L'], [1, 0, 1, 1, 'D'], [0, 1, 1, 1, 'D'], [1, 1, 2, 1, 'D'],
      [1, 1, 1, 2, 'D'], [0, 1, 0, 2, 'G'], [2, 1, 2, 2, 'S'], [2, 1, 3, 1, 'D']],
    decals: [
      deco('text', 0, 0, 'N', 2, { text: "Scratched into the stone: “The Everflame was carried down into the dark. Whoever brings it home will light Brindle again.”" }),
      deco('torch', 0, 0, 'W', 2), deco('torch', 1, 0, 'N', 2), deco('torch', 2, 0, 'S', 2), deco('torch', 3, 0, 'N', 4),
      deco('torch', 1, 1, 'N', 0), deco('torch', 1, 1, 'S', 4), deco('torch', 0, 2, 'W', 2), deco('torch', 1, 2, 'E', 2),
      deco('torch', 3, 1, 'E', 2), deco('torch', 2, 2, 'E', 2), deco('banner', 3, 0, 'N', 1), deco('banner', 0, 0, 'S', 1),
      deco('fountain', 1, 1, 'E', 0),
      deco('lever', 0, 1, 'W', 2, { gate: gateAt(0, 1, 0, 2) }),
      deco('text', 2, 1, 'S', 1, { text: "A mason's mark, half worn away: “Not every stone here was laid by a mason.”" }),
      deco('grate', 2, 1, 'N', 0), deco('chains', 1, 2, 'S', 1), deco('chains', 3, 1, 'S', 0),
    ],
  },
  {
    name: 'The Bone Halls', wall: 'crypt', wall2: 'bones', floor: 'floor2', ceil: 'ceil2', door: 'door_iron', startDir: 2,
    key: 'bone_key', goal: 'stairs', ambient: 0.07,
    monsters: { s: 'skeleton', p: 'spider', f: 'golem', d: 'drake', m: 'woad' },
    items: { 1: 'heal', 2: 'ration', 3: 'bone_key', 4: 'sun_rune', 6: 'scroll_mend', 7: 'gold', 8: 'mana',
      A: 'helm2', B: 'mace2', C: 'legs2', E: 'bow2', F: 'boots2', H: 'bow3', I: 'staff2', J: 'chest2', K: 'sword3', N: 'chest2' },
    drops: ['helm2', 'chest2', 'legs2', 'boots2', 'sword2', 'mace2', 'bow2', 'staff2', 'helm1', 'legs1', 'boots1'],
    rooms: {
      '0,0': { pattern: ['.<...', '.@...', '.....', '...1.', '.....'] },
      '1,0': { pattern: ['.....', '.s.#.', '.....', '.#.s.', '...A.'] },
      '2,0': { pattern: ['.....', '..p..', '.....', '.%.%.', '..B..'] },
      '3,0': { pattern: ['...p.', '.....', '.%.%.', '.....', '.3.C.'] },
      '0,1': { pattern: ['.....', '...m.', '...2.', '.....', '.....'] },
      '1,1': { pattern: ['.....', '.....', '..f..', '.....', '.N...'] },
      '2,1': { pattern: ['.p...', '.....', '..6..', '.E...', '...p.'] },
      '3,1': { pattern: ['.....', '.%.%.', '..4..', '.%s%.', '...F.'] },
      '0,2': { pattern: ['.....', '..H..', '.....', '.7.8.', '.....'] },
      '1,2': { pattern: ['.....', '.###.', '.#I#.', '.#.#.', '.....'] },
      '2,2': { pattern: ['.....', '..s..', '.%.%.', '.J...', '...f.'] },
      '3,2': { pattern: ['.....', '...d.', '..>..', '.K...', '.....'] },
    },
    links: [[0, 0, 1, 0, 'D'], [0, 0, 0, 1, 'D'], [1, 0, 2, 0, 'D'], [2, 0, 3, 0, 'G'], [2, 0, 2, 1, 'D'], [3, 0, 3, 1, 'D'],
      [0, 1, 1, 1, 'D'], [1, 1, 1, 2, 'G'], [0, 2, 1, 2, 'S'], [1, 2, 2, 2, 'D'], [2, 2, 3, 2, 'L']],
    decals: [
      deco('text', 0, 0, 'E', 0, { text: "Bones are set into the wall in neat rows. Someone has chalked: “The dead keep the halls. The sun keeps the door.”" }),
      deco('lever', 2, 0, 'N', 2, { gate: gateAt(2, 0, 3, 0) }),
      deco('niche', 1, 1, 'N', 2, { item: 'sun_rune', gate: gateAt(1, 1, 1, 2) }),
      deco('fountain', 0, 1, 'W', 2),
      deco('text', 1, 2, 'W', 1, { text: "A cold draught whistles through the bones of this wall." }),
      deco('torch', 0, 0, 'S', 3), deco('torch', 1, 0, 'N', 2), deco('torch', 3, 0, 'E', 2), deco('torch', 1, 1, 'S', 0),
      deco('torch', 3, 1, 'E', 2), deco('torch', 2, 2, 'N', 2), deco('torch', 3, 2, 'E', 2), deco('torch', 0, 2, 'S', 2),
      deco('torch', 2, 1, 'E', 2), deco('skulls', 1, 0, 'S', 0), deco('skulls', 3, 1, 'W', 0), deco('skulls', 2, 2, 'S', 1),
      deco('banner', 0, 1, 'N', 3),
    ],
  },
  {
    name: 'The Ember Sanctum', wall: 'ember', wall2: 'obsidian', floor: 'floor3', ceil: 'ceil3', door: 'door_iron', startDir: 1,
    key: 'ember_key', goal: 'everflame', goalMonster: 'vampire', ambient: 0.12,
    monsters: { i: 'imp', k: 'magma', x: 'vampire', m: 'woad' },
    items: { 1: 'heal', 2: 'ration', 3: 'ember_key', 6: 'scroll_flame', 7: 'gold', 8: 'mana',
      A: 'helm3', B: 'sword4', C: 'staff3', E: 'legs3', F: 'boots3', H: 'chest3', I: 'mace3', J: 'bow4', K: 'helm4', N: 'staff4', O: 'mace4', P: 'chest4' },
    drops: ['helm3', 'chest3', 'legs3', 'boots3', 'sword3', 'mace3', 'bow3', 'staff3', 'legs4', 'boots4'],
    rooms: {
      '0,0': { pattern: ['.....', '.@...', '.....', '...1.', '.....'] },
      '1,0': { pattern: ['.i...', '.....', '.#.#.', '..A..', '...i.'] },
      '2,0': { pattern: ['.....', '.%.%.', '..k..', '.%.%.', '...B.'] },
      '3,0': { pattern: ['.....', '.1...', '..C..', '...8.', '.P...'] },
      '0,1': { pattern: ['.....', '.###.', '.#i#.', '.....', '.E...'] },
      '1,1': { pattern: ['.....', '.....', '..2..', '.....', '...F.'] },
      '0,2': { pattern: ['.....', '.k...', '..H..', '...3.', '.7.I.'] },
      '1,2': { pattern: ['.i...', '.#.#.', '..6..', '.#.#.', 'J..i.'] },
      '2,1': { pattern: ['.....', '.%.K.', '.....', '...%.', '....1'] },
      '3,1': { pattern: ['.....', '...%.', '..N..', '.%...', '...m.'] },
      '2,2': { pattern: ['.....', '.%...', '...i.', '...%.', '.O...'] },
      '3,2': { pattern: ['.....', '.....', '..x..', '.....', '.....'] },
    },
    links: [[0, 0, 1, 0, 'D'], [0, 0, 0, 1, 'D'], [1, 0, 2, 0, 'D'], [2, 0, 3, 0, 'D'], [0, 1, 1, 1, 'D'], [0, 1, 0, 2, 'G'],
      [0, 2, 1, 2, 'D'], [1, 1, 2, 1, 'L'], [2, 1, 3, 1, 'M'], [2, 2, 3, 2, 'M'], [2, 1, 2, 2, 'M'], [3, 1, 3, 2, 'M']],
    clearCorners: [[3, 2]],
    decals: [
      deco('text', 0, 0, 'N', 2, { text: "The air is hot and smells of ash. Beyond these halls the Everflame burns, and something old guards it." }),
      deco('lever', 3, 0, 'E', 2, { gate: gateAt(0, 1, 0, 2) }),
      deco('fountain', 1, 1, 'N', 2),
      deco('text', 1, 1, 'E', 0, { text: "Burned into the door frame: “Only the ember key opens the Sanctum.”" }),
      deco('torch', 0, 0, 'S', 0), deco('torch', 1, 0, 'N', 2), deco('torch', 2, 0, 'S', 2), deco('torch', 3, 0, 'N', 2),
      deco('torch', 0, 2, 'W', 2), deco('torch', 1, 2, 'S', 2), deco('torch', 2, 1, 'N', 1), deco('torch', 3, 1, 'N', 3),
      deco('torch', 3, 2, 'E', 1), deco('torch', 3, 2, 'E', 3), deco('torch', 2, 2, 'S', 1), deco('torch', 3, 2, 'S', 3),
      deco('banner', 2, 1, 'N', 3), deco('banner', 3, 1, 'N', 1), deco('skulls', 1, 1, 'S', 4), deco('grate', 0, 1, 'W', 1),
    ],
  },
];
