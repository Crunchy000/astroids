// Floor designs for the crawler. tools/build_levels.js turns these into levels.js.
// Rooms are keyed "col,row" on a 4x3 grid; each pattern is the 5x5 interior.
// Map characters: # wall, % second wall style, . floor, @ start, > stairs down, < stairs up (sealed),
// D door, L locked door (needs the floor's key), G gate (opened by a lever or niche), S cracked wall (tap to break).
// Lower-case letters are monsters and digits are items (see each floor's legend).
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
    monsters: { r: 'rat', o: 'ooze', g: 'goblin' },
    items: { 1: 'heal', 2: 'ration', 3: 'iron_key', 4: 'chain_shirt', 5: 'runed_sword', 6: 'scroll_flame', 7: 'gold', 8: 'mana' },
    rooms: {
      '0,0': { pattern: ['.....', '.@...', '.....', '..2..', '.1...'] },
      '1,0': { pattern: ['.....', '.#.#.', '..r..', '.#.#.', 'r....'] },
      '2,0': { pattern: ['...g.', '.....', '..%..', '.....', '.7...'] },
      '3,0': { pattern: ['.....', '.%.%.', '..o.>', '.%.%.', '.....'] },
      '0,1': { pattern: ['.....', '..o..', '.....', '.....', '.....'] },
      '1,1': { pattern: E },
      '2,1': { pattern: ['.....', '.###.', '.#o#.', '.....', '.....'] },
      '3,1': { pattern: ['r...r', '.....', '..8..', '.r...', '....1'] },
      '0,2': { pattern: ['.....', '.4...', '.....', '...7.', '..1..'] },
      '1,2': { pattern: ['.#...', '.#.g.', '...#.', '.3.#.', 'g....'] },
      '2,2': { pattern: ['.....', '.5.6.', '.....', '..7..', '.....'] },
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
    monsters: { s: 'skeleton', p: 'spider', f: 'shambler' },
    items: { 1: 'heal', 2: 'ration', 3: 'bone_key', 4: 'sun_rune', 5: 'yew_bow', 6: 'scroll_mend', 7: 'gold', 8: 'mana', 9: 'ward_amulet' },
    rooms: {
      '0,0': { pattern: ['.<...', '.@...', '.....', '...1.', '.....'] },
      '1,0': { pattern: ['.....', '.s.#.', '.....', '.#.s.', '.....'] },
      '2,0': { pattern: ['.....', '..p..', '.....', '.%.%.', '.....'] },
      '3,0': { pattern: ['...p.', '.....', '.%.%.', '.....', '.3...'] },
      '0,1': { pattern: ['.....', '.....', '...2.', '.....', '.....'] },
      '1,1': { pattern: ['.....', '.....', '..f..', '.....', '.....'] },
      '2,1': { pattern: ['.p...', '.....', '..6..', '.....', '...p.'] },
      '3,1': { pattern: ['.....', '.%.%.', '..4..', '.%s%.', '.....'] },
      '0,2': { pattern: ['.....', '..5..', '.....', '.7.8.', '.....'] },
      '1,2': { pattern: ['.....', '.###.', '.#9#.', '.#.#.', '.....'] },
      '2,2': { pattern: ['.....', '..s..', '.%.%.', '.....', '...f.'] },
      '3,2': { pattern: ['...p.', '.....', '..>..', '.....', '.....'] },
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
    key: 'ember_key', goal: 'everflame', goalMonster: 'lich', ambient: 0.12,
    monsters: { i: 'imp', k: 'knight', x: 'lich' },
    items: { 1: 'heal', 2: 'ration', 3: 'ember_key', 6: 'scroll_flame', 7: 'gold', 8: 'mana' },
    rooms: {
      '0,0': { pattern: ['.....', '.@...', '.....', '...1.', '.....'] },
      '1,0': { pattern: ['.i...', '.....', '.#.#.', '.....', '...i.'] },
      '2,0': { pattern: ['.....', '.%.%.', '..k..', '.%.%.', '.....'] },
      '3,0': { pattern: ['.....', '.1...', '.....', '...8.', '.....'] },
      '0,1': { pattern: ['.....', '.###.', '.#i#.', '.....', '.....'] },
      '1,1': { pattern: ['.....', '.....', '..2..', '.....', '.....'] },
      '0,2': { pattern: ['.....', '.k...', '.....', '...3.', '.7...'] },
      '1,2': { pattern: ['.i...', '.#.#.', '..6..', '.#.#.', '...i.'] },
      '2,1': { pattern: ['.....', '.%...', '.....', '...%.', '....1'] },
      '3,1': { pattern: ['.....', '...%.', '.....', '.%...', '.....'] },
      '2,2': { pattern: ['.....', '.%...', '...i.', '...%.', '.....'] },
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
