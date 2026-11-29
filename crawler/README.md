# Lanternfall

A first-person, step-and-turn dungeon crawler for phones. Four heroes go down three floors of catacombs to bring back the Everflame, the lantern that lit the town of Brindle.

**Play:** https://crunchy000.github.io/astroids/crawler/ (portrait phone first; works with a keyboard too)

## How it plays

- **Move:** the six arrows under the view turn left/right, step forward/back and step sideways. Hold an arrow to keep walking. Swiping the view also works (swipe left/right to turn, up/down to step).
- **Use:** tap the view (or the Use button) to open doors, pull levers, read inscriptions, drink from fountains and break cracked walls. Items on the floor of your square appear along the bottom of the view; tap one to pick it up.
- **Fight:** monsters move in real time and turn to face the way they walk, so you see them from the front, the side or the back. Each hero has two buttons. Brynja (Shieldmaiden) and Oswin (Cleric) stand at the front and hit what is directly in front of you; Sylka (Ranger) and Alder (Wizard) shoot down the corridor. Guard halves damage for 5 s, Heal mends whoever is worst hurt, Aimed shot and Firebolt hit hard on a longer cooldown. A red arrow at the edge of the view means you are being hit from the side or behind: turn to face it. Skeleton archers, the moss drake and the final boss attack from range. Not every chest is a chest.
- **Gear:** every hero has a weapon and four armour slots (helmet, chest, legs, boots). Weapons come in five tiers (wooden, stone, copper, iron, crystal) and armour in four (leather, copper, iron, crystal). Each armour point blocks 3% of the damage that hero takes, up to 60%. Gear lies around the floors (try the cracked walls and the gated rooms) and monsters drop it; a green arrow in the bag marks an upgrade.
- **Profiles:** tap a hero's portrait for their profile: portrait, a blocky figure wearing their gear, level, health, mana, attack, armour and foes slain, and the five gear slots. Tap a slot to swap in something from the bag. The world pauses while the profile, bag or map is open.
- **Grow:** monsters give experience; each party level adds health, mana and damage.
- **Saves:** the game saves when you reach a new floor and when you drink from a fountain. If the party falls, you rise again from the last save.
- **Keyboard:** W/S or arrows to step, Q/E or left/right to turn, A/D to sidestep, Space to use, 1 to 8 for the hero buttons, B for the bag, M for the map, C for the profiles.

## How it is made

- `index.html` (layout and styles), `game.js` (renderer, game logic, UI and sound), `levels.js` (generated floors), `assets/` (pixel art).
- The view is drawn in software on a 192x160 canvas: a ray per column for textured walls and doors, per-pixel floor and ceiling casting, a lightmap from wall torches plus the party's own torch, and billboard sprites with a depth buffer. Doors and gates rise into the ceiling.
- The torchlight breathes slowly (a few per cent, over several seconds) and is applied after the light is banded, so band edges never jump. The bag, profile and party cards are patched in place rather than rebuilt, so their pictures never blink, and the view stops drawing while a full-screen sheet covers it.
- **Sound:** about 200 recorded clips from free sound packs (see "The sounds" below), played through the Web Audio API with a compressor and a stone-room echo. Each clip plays at a slightly different pitch every time so repeats don't grate. Each monster has its own voice for noticing you, attacking, getting hurt and dying, panned and quietened by where it stands, so you can hear a skeleton rattling off to your left. Each floor has its own ambience (a dungeon drone that deepens floor by floor, dripping water on the upper floors, brazier fire in the Sanctum, far-off rumbles and things moving out of sight), and a heartbeat starts when a hero is close to falling.
- Floors are designed in `tools/floors.js` as a 4x3 grid of rooms; `node crawler/tools/build_levels.js` writes `levels.js` and checks each floor can be finished (keys, levers, the rune niche and secret walls in the right order).
- `node crawler/tools/smoke_test.js` plays through the mechanics in headless Chromium (levers, keys, secret walls, equipping gear, the profile screen, stairs, the rune niche, the boss and the win).

### The art

- **Monsters and heroes:** the blocky monsters (each seen from the front, the side and the back) and the four framed hero portraits were made in Gemini for this game. Each view was cut out with `rembg` and reduced by `tools/split_views.py`, which gives all of a monster's views one scale, one palette and the same foot line. The party cards use a square crop of each portrait; the profile shows the whole picture.
- **Gear icons:** `tools/gear_icons.py` draws all 36 weapon and armour icons from simple shapes on a 16x16 grid in each tier's colours.
- **The blocky figure** on the profile screen is drawn live in `game.js` (boxes in an oblique view, two pixels per block) and changes with every piece of armour.
- **Everything else** (wall, floor and door textures, wall details, items and the title picture) was painted on a Google Colab T4 GPU with Stable Diffusion XL and the `nerijs/pixel-art-xl` LoRA, then turned into true low-resolution pixel art here:

1. `tools/colab/dc_server.py` runs on the Colab runtime as a job queue. It keeps SDXL (fp16, with the fp16-fixed VAE) and the LoRA loaded, makes wall and floor textures seamless by switching every convolution to circular padding, and cuts sprites out of their background with `rembg` (`isnet-general-use`).
2. `tools/colab/mkjobs.py` writes the prompts (two or three seeds each); `tools/colab/cx.py` submits jobs and downloads results through the `colab` CLI.
3. `tools/pixelate.py RAW_DIR` box-downscales each picture (textures to 64x64, monsters to 80 to 128 px tall, items to 32x32, portraits to 64x64, the title to 192x336), cuts the palette to 20 to 48 colours without dithering, hardens the alpha and adds a one-pixel outline to sprites. `tools/picks.json` records which seed was chosen for each asset; `--sheet` makes a contact sheet to choose from.

### The sounds

`tools/build_sounds.py PACKS_DIR` cuts each clip to its sound (or to one cry from a longer recording), pitches some for bigger or smaller creatures, levels them all to the same loudness, cross-fades the ambience loops and writes mono MP3s to `assets/sfx/` (about 1.5 MB). The sources, all from OpenGameArt:

- CC0 (no attribution needed; credited with thanks): Kenney ("50 RPG sound effects", "Interface Sounds"); rubberduck ("80 CC0 RPG SFX", "80 CC0 creature SFX", "100 CC0 SFX"); untamedpixels ("150 Combat Sound Effects", which gathers CC0 sounds by Kenney, lentikula and others); artisticdude ("Swishes Sound Pack", "RPG Sound Pack"); StarNinjas ("20 Sword Sound Effects", "10 Impact/Shield Blocks", "Cave In"); Vehicle ("Fantasy Sound Effects (Tinysized SFX)"); JaggedStone ("Loopable Dungeon Ambience", "Magic Spell SFX"); Independent.nu ("Dripping water loop"); AntumDeluge ("Fire Crackling", "Evil Laugh"); ArcadeParty ("Zombie / Skeleton / Monster Voice Effects"); congusbongus ("Bones rattle"); Colodical ("SkeletonSFXShortPack"); qubodup ("Squeaky Rat", "Insect or alien scream (short)", "Liquid Bottle Drink Set", "3 dark magic spells", "Ghost Monster Voice Moaning & Growling"); VishwaJai ("Dragon Flap"); bonebrah ("Stone Door"); themightyglider ("Iron Door"); bart ("Chain winch sounds", "Heartbeat sounds"); Someoneman ("Cure Magic"); KobatoGames ("Slime jump effect"); Nocturnal_Vanguard ("Female Hurt Grunts & Groans"); Darsycho ("Tiny vicious creature").
- CC-BY 3.0: the bow shot is from "Battle Sound Effects" by artisticdude.

The game is an original work in the genre of classic grid-based dungeon crawlers, with a blocky, voxel-inspired look; the setting, characters, monsters and maps are its own.
