# Lanternfall

A first-person, step-and-turn dungeon crawler for phones. Four heroes go down six floors of cellars, crypts and drake caves to bring back the Everflame, the lantern that lit the town of Brindle.

**Play:** https://crunchy000.github.io/astroids/crawler/ (portrait phone first; works with a keyboard too)

## How it plays

- **Move:** the six arrows under the view turn left/right, step forward/back and step sideways. Hold an arrow to keep walking. Swiping the view also works (swipe left/right to turn, up/down to step).
- **Use:** tap the view (or the Use button) to open doors, pull levers, read inscriptions, drink from fountains and break cracked walls. Items on the floor of your square appear along the bottom of the view; tap one to pick it up.
- **Fight:** monsters move in real time and turn to face the way they walk, so you see them from the front, the side or the back. Each hero has two buttons. Brynja (Shieldmaiden) and Oswin (Cleric) stand at the front and hit what is directly in front of you; Sylka (Ranger) and Alder (Wizard) shoot down the corridor. Guard halves damage for 5 s, Heal mends whoever is worst hurt, Aimed shot and Firebolt hit hard on a longer cooldown. A red arrow at the edge of the view means you are being hit from the side or behind: turn to face it. Skeleton archers, the drakes and the final boss attack from range.
- **Floors:** six, each drawn by hand: the Old Cellars, the Sunken Cistern (a great pillared cistern), the Bone Halls (a crypt church between two winding catacombs), the Ossuary (rings within rings around a sealed heart), the Drake Roost (caves and nests) and the Ember Sanctum (a temple, and Lord Vesper). Each has a locked door and its key, a gate opened by a lever (or, in the Bone Halls, the sun rune), and a cracked wall with something behind it. The Map button shows what you have explored so far.
- **Gear:** every hero has a weapon and four armour slots (helmet, chest, legs, boots). Weapons come in five tiers (wooden, stone, copper, iron, crystal) and armour in four (leather, copper, iron, crystal). Each armour point blocks 3% of the damage that hero takes, up to 60%. Gear lies around the floors (try the cracked walls and the gated rooms) and monsters drop it; a green arrow in the bag marks an upgrade.
- **Profiles:** tap a hero's portrait for their profile: portrait, a blocky figure wearing their gear, level, health, mana, attack, armour and foes slain, and the five gear slots. Tap a slot to swap in something from the bag. The world pauses while the profile, bag or map is open.
- **Grow:** monsters give experience; each party level adds health, mana and damage.
- **Saves:** the game saves when you reach a new floor and when you drink from a fountain. If the party falls, you rise again from the last save.
- **Keyboard:** W/S or arrows to step, Q/E or left/right to turn, A/D to sidestep, Space to use, 1 to 8 for the hero buttons, B for the bag, M for the map, C for the profiles.

## How it is made

- `index.html` (layout and styles), `game.js` (renderer, game logic, UI and sound), `levels.js` (generated floors), `assets/` (pixel art).
- The view is drawn in software on a 192x160 canvas: a ray per column for textured walls and doors, per-pixel floor and ceiling casting, a lightmap from wall torches plus the party's own torch, and billboard sprites with a depth buffer. Doors and gates rise into the ceiling.
- The torchlight breathes slowly (a few per cent, over several seconds) and is applied after the light is banded, so band edges never jump. The bag, profile and party cards are patched in place rather than rebuilt, so their pictures never blink, and the view stops drawing while a full-screen sheet covers it.
- **Sound:** about 200 recorded clips from free sound packs (see "The sounds" below), played through the Web Audio API with a compressor and a stone-room echo. Each clip plays at a slightly different pitch every time so repeats don't grate. Each monster has its own voice for noticing you, attacking, getting hurt and dying, panned and quietened by where it stands, so you can hear a skeleton rattling off to your left. Each floor has its own ambience (a dungeon drone that deepens floor by floor, dripping water on the upper floors, fire in the Drake Roost and the Sanctum, far-off rumbles and things moving out of sight), and a heartbeat starts when a hero is close to falling.
- Floors are drawn by hand as text maps in `tools/floors.js`: walls, doors, gates, monsters and items, with wall decorations (torches, banners, levers, the niche, inscriptions) drawn onto the wall cells they hang on. `node crawler/tools/build_levels.js` writes `levels.js` and checks each floor: every decoration faces exactly one floor cell, every gate has a lever or niche, the floor can be finished and every cell reached (keys, levers, the rune niche and secret walls in the right order).
- `node crawler/tools/smoke_test.js` plays through the mechanics in headless Chromium (levers, keys, secret walls, equipping gear, the profile screen, the stairs on every floor, the rune niche, the boss and the win), finding everything from the level data so it keeps up with map changes.

### The art

- **Monsters and heroes:** the blocky monsters (each seen from the front, the side and the back) and the four framed hero portraits were made in Gemini for this game. `tools/cut_views.py SHEETS_DIR` cuts each view out: the flat-magenta sheets with a colour key that unmixes the magenta (and the purple drop shadows) from soft edges, the sheets painted on a fake grey checkerboard with BiRefNet masks plus a clean-up that takes back flames the model let go, keeps real gaps open, and removes checker grey from the edges without eating thin horns or flames. `tools/split_views.py` then gives all of a monster's views one scale, one palette and the same foot line, and a dark outline that fades out over two pixels; the renderer blends those soft pixels into whatever is behind the monster. The ember whelp, ash whelp, magma drake and frost drake are the swamp whelp and the moss drake recoloured by `tools/recolour.py`, which maps each sprite's body (and the whelp's belly) by brightness onto a new colour ramp and keeps the outline and eyes; it also makes the key icons for the Cistern, the Ossuary and the Roost. The party cards use a square crop of each portrait; the profile shows the whole picture.
- **Gear icons:** `tools/gear_icons.py` draws all 36 weapon and armour icons from simple shapes on a 16x16 grid in each tier's colours.
- **The blocky figure** on the profile screen is drawn live in `game.js` (boxes in an oblique view, two pixels per block) and changes with every piece of armour.
- **Everything else** (wall, floor and door textures, wall details, items and the title picture) was painted on a Google Colab T4 GPU with Stable Diffusion XL and the `nerijs/pixel-art-xl` LoRA, then turned into true low-resolution pixel art here:

1. `tools/colab/dc_server.py` runs on the Colab runtime as a job queue. It keeps SDXL (fp16, with the fp16-fixed VAE) and the LoRA loaded, makes wall and floor textures seamless by switching every convolution to circular padding, and cuts sprites out of their background with `rembg` (`isnet-general-use`).
2. `tools/colab/mkjobs.py` writes the prompts (two or three seeds each); `tools/colab/cx.py` submits jobs and downloads results through the `colab` CLI.
3. `tools/pixelate.py RAW_DIR` box-downscales each picture (textures to 64x64, monsters to 80 to 128 px tall, items to 32x32, portraits to 64x64, the title to 192x336), cuts the palette to 20 to 48 colours without dithering, hardens the alpha and adds a one-pixel outline to sprites. `tools/picks.json` records which seed was chosen for each asset; `--sheet` makes a contact sheet to choose from.

### The sounds

`tools/build_sounds.py PACKS_DIR` cuts each clip to its sound (or to one cry from a longer recording), pitches some for bigger or smaller creatures, levels them all to the same loudness, cross-fades the ambience loops and writes mono MP3s to `assets/sfx/` (about 1.5 MB). Every pack used is listed, with its author, licence and what it supplies, under "External resources" below.

## External resources

Everything the game uses that came from outside this repository, grouped by the collection it came from. The game itself loads nothing from other sites: these were used once to make the files in `assets/`.

### Sound effect collections (all from OpenGameArt.org)

CC0 collections need no credit; they are listed with thanks. The one CC-BY collection is credited as its licence asks.

| Collection | Author | Licence | Used for |
|---|---|---|---|
| [50 RPG sound effects](https://opengameart.org/content/50-rpg-sound-effects) | Kenney | CC0 | footsteps, turning, sword and arrow hits, levers, opening and closing the bag and pages, footsteps of golems, whelps and woad raiders |
| [Interface Sounds](https://opengameart.org/content/interface-sounds) | Kenney | CC0 | the menu tick |
| [80 CC0 RPG SFX](https://opengameart.org/content/80-cc0-rpg-sfx) | rubberduck | CC0 | coins, picking things up, the firebolt, drake and swamp whelp cries, golem hurt and death, slime attack and death |
| [80 CC0 creature SFX](https://opengameart.org/content/80-cc0-creature-sfx) | rubberduck | CC0 | drake and swamp whelp attacks, the drake's breath, orc and woad raider attacks and deaths, spider hurt and death |
| [100 CC0 SFX](https://opengameart.org/content/100-cc0-sfx) | rubberduck | CC0 | bell, gong, lever, unlocking, the map, splashes |
| [150 Combat Sound Effects (gathers CC0 sounds by Kenney, lentikula and others)](https://opengameart.org/content/150-combat-sound-effects) | untamedpixels | CC0 | bumping into walls, mace and sword hits, fire, levelling up, rumbles, thuds, victory, spell impacts |
| [Swishes Sound Pack](https://opengameart.org/content/swishes-sound-pack) | artisticdude | CC0 | sword and mace swings |
| [RPG Sound Pack](https://opengameart.org/content/rpg-sound-pack) | artisticdude | CC0 | a sword swing, blocking, equipping, picking up gear, arrow hits, golem, orc, woad raider, slime, spider and vampire voices |
| [Battle Sound Effects](https://opengameart.org/content/battle-sound-effects) | artisticdude | CC-BY 3.0 (also offered as CC-BY-SA 3.0) | the bow shot |
| [20 Sword Sound Effects (Attacks and Clashes)](https://opengameart.org/content/20-sword-sound-effects-attacks-and-clashes) | StarNinjas | CC0 | blade clanks |
| [10 Impact/Shield Blocks](https://opengameart.org/content/10-impactshield-blocks) | StarNinjas | CC0 | guarding and shield blocks |
| [Cave In](https://opengameart.org/content/cave-in) | StarNinjas | CC0 | secret walls crumbling, golem death |
| [Fantasy Sound Effects (Tinysized SFX)](https://opengameart.org/content/fantasy-sound-effects-tinysized-sfx) | Vehicle | CC0 | drawing weapons, single water drips, eating |
| [Loopable Dungeon Ambience](https://opengameart.org/content/loopable-dungeon-ambience) | JaggedStone | CC0 | the dungeon drone under every floor |
| [Magic Spell SFX](https://opengameart.org/content/magic-spell-sfx) | JaggedStone | CC0 | casting spells, zaps |
| [Dripping water loop](https://opengameart.org/content/dripping-water-loop) | Independent.nu | CC0 | the dripping-water ambience |
| [Fire Crackling](https://opengameart.org/content/fire-crackling) | AntumDeluge | CC0 | the Sanctum brazier fire |
| [Evil Laugh](https://opengameart.org/content/evil-laugh) | AntumDeluge | CC0 | the vampire noticing you |
| [Zombie / Skeleton / Monster Voice Effects](https://opengameart.org/content/zombie-skeleton-monster-voice-effects) | ArcadeParty | CC0 | the male heroes' hurt and falling cries |
| [Bones rattle](https://opengameart.org/content/bones-rattle) | congusbongus | CC0 | skeletons moving and getting hurt |
| [SkeletonSFXShortPack](https://opengameart.org/content/skeletonsfxshortpack) | Colodical | CC0 | skeletons noticing you and dying |
| [Insect or alien scream (short)](https://opengameart.org/content/insect-or-alien-scream-short) | qubodup | CC0 | the spider noticing you |
| [Liquid Bottle Drink Set](https://opengameart.org/content/liquid-bottle-drink-set) | qubodup | CC0 | uncorking and drinking potions |
| [3 dark magic spells](https://opengameart.org/content/3-dark-magic-spells) | qubodup | CC0 | summoning, the vampire's bolt, the game-over sting |
| [Ghost Monster Voice Moaning & Growling](https://opengameart.org/content/ghost-monster-voice-moaning-growling) | qubodup | CC0 | the vampire dying |
| [Dragon Flap](https://opengameart.org/content/dragon-flap-0) | VishwaJai | CC0 | the ember whelp's wings |
| [Stone Door](https://opengameart.org/content/stone-door) | bonebrah | CC0 | doors |
| [Iron Door](https://opengameart.org/content/iron-door) | themightyglider | CC0 | a gate slamming shut |
| [Chain winch sounds](https://opengameart.org/content/chain-winch-sounds) | bart | CC0 | gates winching up |
| [Heartbeat sounds](https://opengameart.org/content/heartbeat-sounds) | bart | CC0 | the low-health heartbeat |
| [Cure Magic](https://opengameart.org/content/cure-magic) | Someoneman | CC0 | healing |
| [Slime jump effect](https://opengameart.org/content/slime-jump-effect) | KobatoGames | CC0 | the slime moving |
| [Female Hurt Grunts & Groans](https://opengameart.org/content/female-hurt-grunts-groans) | Nocturnal_Vanguard | CC0 | the female heroes' hurt and falling cries |
| [Tiny vicious creature](https://opengameart.org/content/tiny-vicious-creature) | Darsycho | CC0 | all the ember whelp's voices |

### Art

| Collection or model | From | Licence | Used for |
|---|---|---|---|
| Monster and hero picture sheets | supplied for this game, made with Google Gemini | made for this game | every monster (front, side and back; the four extra dragons are recolours of two of them) and the four hero portraits |
| [Stable Diffusion XL base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) | Stability AI | CreativeML Open RAIL++-M | wall, floor and door textures, wall details, items and the title picture |
| [Pixel Art XL LoRA](https://huggingface.co/nerijs/pixel-art-xl) | nerijs | CreativeML Open RAIL-M | the pixel-art style for the pictures above |
| [SDXL VAE fp16 fix](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix) | madebyollin | MIT | decoding those pictures in half precision |
| [rembg](https://github.com/danielgatis/rembg) with its IS-Net (isnet-general-use) model | Daniel Gatis; model by Xuebin Qin and others | MIT; model Apache 2.0 | cutting items and decals out of their backgrounds |
| [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) (birefnet-general, run through rembg) | Peng Zheng and others | MIT | masking the monsters on the checkerboard sheets |

### Tools used to build it (not shipped with the game)

- [Google Colab](https://colab.research.google.com/) (a T4 GPU runtime) with [PyTorch](https://pytorch.org/) and [Diffusers](https://github.com/huggingface/diffusers) to run the picture models.
- [Pillow](https://python-pillow.org/), [NumPy](https://numpy.org/) and [SciPy](https://scipy.org/) for cutting, scaling and palettes.
- [FFmpeg](https://ffmpeg.org/) with [LAME](https://lame.sourceforge.io/) to cut, level and encode the sounds.
- [Playwright](https://playwright.dev/) with headless Chromium for the smoke test.

The game is an original work in the genre of classic grid-based dungeon crawlers, with a blocky, voxel-inspired look; the setting, characters, monsters and maps are its own.
