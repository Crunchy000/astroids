# Lanternfall

A first-person, step-and-turn dungeon crawler for phones. Four heroes go down three floors of catacombs to bring back the Everflame, the lantern that lit the town of Brindle.

**Play:** https://crunchy000.github.io/astroids/crawler/ (portrait phone first; works with a keyboard too)

## How it plays

- **Move:** the six arrows under the view turn left/right, step forward/back and step sideways. Hold an arrow to keep walking. Swiping the view also works (swipe left/right to turn, up/down to step).
- **Use:** tap the view (or the Use button) to open doors, pull levers, read inscriptions, drink from fountains and break cracked walls. Items on the floor of your square appear along the bottom of the view; tap one to pick it up.
- **Fight:** monsters move in real time. Each hero has two buttons. Brann (Fighter) and Oswin (Cleric) stand at the front and hit what is directly in front of you; Sylka (Ranger) and Ilsa (Mage) shoot down the corridor. Guard halves damage for 5 s, Heal mends whoever is worst hurt, Aimed shot and Firebolt hit hard on a longer cooldown. A red arrow at the edge of the view means you are being hit from the side or behind: turn to face it.
- **Grow:** monsters give experience; each party level adds health, mana and damage. Better weapons and armour are hidden around the floors (try the cracked walls).
- **Saves:** the game saves when you reach a new floor and when you drink from a fountain. If the party falls, you rise again from the last save.
- **Keyboard:** W/S or arrows to step, Q/E or left/right to turn, A/D to sidestep, Space to use, 1 to 8 for the hero buttons, B for the bag, M for the map.

## How it is made

- `index.html` (layout and styles), `game.js` (renderer, game logic, UI and synthesised sound), `levels.js` (generated floors), `assets/` (pixel art).
- The view is drawn in software on a 192x160 canvas: a ray per column for textured walls and doors, per-pixel floor and ceiling casting, a lightmap from wall torches plus the party's own torch, and billboard sprites with a depth buffer. Doors and gates rise into the ceiling.
- Floors are designed in `tools/floors.js` as a 4x3 grid of rooms; `node crawler/tools/build_levels.js` writes `levels.js` and checks each floor can be finished (keys, levers, the rune niche and secret walls in the right order).
- `node crawler/tools/smoke_test.js` plays through the mechanics in headless Chromium (levers, keys, secret walls, stairs, the rune niche, the boss and the win).

### The art (Colab)

All textures, monsters, items, wall details, hero portraits and the title picture were painted on a Google Colab T4 GPU with Stable Diffusion XL and the `nerijs/pixel-art-xl` LoRA, then turned into true low-resolution pixel art here:

1. `tools/colab/dc_server.py` runs on the Colab runtime as a job queue. It keeps SDXL (fp16, with the fp16-fixed VAE) and the LoRA loaded, makes wall and floor textures seamless by switching every convolution to circular padding, and cuts sprites out of their background with `rembg` (`isnet-general-use`).
2. `tools/colab/mkjobs.py` writes the prompts (two or three seeds each); `tools/colab/cx.py` submits jobs and downloads results through the `colab` CLI.
3. `tools/pixelate.py RAW_DIR` box-downscales each picture (textures to 64x64, monsters to 80 to 128 px tall, items to 32x32, portraits to 64x64, the title to 192x336), cuts the palette to 20 to 48 colours without dithering, hardens the alpha and adds a one-pixel outline to sprites. `tools/picks.json` records which seed was chosen for each asset; `--sheet` makes a contact sheet to choose from.

The game is an original work in the genre of classic grid-based dungeon crawlers; the setting, characters, monsters and maps are its own.
