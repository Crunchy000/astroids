# Writes the four art batches for the crawler (jobs/jA..jD.json). Submit each with: CS=SESSION python3 cx.py run jA jobs/jA.json nowait
import json
T = "pixel art, seamless tileable texture, close-up of {}, front view, flat orthographic, even lighting, 16-bit dungeon crawler game texture, dark fantasy"
Tn = "pixel art, {}, front view, flat, filling the whole frame, even lighting, 16-bit dungeon crawler game texture, dark fantasy"
D = "pixel art, {}, front view, centered, isolated on a plain white background, 16-bit dungeon crawler game sprite, dark fantasy"
M = "pixel art, {}, facing the viewer, full body, front view, centered, dark fantasy RPG enemy sprite, 16-bit retro game, plain white background"
I = "pixel art icon, {}, centered, single object, RPG inventory item, 16-bit retro game, bold outline, plain white background"
Pp = "pixel art portrait, head and shoulders, facing the viewer, {}, plain dark background, 16-bit fantasy RPG character portrait"
s2 = [11, 12]
A = [dict(name=n, tile=True, seeds=s2, steps=24, prompt=T.format(p)) for n, p in [
  ('stone', 'a dungeon wall made of three rows of huge rough grey stone blocks with thick dark mortar'),
  ('moss', 'a dungeon wall made of three rows of huge grey stone blocks covered in patches of green moss'),
  ('crypt', 'a crypt wall made of three rows of huge pale yellowed limestone blocks with cracks'),
  ('bones', 'an ossuary wall packed with skulls and bones set in dark stone'),
  ('ember', 'a wall made of three rows of huge dark red bricks with glowing orange cracks'),
  ('obsidian', 'a wall made of huge black obsidian blocks with faint glowing orange veins'),
  ('floor1', 'a dungeon floor of four large square grey flagstones with cracks, top-down view'),
  ('floor2', 'a crypt floor of four large pale square stone slabs with dust and cracks, top-down view'),
  ('floor3', 'a floor of four large square dark basalt tiles with glowing orange cracks, top-down view'),
  ('ceil1', 'a dark rough stone dungeon ceiling with old wooden beams, seen from below'),
  ('ceil2', 'a dark rough pale rock cave ceiling with cobwebs, seen from below'),
  ('ceil3', 'a dark scorched black volcanic rock ceiling with faint embers, seen from below'),
]] + [dict(name=n, seeds=s2, steps=24, prompt=Tn.format(p)) for n, p in [
  ('door_wood', 'a heavy arched wooden dungeon door with black iron bands and rivets'),
  ('door_iron', 'a heavy rusted iron dungeon door with rivets and a small barred window'),
  ('stairs', 'a stone archway in a dungeon wall with stone steps leading down into darkness'),
  ('stairs_up', 'a stone archway in a dungeon wall with stone steps leading up, blocked by fallen rubble'),
]]
B = [dict(name=n, cut=True, seeds=s2, steps=24, prompt=M.format(p)) for n, p in [
  ('rat', 'a giant brown sewer rat with red eyes and yellow teeth, crouching'),
  ('ooze', 'a green translucent slime blob monster with bones floating inside it'),
  ('goblin', 'a green swamp goblin warrior with a crude spear, wearing leather rags'),
  ('skeleton', 'a skeleton warrior with a rusty sword and a round wooden shield'),
  ('spider', 'a giant black spider with many glowing red eyes'),
  ('shambler', 'a hulking humanoid fungus monster covered in mushrooms, releasing spores'),
  ('imp', 'a small red fire imp with bat wings, horns and flames'),
  ('knight', 'an undead knight in black rusted plate armor holding a greatsword, glowing blue eyes'),
  ('lich', 'a skeletal lich sorcerer in tattered grey robes and an iron crown holding a staff, embers swirling'),
]]
C = [dict(name=n, cut=True, seeds=s2, steps=22, w=768, h=768, prompt=I.format(p)) for n, p in [
  ('heal', 'a round glass potion bottle filled with red liquid, cork stopper'),
  ('mana', 'a round glass potion bottle filled with glowing blue liquid, cork stopper'),
  ('ration', 'a loaf of bread and a wedge of cheese'),
  ('iron_key', 'an old black iron key'),
  ('bone_key', 'a key carved from white bone'),
  ('ember_key', 'a key of black metal with a glowing orange gem in the handle'),
  ('chain_shirt', 'a chainmail shirt'),
  ('runed_sword', 'a steel longsword with glowing blue runes on the blade, pointing up'),
  ('yew_bow', 'a tall longbow made of yew wood with a string'),
  ('ward_amulet', 'a silver amulet with a blue gem on a chain'),
  ('scroll_flame', 'a rolled parchment scroll with a red wax seal'),
  ('scroll_mend', 'a rolled parchment scroll tied with a green ribbon'),
  ('sun_rune', 'a round golden stone disc engraved with a sun symbol'),
  ('gold', 'a small pile of shiny gold coins'),
  ('everflame', 'a brass lantern with a bright magical white and gold flame inside'),
  ('w_sword', 'a simple iron short sword pointing up'),
  ('w_bow', 'a simple wooden short bow'),
  ('w_mace', 'an iron flanged mace'),
  ('w_staff', 'a wooden wizard staff topped with a glowing blue crystal'),
  ('s_guard', 'a round wooden shield with an iron rim and boss'),
  ('s_aim', 'a single arrow with red feathers, diagonal'),
  ('s_heal', 'a glowing golden sun holy symbol with green sparkles'),
  ('s_fire', 'a blazing orange fireball'),
]]
Dd = [dict(name=n, cut=True, seeds=s2, steps=24, w=768, h=768, prompt=D.format(p)) for n, p in [
  ('torch', 'a burning torch in an iron wall sconce'),
  ('banner', 'a tattered dark red cloth banner with a gold emblem, hanging from a pole'),
  ('fountain', 'a small stone wall fountain with a carved face spout pouring water into a stone basin'),
  ('lever', 'an iron wall lever with a wooden handle pointing up, mounted on a metal plate'),
  ('niche', 'an empty arched stone wall niche with a sun symbol carved above it'),
  ('plaque', 'a stone tablet with carved runes'),
  ('grate', 'a square rusty iron sewer grate'),
  ('chains', 'rusty iron shackles and chains hanging from a ring'),
  ('skulls', 'a pile of human skulls'),
]] + [dict(name=n, seeds=s2, steps=26, prompt=Pp.format(p)) for n, p in [
  ('p_fighter', 'a stern bearded warrior with black hair and a scarred face, wearing a steel helmet and armor'),
  ('p_cleric', 'a kind bald middle-aged priest with a grey beard, wearing white robes with a gold sun symbol'),
  ('p_ranger', 'a young woman ranger with dark skin and braided hair, wearing a green hood'),
  ('p_mage', 'a young sorceress with long silver hair and violet robes, glowing eyes'),
]] + [dict(name='title', w=768, h=1344, seeds=[21, 22, 23], steps=28, prompt="pixel art, four adventurers holding torches standing at the top of a long stone stairway descending into a vast dark underground catacomb, a faint golden glow far below, dramatic lighting, dark fantasy, 16-bit retro game title screen art, no text")]
for k, v in dict(jA=A, jB=B, jC=C, jD=Dd).items():
    json.dump({'items': v}, open(f'jobs/{k}.json', 'w'))
    print(k, len(v), sum(len(i['seeds']) for i in v))
