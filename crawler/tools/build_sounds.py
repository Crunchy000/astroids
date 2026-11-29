"""Cut, level and encode the game's recorded sound effects.

    python crawler/tools/build_sounds.py PACKS_DIR

PACKS_DIR holds the free sound packs below, downloaded from OpenGameArt and unpacked in place (folder names as listed).
Every clip is trimmed to its sound, optionally cut to one event, pitched, filtered and faded, levelled so its loudest
50 ms sits at the same loudness (peaks kept under -1 dBFS), made mono and written as MP3 to assets/sfx/NAME.mp3
(NAME_1.mp3, NAME_2.mp3 ... when a sound has variants; the game picks one at random). Loops are cross-faded so they
repeat without a seam. Writes assets/sfx/index.json with the number of variants of each sound.

Sources (all CC0 unless noted; see README for credits):
  x/RPGsounds_Kenney           Kenney, "RPG Audio"                      opengameart.org/content/50-rpg-sound-effects
  x/kenney_interfaceSounds     Kenney, "Interface Sounds"               opengameart.org/content/interface-sounds
  x/80-CC0-RPG-SFX_0           rubberduck, "80 CC0 RPG SFX"             opengameart.org/content/80-cc0-rpg-sfx
  x/80-CC0-creature-SFX_0      rubberduck, "80 CC0 creature SFX"        opengameart.org/content/80-cc0-creature-sfx
  x/100-CC0-SFX_0              rubberduck, "100 CC0 SFX"                opengameart.org/content/100-cc0-sfx
  dl2/<slug>                   the OpenGameArt page opengameart.org/content/<slug>
  dl2/battle-sound-effects     artisticdude, "Battle Sound Effects" (CC-BY 3.0: the bow)
The full list of authors is in crawler/README.md.
"""
import os, sys, json, subprocess, tempfile
import numpy as np

SR = 44100
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'assets', 'sfx')

K = 'x/RPGsounds_Kenney/OGG/'
UI = 'x/kenney_interfaceSounds/Audio/'
G = 'x/80-CC0-RPG-SFX_0/'
C = 'x/80-CC0-creature-SFX_0/'
H = 'x/100-CC0-SFX_0/'
R = 'dl2/rpg-sound-pack/rpg_sound_pack_x/RPG Sound Pack/'
M = 'dl2/150-combat-sound-effects/150gameeffectsounds_x/'
T = 'dl2/fantasy-sound-effects-tinysized-sfx/tinysized_x/sfx-cc0/'
SW = 'dl2/20-sword-sound-effects-attacks-and-clashes/'
IM = 'dl2/10-impactshield-blocks/impact_-_starninjas_x/'
BONES = 'dl2/bones-rattle/bones_rattle_x/'
ZV = 'dl2/zombie-skeleton-monster-voice-effects/Voice%20Effects%20Zombie-Skeleton-Monster%20Human%20Male_x/Voice Effects Zombie-Skeleton-Monster Human Male/'
FEM = 'dl2/female-hurt-grunts-groans/female_hurt_grunts_groans_1.ogg'
TINY = 'dl2/tiny-vicious-creature/tiny-vicious-creature.ogg'
DARK = 'dl2/3-dark-magic-spells/dark_magic_x/dark_magic/'
RAT = 'dl2/squeaky-rat/qubodupSqueakyRat_x/qubodupSqueakyRat/qubodupSqueakyRat'
CURE = 'dl2/cure-magic/curemagic_x/'
DRINK = 'dl2/liquid-bottle-drink-set/qubodup-bottle-and-drink-sounds_x/qubodup-bottle-and-drink-sounds/'
MOAN = 'dl2/ghost-monster-voice-moaning-growling/qubodup-GhostMoans_x/qubodup-GhostMoans/wav/'

# name: list of (source, options). Options: s/e start and end (s), ev pick one event, max cut with a fade, rate pitch
# (and speed) factor, hp/lp filters (Hz), db extra level, loop cross-faded loop length (s).
SPEC = {
    # moving about
    'step': [(K + f'footstep0{i}.ogg', {}) for i in (0, 1, 3, 6, 7, 8)],
    'turn': [(K + f'cloth{i}.ogg', {'max': 0.35}) for i in (1, 2, 3)],
    'bump': [(M + '01_combat_melee/impact_punch_medium_000_48kHz_16bit_0.36s_bd322da3_s02.wav', {'rate': 0.8, 'lp': 2500}),
             (M + '01_combat_melee/impact_punch_medium_003_48kHz_16bit_0.36s_a434f34d_s02.wav', {'rate': 0.8, 'lp': 2500})],
    # the party's weapons and spells
    'swing_sword': [('dl2/swishes-sound-pack/swishes_x/swishes/' + f'swish-{i}.wav', {}) for i in (1, 7, 9, 11)] + [(R + 'battle/swing3.wav', {})],
    'swing_mace': [('dl2/swishes-sound-pack/swishes_x/swishes/' + f'swish-{i}.wav', {'rate': 0.8}) for i in (2, 3, 4, 8)],
    'hit_sword': [(K + 'knifeSlice.ogg', {'max': 0.45}), (K + 'knifeSlice2.ogg', {'max': 0.45}),
                  (M + '01_combat_melee/knife_slice_48kHz_16bit_0.51s_9438a1db_s03.wav', {'max': 0.45})],
    'hit_mace': [(M + f'01_combat_melee/{f}', {}) for f in ('impact_punch_heavy_000_48kHz_16bit_0.65s_8fb58ba7_s02.wav',
                 'impact_punch_heavy_001_48kHz_16bit_0.54s_fb104b0a_s02.wav', 'impact_punch_heavy_003_48kHz_16bit_0.47s_2546df80_s02.wav')],
    'thud': [(M + f'01_combat_melee/{f}', {}) for f in ('impact_punch_medium_001_48kHz_16bit_0.35s_bfeb7339_s02.wav',
             'impact_punch_medium_002_48kHz_16bit_0.42s_212c5895_s02.wav', 'impact_punch_medium_004_48kHz_16bit_0.44s_0fa50bbe_s02.wav')],
    'clank': [(SW + f'sword_clash_-_starninjas_0_x/sword_clash.{i}.ogg', {'max': 0.6}) for i in (2, 4, 5, 10)],
    'bow': [('dl2/battle-sound-effects/battle_sound_effects_0_x/battle_sound_effects/Bow.wav', {})],
    'draw': [(T + 'quiver-leather-squeeze-01.wav', {'max': 0.5}), (T + 'quiver-leather-squeeze-02.wav', {'max': 0.5})],
    'arrowhit': [(K + 'chop.ogg', {}), (R + 'NPC/beetle/bite-small3.wav', {'rate': 0.8})],
    'zap': [('dl2/magic-spell-sfx/magical_5.ogg', {'max': 0.7}), ('dl2/magic-spell-sfx/magical_6.ogg', {'max': 0.7})],
    'zaphit': [(M + f'04_magic_spells/Lightning Spell Impact {i}_s06.wav', {'max': 0.9}) for i in (4, 5)],
    'firebolt': [(G + f'spell_fire_0{i}.ogg', {'max': 0.9}) for i in (1, 2, 6)],
    'fire': [(M + f'04_magic_spells/Fire Spell Impact {i}_s06.wav', {'max': 1.4}) for i in (3, 4)],
    'guard': [(IM + 'impact.1.ogg', {}), (IM + 'impact.9.ogg', {})],
    'heal': [(CURE + f'Cure{i}.wav', {'max': 1.3}) for i in (1, 3, 8)],
    # the party gets hurt
    'block': [(R + 'inventory/chainmail1.wav', {}), (R + 'inventory/chainmail2.wav', {})],
    'shield': [(IM + 'impact.3.ogg', {}), (IM + 'impact.6.ogg', {})],
    'ouch_f': [(FEM, {'ev': i}) for i in (2, 3, 4)],
    'ouch_m': [(ZV + f'humanYell{i}.wav', {}) for i in (1, 2, 5)],
    'fall_f': [(FEM, {'ev': 7})],
    'fall_m': [(ZV + 'humanDeath2.wav', {})],
    'heartbeat': [('dl2/heartbeat-sounds/heartbeat_slow_0.wav', {'s': 0, 'e': 0.62})],
    # the world
    'door': [('dl2/stone-door/stone_door.ogg', {})],
    'gate': [('dl2/chain-winch-sounds/winch_x/winch - Marker #7.wav', {'max': 1.6})],
    'gate_end': [('dl2/iron-door/iron_door.ogg', {})],
    'lever': [(K + 'metalLatch.ogg', {}), (H + 'switch_02.ogg', {})],
    'unlock': [(H + 'key_open_01.ogg', {}), (H + 'key_open_02.ogg', {})],
    'crumble': [('dl2/cave-in/cave_in_-_starninjas.ogg', {'max': 2.6})],
    'splash': [(H + 'splash_01.ogg', {}), (H + 'splash_02.ogg', {})],
    'magic': [('dl2/magic-spell-sfx/magical_3.ogg', {})],
    'summon': [(DARK + 'fout-01.flac', {'max': 2.0})],
    # the bag
    'pickup': [(G + 'item_misc_01.ogg', {}), (G + 'item_misc_02.ogg', {})],
    'pickup_gear': [(R + 'inventory/metal-small1.wav', {}), (R + 'inventory/metal-small3.wav', {}), (R + 'inventory/armor-light.wav', {})],
    'coin': [(G + f'item_coins_0{i}.ogg', {'max': 0.6}) for i in (1, 2, 3)],
    'uncork': [(DRINK + 'bottle-open-03.flac', {})],
    'swallow': [(DRINK + 'swallow-01.flac', {}), (DRINK + 'swallow-04.flac', {})],
    'eat': [(T + f'apple-cut-0{i}.wav', {}) for i in (1, 2, 3)],
    'equip': [(R + 'inventory/armor-light.wav', {}), (R + 'inventory/chainmail2.wav', {}), (R + 'inventory/cloth-heavy.wav', {})],
    'equip_weapon': [(R + f'battle/sword-unsheathe{n}.wav', {}) for n in ('', '2', '4')],
    # menus
    'open_bag': [(K + 'handleSmallLeather.ogg', {}), (K + 'handleSmallLeather2.ogg', {})],
    'open_page': [(K + 'bookFlip3.ogg', {}), (K + 'bookOpen.ogg', {})],
    'open_map': [(H + 'paper_02.ogg', {}), (H + 'paper_04.ogg', {})],
    'close': [(K + 'bookClose.ogg', {'db': -6})],
    'tick': [(UI + 'click_003.ogg', {})],
    # big moments
    'levelup': [(M + '04_magic_spells/Healing Spell Impact 11_s08.wav', {'max': 2.4})],
    'bell': [(H + 'bell_01.ogg', {})],
    'gong': [(H + 'gong_02.ogg', {})],
    'lose': [(DARK + 'fout-02.flac', {})],
    'win': [(M + '04_magic_spells/Healing Spell Impact 1_s08.wav', {})],
    # ambience
    'drip': [(T + f'water-drop-0{i}.wav', {}) for i in (1, 2, 3)],
    'rumble': [(M + '03_explosions_destruction/low_frequency_explosion_000_48kHz_16bit_2s_84586419_s04.wav', {'lp': 400})],
    'amb_dungeon': [('dl2/loopable-dungeon-ambience/dungeon_ambient_1.ogg', {'s': 4, 'e': 44, 'loop': 3})],
    'amb_drips': [('dl2/dripping-water-loop/atmosbasement.mp3_.flac', {'s': 1.2, 'e': 19.5, 'loop': 1.5})],
    'amb_fire': [('dl2/fire-crackling/fire-1.wav', {'s': 0.1, 'e': 2.8, 'loop': 0.6})],
    # monsters: spot (it notices you), hurt, die, attack, shoot and move
    'rat_spot': [(RAT + 'Attack.ogg', {})], 'rat_hurt': [(RAT + 'Pain.ogg', {})], 'rat_die': [(RAT + 'Death.ogg', {})],
    'rat_attack': [(RAT + 'Attack.ogg', {'rate': 0.9})],
    'slime_spot': [(R + 'NPC/slime/slime6.wav', {}), (R + 'NPC/slime/slime8.wav', {})],
    'slime_hurt': [(R + f'NPC/slime/slime{i}.wav', {}) for i in (1, 4, 5)],
    'slime_attack': [(G + 'creature_slime_01.ogg', {}), (G + 'creature_slime_03.ogg', {})],
    'slime_die': [(G + 'creature_slime_04.ogg', {}), (R + 'NPC/slime/slime9.wav', {'rate': 0.8})],
    'slime_move': [('dl2/slime-jump-effect/slime_jump.wav', {})],
    'orc_spot': [(R + 'NPC/ogre/ogre2.wav', {}), (R + 'NPC/ogre/ogre4.wav', {})],
    'orc_hurt': [(R + 'NPC/ogre/ogre1.wav', {}), (R + 'NPC/ogre/ogre5.wav', {})],
    'orc_attack': [(C + 'troll_03.ogg', {}), (C + 'grunt_04.ogg', {})],
    'orc_die': [(C + 'troll_01.ogg', {}), (C + 'grunt_02.ogg', {})],
    'skeleton_spot': [('dl2/skeletonsfxshortpack/skeleton2sfx_0.wav', {'max': 1.5})],
    'skeleton_hurt': [(BONES + f'{i}.ogg', {}) for i in (0, 2, 6, 8)],
    'skeleton_die': [('dl2/skeletonsfxshortpack/skeleton1sfx_0.wav', {'max': 1.8})],
    'skeleton_move': [(BONES + f'{i}.ogg', {'db': -4}) for i in (3, 5, 9)],
    'spider_spot': [('dl2/insect-or-alien-scream-short/insectoralienshort_0.flac', {})],
    'spider_hurt': [(C + 'bug_02.ogg', {}), (C + 'bug_03.ogg', {})],
    'spider_attack': [(R + f'NPC/beetle/bite-small{n}.wav', {}) for n in ('', '2', '3')],
    'spider_die': [(C + 'bug_04.ogg', {}), (C + 'alien_06.ogg', {'rate': 0.8})],
    'golem_spot': [(R + 'NPC/giant/giant2.wav', {}), (R + 'NPC/giant/giant5.wav', {})],
    'golem_hurt': [(R + 'NPC/giant/giant3.wav', {}), (G + 'stones_04.ogg', {})],
    'golem_attack': [(R + 'NPC/giant/giant4.wav', {}), (R + 'NPC/giant/giant1.wav', {})],
    'golem_die': [('dl2/cave-in/cave_in_-_starninjas.ogg', {'max': 1.8}), (G + 'stones_03.ogg', {})],
    'golem_move': [(K + f'footstep0{i}.ogg', {'rate': 0.55, 'lp': 1500}) for i in (2, 4, 9)],
    'mimic_spot': [(H + 'wooded_box_open.ogg', {})],
    'mimic_hurt': [(K + 'creak3.ogg', {}), (R + 'inventory/wood-small.wav', {})],
    'mimic_attack': [(C + 'eat_02.ogg', {}), (C + 'eat_04.ogg', {})],
    'mimic_die': [(G + 'item_wood_01.ogg', {}), (R + 'inventory/coin2.wav', {})],
    'drake_spot': [(G + 'creature_roar_03.ogg', {}), (C + 'roar_02.ogg', {})],
    'drake_hurt': [(G + 'creature_roar_01.ogg', {}), (C + 'monster_03.ogg', {})],
    'drake_attack': [(C + 'monster_06.ogg', {}), (C + 'roar_01.ogg', {})],
    'drake_shoot': [(C + 'spit_02.ogg', {}), (C + 'spit_01.ogg', {})],
    'drake_die': [(G + 'creature_roar_02.ogg', {'rate': 0.85})],
    'imp_spot': [(TINY, {'ev': i}) for i in (8, 9, 10)],
    'imp_hurt': [(TINY, {'ev': i}) for i in (6, 7)],
    'imp_attack': [(TINY, {'ev': i}) for i in (2, 11)],
    'imp_die': [(TINY, {'ev': 12, 'rate': 0.85})],
    'imp_move': [('dl2/dragon-flap-0/dragonflap.wav', {'rate': 1.7, 'max': 0.6, 'db': -6})],
    'vampire_spot': [('dl2/evil-laugh/laugh-evil-1.ogg', {})],
    'vampire_hurt': [(R + 'NPC/shade/shade3.wav', {}), (R + 'NPC/shade/shade4.wav', {})],
    'vampire_attack': [(R + 'NPC/shade/shade1.wav', {}), (R + 'NPC/shade/shade6.wav', {})],
    'vampire_shoot': [(DARK + 'fout-02.flac', {'max': 1.0})],
    'vampire_die': [(MOAN + 'qubodup-GhostMoan05.wav', {})],
}


def load(p):
    raw = subprocess.run(['ffmpeg', '-v', 'quiet', '-i', p, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True).stdout
    if not raw: raise SystemExit(f'could not read {p}')
    return np.frombuffer(raw, np.float32).copy()


def env(x, fr=256):
    if len(x) < fr: x = np.pad(x, (0, fr - len(x)))
    n = len(x) // fr
    return np.sqrt((x[:n * fr].reshape(n, fr) ** 2).mean(1) + 1e-12)


def events(x, thr=0.12, gap=0.12, pad=0.03):
    """Separate sounds in a file: runs above 12% of the loudest frame, split by at least `gap` seconds of quiet."""
    fr = 256; e = env(x, fr); pk = e.max(); on = e > pk * thr; out = []; s = None; q = 0; g = int(gap * SR / fr)
    for i, v in enumerate(on):
        if v:
            if s is None: s = i
            q = 0; last = i
        elif s is not None:
            q += 1
            if q > g: out.append((s, last)); s = None
    if s is not None: out.append((s, last))
    return [(max(0, int((a * fr / SR - pad) * SR)), min(len(x), int(((b + 1) * fr / SR + pad * 3) * SR))) for a, b in out]


def trim(x, thr=0.02):
    """Cut leading and trailing quiet (below 2% of the peak), keeping a few ms before the attack."""
    e = env(x, 128); idx = np.nonzero(e > e.max() * thr)[0]
    if not len(idx): return x
    a = max(0, idx[0] * 128 - int(0.004 * SR)); b = min(len(x), (idx[-1] + 1) * 128 + int(0.02 * SR))
    return x[a:b]


def filt(x, hp=None, lp=None):
    if not hp and not lp: return x
    af = ','.join(([f'highpass=f={hp}'] if hp else []) + ([f'lowpass=f={lp}'] if lp else []))
    with tempfile.TemporaryDirectory() as d:
        i, o = os.path.join(d, 'i.f32'), os.path.join(d, 'o.f32'); x.astype(np.float32).tofile(i)
        subprocess.run(['ffmpeg', '-v', 'quiet', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', i, '-af', af, '-f', 'f32le', o], check=True)
        return np.fromfile(o, np.float32)


def fade(x, n_in, n_out):
    x = x.copy()
    if n_in: x[:n_in] *= np.linspace(0, 1, n_in)
    if n_out: x[-n_out:] *= np.linspace(1, 0, n_out) ** 2
    return x


def make(src, o, root):
    x = load(os.path.join(root, src))
    if 'ev' in o: a, b = events(x)[o['ev']]; x = x[a:b]
    if 's' in o or 'e' in o: x = x[int(o.get('s', 0) * SR):int(o['e'] * SR) if 'e' in o else None]
    if 'rate' in o:   # resample: lower rate is lower and slower, like a bigger creature
        n = int(len(x) / o['rate']); x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    x = filt(x, o.get('hp', 60), o.get('lp'))   # always trim sub-bass rumble that phones cannot play anyway
    if 'loop' not in o:
        x = trim(x)
        if 'max' in o and len(x) > o['max'] * SR: x = fade(x[:int(o['max'] * SR)], 0, int(0.25 * o['max'] * SR))
        x = fade(x, int(0.002 * SR), int(min(0.03, len(x) / SR / 4) * SR))
        target = 10 ** (-12 / 20)
    else:   # cross-fade the tail into the head so the loop has no seam
        n = int(o['loop'] * SR); head, body, tail = x[:n], x[n:-n], x[-n:]
        k = np.linspace(0, 1, n); x = np.concatenate([body, tail * np.cos(k * np.pi / 2) + head * np.sin(k * np.pi / 2)])
        target = 10 ** (-18 / 20)
    loud = env(x, int(0.05 * SR)).max()
    x = x * (target / loud) * 10 ** (o.get('db', 0) / 20)
    pk = np.abs(x).max()
    if pk > 0.89: x *= 0.89 / pk
    return x.astype(np.float32)


def encode(x, path, loop=False):
    with tempfile.TemporaryDirectory() as d:
        i = os.path.join(d, 'i.f32'); x.tofile(i)
        subprocess.run(['ffmpeg', '-v', 'quiet', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', i,
                        '-c:a', 'libmp3lame', '-b:a', '64k' if loop else '80k', path], check=True)


if __name__ == '__main__':
    root = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(OUT):
        if f.endswith('.mp3'): os.remove(os.path.join(OUT, f))
    index = {}
    for name, items in SPEC.items():
        for k, (src, o) in enumerate(items):
            x = make(src, o, root)
            if len(x) < 0.05 * SR: print(f'warning: {name} {k + 1} is only {len(x) / SR * 1000:.0f} ms long')
            encode(x, os.path.join(OUT, f'{name}_{k + 1}.mp3' if len(items) > 1 else f'{name}.mp3'), 'loop' in o)
        index[name] = len(items)
    json.dump(index, open(os.path.join(OUT, 'index.json'), 'w'), separators=(',', ':'))
    size = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT))
    print(f'{sum(index.values())} clips for {len(index)} sounds, {size / 1024:.0f} KB')
