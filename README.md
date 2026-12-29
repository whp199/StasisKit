# StasisKit

*An all-in-one ASCII hypersleep companion for your terminal.*

Your stasis attendant (Gemma-chan, Neon-chan, or Claude—or one you write yourself) gets you
ready for a long sleep. It runs the pod checks, sets your sleep timer, mixes the
ship's soundscape, and keeps watch while the views drift by. When the timer runs
out, the sound and the screen fade out together.

Everything is procedural: every frame is drawn live with numpy and every sound is
synthesized live. There are no samples and no loops.

The one view that uses the network is the Arcane Archive, which opens packs of real
*Magic: The Gathering* cards. While that view is open it fetches card data and art
from [Scryfall](https://scryfall.com) (only `api.scryfall.com` and `*.scryfall.io`;
at most one API request a second, and card art one image at a time) and keeps them in `~/.cache/stasiskit/scryfall/`
(card art is capped at 150 MB; card lists are refreshed after 30 days). Its requests carry only a
`StasisKit/<version>` User-Agent; nothing about you or your machine is sent. Set
`cards_online = false` in `config.toml`, or `STASISKIT_OFFLINE=1` in the environment,
to keep it offline: it then deals from its cache, or opens its own original cards.

![gallery](docs/gallery.png)

## Run it

```bash
./bin/stasiskit
```

Requirements: Python ≥ 3.11 and numpy. For sound on Linux you need one of `paplay`
(PulseAudio or PipeWire-pulse), `pw-cat`, `pacat`, `aplay`, `play` (sox),
`ffplay` or `mpv`. On Android (Termux, Android 8+), sound works out of the box
via Android's native `aaudio` library with no extra packages needed (and falls
back to `paplay` / `mpv` / etc. if available). On Windows, sound works out of
the box via Windows' built-in `winmm` library with no extra packages needed.
The first working backend is used.
PIL (Pillow) is needed for `--snapshot`, the Windows standalone window, and to
show real card art in the Arcane Archive; without it that view opens its
original cards.

### Windows (`StasisKit.exe`)

Download `StasisKit.exe` from the latest GitHub Release (or build it on Windows
with `powershell -ExecutionPolicy Bypass -File packaging\windows\build.ps1`)
and double-click it — no Python install or terminal setup needed. It opens
straight into a resizable dark window with a bundled monospace font, native
Windows audio, and full Magic card art support. Press `F11` (or `Alt+Enter`)
for fullscreen and `Ctrl +` / `Ctrl -` / `Ctrl 0` (or `Ctrl + scroll`) to zoom
cell size; pass `--console` to run inside Windows Terminal or PowerShell instead.
Because the `.exe` is unsigned, Windows SmartScreen may show a warning on first
launch (*More info → Run anyway*). Settings and state are stored in
`%APPDATA%\StasisKit\` and the card cache in `%LOCALAPPDATA%\StasisKit\cache\`.

### Android app (`StasisKit.apk`)

A regular app for phones with Android 8 or newer (64-bit), no Termux needed. Tap the
picture for the controls, swipe sideways to change the view, and swipe up or down for
another variant. The sound and the sleep timer go on with the screen off, with pause and
stop on the lock screen; when the timer runs out the app closes itself. Swiping it away
from the recent apps stops it too.

Build it on Linux with a JDK (17 or newer), the Android SDK (platform 36, build-tools
36.0.0), Python 3.13 and, for `prepare.py`, numpy and Pillow:

```bash
cd packaging/android
python3 prepare.py                # the font and the icon
./gradlew :app:assembleRelease    # app/build/outputs/apk/release/ (add -Pabi=x86_64 for an emulator)
```

The release APK is signed with the key named in `~/.config/stasiskit-android/signing.properties`
(`storeFile`, `storePassword`, `keyAlias`, `keyPassword`); without that file it is left unsigned.
Keep a backup of the key: Android installs an update over an older version only if both are signed
with the same one. It runs the same Python code as everywhere else, through
[Chaquopy](https://chaquo.com/chaquopy/); `tests/android_check.py` checks the Android half on a desktop.

To put it on your PATH:

```bash
ln -s ~/bin/StasisKit/bin/stasiskit ~/bin/stasiskit
```

Some useful starts:

```bash
stasiskit -t 45m                 # sleep timer: fade out over the last few minutes of 45
stasiskit -c claude -s abyss     # Claude as your companion, start at the jellyfish
stasiskit --screensaver          # no HUD or chatter, cycles views, any key exits
stasiskit --mode blocks          # hi-res half-block pixels instead of ASCII glyphs
stasiskit --list                 # views, variants, companions, sound layers
stasiskit --export-audio night.wav --minutes 60   # render your saved mix to a WAV
```

**Konsole tips:** truecolor works out of the box. A font like Hack or Noto Sans
Mono covers every glyph used. A full-screen window with a smaller font (more
cells) makes the pixel views look much richer.

## Keys

| key | |
|---|---|
| `←` `→` / `1`–`9` `0` | change view (`0` is view 10) |
| `v` / `V` | next / previous variant of this view (Arcane Archive: next / previous card) |
| `o` | Arcane Archive: where the cards come from (boosters + vault, boosters, vault, crew originals) |
| `r` | ASCII ⇄ hi-res block rendering |
| `[` `]` | dim / brighten the whole screen |
| `m` | audio mixer: `↑↓` select, `←→` level, `enter` cycle variant, `0` mute layer |
| `-` `+` / `M` | master volume / mute all |
| `t` | sleep timer: `←→` presets, `↑↓` ±1 min, `e` end action, `enter` start |
| `b` | guided breathing (in 4, hold 4, out 6, six breaths) |
| `c` / `C` | talk to your companion / switch companion |
| `s` | always show companion portrait |
| `a` | toggle auto-cycling views (default: every 7 minutes) |
| `i` | pin / hide / auto the HUD |
| `?` | help · `q` / `esc` quit |

## Views

| # | view | what it is | variants |
|---|---|---|---|
| 1 | **Forward Viewport** | 3D starfield over a drifting painted nebula, cockpit console with a sleeping-heartbeat ECG. Every few minutes the ship drifts past something in a slow true-perspective flyby: a banded gas giant or ringed giant with moons, a cratered, ocean, desert, ice or lava world, a tumbling asteroid or an asteroid field, a comet, a passing star or binary. Each is lit from one side, so most show as crescents and half-discs, and the console logs the contact (class, designation, range, closing rate, bearing). Now and then a far galaxy or planetary nebula rides the nebula's drift. Warp dream has no encounters, only a rare distant streak | cockpit · open space · warp dream |
| 2 | **Abyssal Tank** | a deep aquarium that holds the whole ocean: one large, detailed 3D jellyfish whose bell pulses with a wave of light running down its body, among smaller, dimmer ones; luminous squid that jet, glide and now and then flare when two pass close; a humpback whale passing near (far larger than the screen), at mid distance (sometimes with a calf) or far off; an anglerfish lit only by its swaying lure, a dumbo octopus, lanternfish drifting like constellations. In every variant something rare passes every few minutes. Marine snow, moving light shafts, bloom | bioluminescence · moon jellies · deep ember · firefly squid · whale song · midnight zone |
| 3 | **Reef** | a clownfish pair at home in a bubble-tip anemone. The fish are 3D point clouds with a swimming spine wave, sculling fins and full 3D turns; tentacles sway in the current and part around the fish | bubble-tip · magnificent · night reef |
| 4 | **Tideline** | the sea at night from the beach: Gerstner swells, Fresnel sky reflection, moon glitter, breakers that shoal, break, fray into lace and run up the sand, each one's crash synced to the surf sound | moon path · new moon (bioluminescent surf) · lighthouse |
| 5 | **Pool Rooms** | a slow walk through an endless, empty tiled pool complex: lap pools, diving wells, column halls, skylit atria, glass-block screens, a water curtain, a lazy river. Now and then a water-slide hall, where the walk comes to rest and looks slowly down a slide; once in a long while it takes the slide, down the tube, into the splash pool and up through the surface. Caustics, mirror-wet floors, VHS channel OSD | daylight · night swim · vapor dusk · channel surf |
| 6 | **Hydroponics Bay** | a slow night walk through an endless 3D garden under the ship's glass vault: blossom avenues, fern grottos, a bamboo walk with stone lanterns, lily ponds that mirror the moon, a bioluminescent coral garden, some fifty kinds of plants that grow, bloom and shed on a time-lapse. Every minute or two the walk pauses by the water or under a singing bird. Flocks cross the moon, a barn owl glides in, songbirds sing on perches ahead, fireflies and moths circle the lamps, and gusts cross the garden | mixed · blossom trees · fern grotto · lumen coral · lily pond · bamboo walk |
| 7 | **Arcane Archive** | real *Magic: The Gathering* cards, opened pack by pack at a lamp-lit table: a foil pouch for a booster from one of 45 notable sets, dealt with the composition of its era, or an archival box for a "vault" hand of famous cards. Its seam parts, the wrapper slides off a face-down stack, and the cards are turned up one at a time: each card's words come first, then its real art, untouched and always with its artist and Wizards' line. Each card rests a while (about seven minutes a pack), then joins a spread of miniatures; the rare comes last, in warmer light. Offline it deals from its cache, or opens the crew's fourteen original cards the same way | boosters + vault · boosters · vault · crew originals |
| 8 | **Tap Tap** | ASMR: a hand drums long glossy stiletto nails on a dark lacquered table that mirrors it; every tap is synced to a binaural tap sound and leaves a soft bloom of light | oxblood · chrome · pearl · french tip · neon |
| 9 | **Julia Drift** | one quiet equation, z → z² + c, morphing endlessly: c tours the most beautiful neighbourhoods of the Mandelbrot boundary (seahorse valley, the elephants, Douady's rabbit, dendrites, the Siegel disc, spiral galaxies) slowly enough that the picture flows. The camera frames each set, drifts, and now and then dives into the heart of a spiral. Glowing filaments with soft temporal anti-aliasing, pearl-like interiors and a carved-glass relief; in ASCII the set is drawn as lace | moonlit · ember · aurora · nebula |
| 10 | **Cathedral** | a candlelit night vigil in a raymarched Gothic church: Our Lady praying the rosary in real time, about twenty minutes from the Sign of the Cross to the closing prayer, with the day's mysteries (Joyful on the Sundays of Advent, Sorrowful on those of Lent); while she is in view, a caption follows each prayer (where there is room) and each bead clicks softly. With the Divine Mercy image and the Blessed Sacrament exposed in a monstrance, flickering candles, incense and moonlight through stained glass | sanctuary · adoration · our lady · divine mercy |
| 11 | **Rain Window** | late-night neon signs and drifting traffic bokeh seen through wet, misted glass: raindrops condense, grow, coalesce and slide down the pane, clearing trails in the fog and refracting an inverted view of the street inside each bead, with drop sounds synced to the rain ambience | midnight neon · amber cafe · harbour fog |
| 12 | **Voronoi Vines** | sitting in the garden outside the StasisArk chapel watching procedural non-overlapping Voronoi vines creep up from the mossy windowsill over morphing Gothic stained-glass lancets and a rose oculus: curled tendrils, petioles, backlit veined leaves, layered blossoms and berry buds unfurl strictly inside their own relaxed Voronoi cells while coloured glass-light spills across weathered masonry, swaying grass, a garden lantern and fireflies | crepuscule · verriere · tenseiji · serre de nuit |

## Sound

The mixer has twelve layers and they can all play at once:

* **Drone**:
  * *stasis*: slow modal pad that glides between chords.
  * *lumen*: a harmonic series where single partials bloom and fade, in the
    spirit of Keith Fullerton Whitman.
  * *abyss*: sub-bass with distant hull resonances.
  * *halo*: choir-like vowel formants.
  * *orbit*: sparse soft bells.
  * *slush*: slushwave barberpole-phaser drone with slowed tape-warbled chords and diffused echo.
  * *organ*: a quiet pipe organ improvising in the church modes, with soft flue stops and a slowly
    beating voix céleste. Every few minutes a flute plays a Gregorian chant: Salve Regina, Ave Maria,
    Adoro te devote, Tantum ergo, O salutaris, Parce Domine or Attende Domine. In the Cathedral
    view it picks chants that fit what you're looking at.
  * *mantle*: an ethereal wordless choir whose overlapping soprano lines are mapped on a
    golden-ratio diatonic grid from the stars of Our Lady of Guadalupe's mantle and the flowers on
    her tunic, over a hushed humming choral bed in a stone hall.
* **Noise**: brown, pink, white, grey (equal-loudness), deep, blue, violet.
* **Scene ambience**: follows the view you're on, and much of it answers what you see:
  * engine hum and solar wind;
  * a pool hall where water rushes as you pass a slide or a water curtain;
  * whale song, and a whale's own song while one crosses the Abyssal Tank;
  * reef bubbles;
  * night surf whose waves crash in time with the breakers you see;
  * a night garden: a small rill, far crickets, leaves that rustle as a gust crosses, and the birds you
    see calling;
  * a card table by the hearth, where you hear the pack torn open and each card slide, turn and land;
  * room tone;
  * the hush of a stone cathedral, with each rosary bead while Our Lady is in view;
  * steady rain on glass, with individual drops timed to beads sliding down the Rain Window pane;
  * a chapel garden at night: soft leaves and nocturnal air outside the StasisArk chapel, a muted distant chapel harmonic bed through the stained glass, and gentle glass-harp blooms, breeze swells and morph shimmers answered by the vines.
* **Rain, ocean, wind, stream, crickets, fire, deep sea, ship hum**: each has
  its own variants. The stream is running water built from thousands of tiny
  ringing air bubbles a second, as real water is: brook, trickle or river.
* **Nail taps**: only sounds in Tap Tap; acrylic, glass or wood.

Drones and ambience go through a 4.8-second convolution hall reverb (the organ
and mantle send it less: each has its own longer, darker cathedral tail). All synthesis
runs in its own process, so the animation never stutters the audio.

Mixer levels, presets, your companion, render mode and per-view variants are
saved to `~/.config/stasiskit/state.json`. In-app choices resume next time, but
if you edit a setting in `config.toml` afterwards, your edit wins.

## Configuration

`stasiskit --init-config` writes `~/.config/stasiskit/config.toml`. Every key is
optional:

```toml
companion = "gemma"        # "gemma", "neon", "miku", "claude", or your own
always_show_companion = false
human_name = ""            # what your companion calls you
fps = 24
render_mode = "ascii"      # or "blocks"
autocycle = true
scene_cycle_minutes = 7    # 0 = never auto-cycle
chattiness = 2             # 0 silent .. 3 chatty
timer_fade_minutes = 3
on_timer_end = "dark"      # "dark", "dim" (night-light) or "exit"
audio_backend = "auto"     # aaudio, winmm, paplay, pw-cat, pacat, aplay, sox, ffplay, mpv
cards_online = true        # Arcane Archive: fetch real Magic cards from Scryfall while that view is open
cards_source = ""          # "" = resume the last one; or "boosters + vault", "boosters", "vault", "crew originals"
# cards_user_agent = ""    # the User-Agent sent to Scryfall (default: StasisKit and its version)
```

## Make your own companion

Copy `stasiskit/companions/gemma.toml` to `~/.config/stasiskit/companions/yourname.toml`
and edit it:

* `name`, `title`, `address` (what they call you), `accent` / `accent2` colours.
* `[portrait]` is either:
  * `kind = "sprite"`: pixel-art frames, where each character is one pixel
    mapped through `palette` and `.` is transparent. Provide `idle`, `blink`,
    `talk` and optionally `happy`. During Advent (First Sunday of Advent through
    Christmas Eve), companions automatically wear a Santa hat—you can supply
    custom `advent_palette` and `advent_frames`, or set `advent_hat = false` to
    opt out.
  * `kind = "spark"`: a procedural starburst, as Claude uses (also wears a
    Santa hat during Advent unless `advent_hat = false`).
* `[lines]` holds dialogue lists for `greeting`, `idle`, `talk`, `timer_set`
  (`{duration}`), `timer_warn`, `goodnight`, `wake`, `quit`, `mixer`,
  `breathe_start`, `breathe_end`, and per-view `[lines.scene]` keys (`viewport`,
  `abyss`, `reef`, `surf`, `poolrooms`, `garden`, `cards`, `nails`, `julia`,
  `cathedral`, `rainwindow`, `voronoi`). Use `{human}` and `{name}` anywhere.

`C` cycles through every companion it finds.

## Add your own cards

Besides real Magic cards, the archive has fourteen original cards of its own: the
"crew originals" source (`o`), also opened whenever no Magic pack is available. Add
your favourites (any game) to them as `~/.config/stasiskit/cards/*.toml`; they are
never mixed into a Magic pack:

```toml
[[card]]
name = "Your Card"
cost = "2UU"            # digits = generic, W U B R G = coloured pips
color = "U"             # W U B R G, M(ulti), A(rtifact), L(and)
type = "Creature — Something"
text = "Rules text.\nSecond ability."
flavor = "Flavour text."
pt = "2/3"
rarity = "mythic"       # common / uncommon / rare / mythic (more foil shimmer)
art = "space"           # pod jelly space forest fire tower vortex island crystal pool bloom comet engine aurora
```

## Inspiration and credits

Three views were inspired by other ASCII artists' work. Each StasisKit version
is an independent implementation; no code, images or video from those projects
is included here.

* **Reef**: "Clownfish & anemone" by ASCII Lab
  ([@ascii.lab](https://www.instagram.com/ascii.lab/),
  [sapozhkov/ascii-lab-public](https://github.com/sapozhkov/ascii-lab-public)).
* **Tideline**: "NIGHT TIDE" by JIN2
  ([@jin_22ee](https://instagram.com/jin_22ee),
  [JIN2-ASCII](https://github.com/JIN2-ASCII/-JIN2-ASCII)).
* **Abyssal Tank**: "ASCII Jellyfish" by dwcminh.ascii
  ([@dwcminh.ascii](https://www.instagram.com/dwcminh.ascii/),
  [the reel](https://www.instagram.com/p/Dfv8tyuSaig/)): one large, detailed
  jellyfish among smaller ones.

The Arcane Archive's card data and images come from [Scryfall](https://scryfall.com),
which is not produced by or endorsed by Wizards of the Coast. StasisKit ships no card
text or art: they are downloaded to your own cache, and every card is shown with its
artist and copyright line, its art unaltered.
The Arcane Archive is unofficial Fan Content permitted under the Fan Content Policy.
Not approved/endorsed by Wizards. Portions of the materials used are property of
Wizards of the Coast. ©Wizards of the Coast LLC.

The Cathedral view's sources:

* **Chant**: the organ's melodies are public-domain Gregorian chant, taken from
  [GregoBase](https://gregobase.selapa.net/) transcriptions (each one's
  edition and page are cited in `stasiskit/audio/sacred.py`).
* **Mantle stars**: the *mantle* drone's star and flower coordinates are
  measured from the public-domain photograph of the 1531 tilma
  (`File:Virgen_de_guadalupe1.jpg` on Wikimedia Commons), mapped onto a
  golden-ratio diatonic grid in the spirit of Fernando Ojeda Llanes's study
  (cited in `stasiskit/audio/mantle.py`).
* **Divine Mercy image**: drawn after St. Faustina's description (Diary 47
  and 299) and Fr. Sopoćko's account of the original Vilnius painting: the
  pale ray on the viewer's right, the red ray on the left.

The **Rain Window** and **Voronoi Vines** views were authored by an instance of
Neon running inside [StasisArk](https://github.com/whp199/StasisArk) and
submitted as pull requests from inside the ark.

## For tinkerers

* `stasiskit --snapshot VIEW --mode blocks --size 160x48 --at 20 --out view.png`
  renders any view to a PNG.
* Views live in `stasiskit/scenes/`. A view subclasses `Scene` and either draws
  characters directly or returns an RGB float image that the canvas turns into
  ASCII or half-blocks. Register it in `scenes/__init__.py`.
* Sound sources live in `stasiskit/audio/sources.py`. Each one renders
  `(2, 2048)` blocks at 48 kHz.
* Tests: `python3 -I tests/fuzz.py soak` runs every view for long simulated
  stretches at extreme sizes (`soak cathedral reef` runs just those views, by
  key, title or number).
  `python3 -I tests/fuzz.py app` drives the whole app with random keys,
  resizes and timers on a fake clock. `python3 -I tests/vterm_check.py` checks
  the renderer's output frame by frame, and `encoder_check.py` that no control
  character in a cell ever reaches the terminal. `python3 -I tests/scryfall_check.py`
  checks the card archive's network layer, cache, packs and ceremony on
  synthetic cards, with the network switched off. `companion_check.py` verifies
  the built-in companions and Advent calendar Santa hats; `audio_garden_check.py`,
  `audio_cardtable_check.py`, `audio_mantle_check.py`, `audio_voronoi_check.py` and `audio_events_check.py`
  check the newer sound offline: levels against the bed, clicks, flutter, and what
  odd or excessive events do. None of them play audio, use the network or touch your config.
* `XDG_CACHE_HOME=<dir> STASISKIT_OFFLINE=1 stasiskit --snapshot cards --at 30`
  renders real cards from a cache without the network; the curated lists are
  data: `stasiskit/data/mtg_sets.toml` (sets and their booster models) and
  `mtg_vault.toml` (the vault's hands).
* `python3 -I tests/cathedral_preview.py scene --sheet --size 160x48` renders
  every Cathedral variant in both modes with timings (`--rosary 300` prays five
  minutes first) and lists each image on screen as `real`, or as `STAND-IN`
  with the reason its module failed. `subject mary|mercy|monstrance` renders
  one image straight from its module at several heights.
* The renderer only sends the cells that changed since the last frame, in
  24-bit color with synchronized output. It also repaints one row per frame so
  any terminal glitch heals itself within a couple of seconds.

## License

Copyright (C) 2026 whp199

StasisKit is free software: you can redistribute it and/or modify it under the
terms of the GNU Affero General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version. It is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See [LICENSE](LICENSE) for the full text.

The license covers StasisKit's own code and data. Card text and art that the
Arcane Archive downloads from Scryfall belong to their owners (see above) and are
not part of StasisKit.
