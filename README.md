# Virtua Cop 3 Recompiled

<a href="https://recomplauncher.com/game/vcop3-recomp"><picture><source media="(prefers-color-scheme: dark)" srcset="https://recomplauncher.com/assets/press/launcher/badge-light.svg"><img alt="Get it on RecompLauncher" src="https://recomplauncher.com/assets/press/launcher/badge-dark.svg" height="48"></picture></a>

A static recompilation of **Virtua Cop 3** (Sega Chihiro arcade, 2003) to native x86-64 code,
with a small runtime that stands in for the Chihiro hardware: the Xbox kernel, the NV2A GPU
(rendered with OpenGL 4.5 or Vulkan 1.3), the APU, the JVS I/O board and the media board.

**No game data is included.** Use a dump of the game you legally own:

| File | What it is | SHA-1 checked |
|---|---|---|
| `vcop3.zip` (containing `317-0354-com.data`) | the security PIC data | `9f0f4bf6b15f3b6eeea81eaa27b3d25bd94110da` (`317-0354-com.data`) |
| `gdx-0003b.chd` | the GD-ROM | `4268aadb83c880d4f3dab1d43ddd0a3a2f8befa2` (CHD data hash) |

The installer checks both, builds the game and unpacks it, then checks the game executable
(`vc3.xbe`, SHA-1 `e22c2b0ecf091a2388d9e3ca7eb9e07ce54d4727`) against the one this code was
recompiled from.

## System requirements

| | Minimum | Recommended |
|---|---|---|
| **OS** | Windows 10 version 1803 (64-bit), or Linux x86-64 with glibc 2.35+ (e.g. Ubuntu 22.04, SteamOS 3) | Windows 10/11 64-bit, or a current Linux distribution |
| **CPU** | x86-64 with SSE4.2 (Intel Core 2009+, AMD FX / Ryzen), 4 threads | 4 cores / 8 threads or better |
| **GPU** | OpenGL 4.5 (e.g. NVIDIA GTX 600, AMD HD 7000, Intel HD 500 series or newer) | Vulkan 1.3 (e.g. NVIDIA GTX 900, AMD RX 400, Intel UHD 600 series or newer) |
| **RAM** | 4 GB | 8 GB |
| **Disk** | about 600 MB free, on any drive (exFAT / FAT32 USB drives and SD cards work too) | an SSD |

- The Steam Deck runs it at full speed, on SteamOS and on Windows (also on a TV).
- Higher **Resolution** settings (up to 8x) and **SMAA** need a faster graphics card; on older cards keep
  *Match display* (or 1x-2x) and SMAA off. Older cards whose drivers lack Vulkan 1.3 use OpenGL
  automatically; some (e.g. older AMD Radeons on Windows) may not reach a steady 60 fps.
- Input: mouse, keyboard and gamepads (also gyro aiming on pads with motion sensors); lightguns that act
  as a mouse (e.g. Sinden, GUN4IR) or a joystick, and Wiimotes (with a sensor bar), can aim for each player
  separately.
- Netplay (experimental): both PCs need to run the game well on their own; the slower one sets the pace.

## Playing a release build

1. Download the AppImage (Linux) or the Windows build from the Releases page.
2. Start it. The launcher opens on **Game files**: pick your `vcop3.zip` and `gdx-0003b.chd`
   with Browse (files in the program's own folder are filled in for you) and choose where to install.
3. Press **INSTALL**. When it's done the launcher shows **Graphics** so you can set things up
   (renderer, window, controls, ...); then press **PLAY**. From then on the button is just **PLAY**.

By default the game, its settings and the log live in the per-user data folder (Linux:
`~/.local/share/vcop3-recomp/vcop3-recomp/`, Windows: `%APPDATA%\vcop3-recomp\vcop3-recomp\`).
Choose another **Install to** folder and everything goes there instead (the game files, saves and
shader caches in `work`, plus `settings.ini` and `vc3.log`): it's portable. Install into the
program's own folder and that folder can be moved or copied as a whole; for a folder elsewhere, a
one-line `location.txt` in the per-user folder points the program to it.
Command-line options and environment variables: [docs/OPTIONS.md](docs/OPTIONS.md).

### Launcher

- **Graphics**: renderer (OpenGL / Vulkan), 3D resolution (Match display or 1x-8x), aspect
  ratio (4:3, 16:9, 16:10, 21:9) with aiming / shooting across the whole picture and the HUD at the
  screen edges (or kept in the 4:3 middle), anisotropic filtering, SMAA, the haze / blur effect, arcade scene timing (some scenes
  run at the arcade's frame rate so their timing matches, arcade accurate; off by default), shader cache (on, or off to keep nothing on disk at the cost of stutter).
- **Display**: display mode (fullscreen / windowed), window size, crosshair (both players, one of them or off; style: standard,
  the game's own cursor or a custom image per player; size, colours), Sinden lightgun border, vsync.
- **Sound**: sound on / off, master volume, music volume and sound effects volume (effects include the
  voices).
- **Game**: free play, a difficulty preset (Very easy to Impossible, or Custom), the test menu's game settings (enemy reaction time = DIFFICULTY, lives, enemy size = COLLISION, aim forgiveness = GUN LOOSENESS, attract
  mode sound; they apply while playing and leave the test menu's own settings alone), cheats (infinite ammo / lives / E.S. slow motion, start at the final stage, turbo
  fire, fast-forward while a key is held (Tab by default), a starting weapon or all of them), update check,
  launcher at start (show or skip; also in the pause menu), language (English, Deutsch, Français, Español,
  Italiano, 日本語, 한국어, Русский, 简体中文, or System: the language your system is set to; for the launcher, the pause menu and,
  with the language's translation pack from Game files, the game's subtitles and instructional images; Japanese plays the
  game's own Japanese version).
- **Weapon cheat**: with one weapon chosen, every player starts each mission with it (the handgun is the
  second weapon; Change weapon switches) and gets it back whenever only the handgun is left. If you pick up
  a different weapon in the game, Change weapon replaces it with your cheat weapon, full. With *All
  weapons*, Change weapon steps through every weapon.
- **Controls**: per player, the aim device (system mouse, a gamepad stick, keyboard / buttons, one
  specific mouse or lightgun read on its own, a Wiimote's IR pointer, a light gun in joystick mode: its buttons
  are the gun's buttons) and the inputs for trigger,
  reload, pedal, change weapon, start, coin and aim up / down / left / right (arrow keys and D-pad
  by default; they also work alongside a gamepad stick); test / service; gamepad stick mode (relative, or
  absolute: the stick's position is the aim, for light guns that act as a gamepad or a thumbstick), gyro aim
  (DualSense, DualShock 4, Switch Pro / Joy-Con, Steam Deck: turning the pad moves the crosshair), its speed and a
  Recenter button (right stick click by default), aim speed, stick dead zone and
  response, mouse sensitivity; rumble; DualSense adaptive triggers (each weapon
  feels different); controller API; aim calibration screen at game start (off by default; the result is saved, with a reset button per player); recoil /
  force feedback (Auto by default: outputs for MAMEHooker, QMamehook and similar tools, as MAME sends them, game name
  `vcop3`, and RS3 Reaper light guns picked as an aiming device driven directly -- recoil, ammo LEDs, slide and rumble, no other program needed --
  except a gun such a tool already drives; or MAME outputs only, RS3 Reaper only, Off; see [docs/OPTIONS.md](docs/OPTIONS.md)). On Linux,
  separate mice, lightguns and Wiimotes are read from `/dev/input` (be in the `input` group); on
  Windows mice and lightguns through Raw Input and Wiimotes over HID (experimental on Windows; pair
  them with Windows over Bluetooth first). A Wiimote's Nunchuk works too (experimental): Z is the pedal (E.S. slow motion) and C
  changes weapon by default; its buttons and stick can be set like the Wiimote's (Set, then press them). Windows moves its cursor with every mouse, so there give each player their own
  device rather than pairing one with "System mouse".
- **Netplay** (experimental): two-player over a home network or the internet. One player hosts (over the internet, with the
  UDP port forwarded to the host PC on its router), the other joins with the host's address; Windows and Linux
  play together. In the lobby the host picks who is player 1, the input mode (Fair Input Delay: both players' shots a
  few frames late alike, the input delay automatic from the connection or 1-10 frames; Host Input Authority: no delay
  for the host, the other player's shots a round trip late), Synced pause (on: either player's pause menu freezes
  both games; off: it opens over the running game) and the game settings for both (difficulty, cheats; the
  lobby keeps its own, apart from playing alone; the Japanese version only when both players chose Japanese, else the export version, each player with their own language pack). Both PCs run the whole game in step, so the slower one sets the pace: netplay needs more from a
  PC than playing alone. On-screen keyboards for the name, address and port work with a controller (Steam Deck).
- **Game files**: install as above.
- **Updates**: when the launcher starts it checks GitHub for a newer version (Game > Updates >
  Check for updates, on by default). If there is one, its changes are shown and you choose whether
  to update: only the program file is downloaded (its SHA-256 checked against the release) and
  replaced, then it restarts -- the installed game, settings and saves stay.

Default controls (player 1): mouse aims, left button fires, right button reloads, middle button
or `E` changes weapon, Space is the pedal (E.S. slow motion), `1` starts, `5` inserts a coin
(player 2: `2` and `6`); F2 / F3 test / service; F11 or Alt+Enter toggles fullscreen.
**Esc** (or the gamepad's guide button) opens the pause menu: the game stands still; Resume, Options
in pages like the launcher's tabs (Graphics: HUD in widescreen, haze effect, arcade scene timing; Display: display mode, VSync, crosshair,
its style, size and colours; Sound: volumes; Controls: off-screen reload, and per player gamepad stick and gyro aim,
mouse sensitivity, rumble, adaptive triggers), and launcher at start -- changed live and saved),
Exit to launcher and Exit to desktop. The key / button can be changed in Controls -> Cabinet -> Pause menu.
Controls -> Cabinet -> Exit game sets a key / button that closes the game at once, without a menu (none by
default; handy with frontends).
TEST (F2) during play restarts into the game's test menu, as on the cabinet (SERVICE moves, TEST
selects; EXIT restarts the game). Its settings (difficulty, lives, gun adjustment, bookkeeping) are
kept like the cabinet's battery-backed memory, in `work/hdd` of the install folder.
Gamepads: right trigger fires, left trigger reloads, A pedal, X change weapon, Start, Back coin.

## Building from source

Requirements: CMake 3.24+, Ninja, a C++20 compiler, SDL3, libepoxy (EGL + OpenGL 4.5). For the
Vulkan renderer (optional): Vulkan headers and loader, and shaderc. Other libraries (Zydis, Dear
ImGui, miniz, libchdr, volk, stb_image, SMAA) are fetched by CMake.

The recompiled game code is generated from your own `vc3.xbe`, so the build has three steps:

```sh
# 1. Build the recompiler and a first runtime (without game code), and install your game files
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
build/runtime/vc3 --install /path/to/vcop3.zip /path/to/gdx-0003b.chd

# 2. Recompile the game executable to C++
build/recompiler/vc3recomp work/fs/vc3.xbe generated \
    --entries-file config/vc3_entries.txt --hooks-file config/vc3_hooks.txt

# 3. Build the runtime with the game code, and play
cmake -S . -B build
cmake --build build
build/runtime/vc3
```

`tools/appimage/build.sh` builds the Linux AppImage inside an Ubuntu 22.04 container, and
`tools/windows/build.sh` cross-compiles the Windows `.exe` with MinGW-w64 (both need Docker and
step 2 done).

The Windows build renders with Vulkan by default (any current NVIDIA, AMD or Intel driver) or
OpenGL 4.5, and needs Windows 10 version 1803 or newer.

## Credits

* **Special thanks to [hotd3-recomp](https://github.com/Kerubu/hotd3-recomp)**: the inspiration behind many features; netplay and the deterministic mode it runs on are adapted from its code
* **Claude (Anthropic)**: the recompiler, the runtime and most of the code
* **Players who report issues and test builds**: thank you
* **Sega**: the original game. Please support official releases.
* **Libraries**: SDL3, libepoxy, shaderc, Zydis, Dear ImGui, miniz, libchdr, volk, stb_image and SMAA
* **Fonts**: Russo One (Jovanny Lemonad; SIL Open Font License 1.1) for translated display words; Noto Sans CJK JP (Google / Adobe; SIL Open Font License 1.1, [third_party/fonts/OFL.txt](third_party/fonts/OFL.txt)), cut down to the Japanese, Korean and Russian menus' characters; Noto Sans CJK SC (same licence), cut down to the Chinese menus' characters; Noto Sans (same licence) with the Korean and Chinese translations' characters from Noto Sans CJK KR / SC, for translated game texts

## License

[PolyForm Noncommercial 1.0.0](LICENSE): fork it, mod it, share it, build on it -- freely, for any
non-commercial purpose. Selling it, or using it to make money, is not allowed: Virtua Cop 3 belongs
to Sega, and this project isn't something to profit from. When you pass it on, include the licence
(or its link) and the `Required Notice` line at the top of it.

That covers this project's source only. Virtua Cop 3 itself belongs to Sega (you supply your own
dump; nothing of the game is in this repository), and the third-party libraries below keep their
own licences (all permissive: MIT, BSD, zlib, Apache 2.0, public domain).

## Third-party code

Fetched at build time: Zydis, Dear ImGui, miniz, libchdr, volk (MIT: Vulkan loaded at runtime),
stb_image (Sean Barrett, public domain: custom crosshair images), and SMAA (Jorge Jimenez et al., MIT licence: the reference shader and its
lookup tables).
In the repository: `third_party/fonts/NotoSansJP-subset.ttf`, a subset of Noto Sans CJK JP (SIL Open Font License 1.1,
`third_party/fonts/OFL.txt`) for the Japanese, Korean and Russian menus, and `third_party/fonts/NotoSansSC-subset.ttf`
(Noto Sans CJK SC, same licence) for the Chinese menus, both made by `tools/jp_font_gen.py`;
`third_party/fonts/NotoSans-subtitles*.ttf`, subsets of Noto Sans Bold / Regular with the Hangul
and Chinese characters translations use from Noto Sans CJK KR / SC (same licence) merged in, for translated game texts, made by `tools/subtitle_font_gen.py`.
`third_party/fonts/RussoOne-Regular.ttf`: Russo One by Jovanny Lemonad (SIL Open Font License 1.1,
`third_party/fonts/OFL-RussoOne.txt`; unmodified, Reserved Font Name "Russo"), for the translated display words
(OPERATION, GAME OVER, ...) in Latin and Cyrillic letters.

Virtua Cop 3 is a trademark of Sega. This project contains no Sega code or data; it only works
with a dump you supply.
