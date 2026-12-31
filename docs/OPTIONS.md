# Command-line options and environment variables

## Command line

```
vc3 [options]
```

| Option | Effect |
|---|---|
| `--install <vcop3.zip> <gdx-0003b.chd>` | Install the game from your own files and exit (no window). The first file can also be the loose `317-0354-com.data`. Both are checked by SHA-1. |
| `--prepare --pic=<vcop3.zip> --chd=<gdx-0003b.chd>` | The same install as RecompLauncher's setup step: prints `progress <0-1> <text>` lines, and `wrong-input <pic or game> <reason>` for a wrong file. If the game is already installed it only prints `progress 1 Already built` (the files can then be left out). |
| `--launcher` | Always open the launcher, even if it was set to be skipped. |
| `--no-launcher` | Start the game straight away (the launcher still opens if the game isn't installed). |
| `--no-settings` | Ignore `settings.ini` and use the defaults (environment variables still apply). |
| `--headless` | Run without a window, audio or input (testing). |

In the game: **F11** or **Alt+Enter** toggles fullscreen.

## Settings as environment variables

Every launcher setting can also be given as an environment variable. One that is set wins over
`settings.ini`, and the launcher shows it locked. Example:

```sh
VC3_RENDERER=vulkan VC3_RES_SCALE=3 VC3_WIDESCREEN=16:9 ./vc3
```

| Variable | Setting | Values |
|---|---|---|
| `VC3_RENDERER` | Renderer | `opengl`, `vulkan` |
| `VC3_RES_SCALE` | Resolution | `auto` (match display), `1`, `2`, `3`, `4`, `6`, `8` (times 640x480) |
| `VC3_WIDESCREEN` | Aspect ratio | `auto` (match display), `0` (4:3), `16:9`, `16:10`, `21:9` |
| `VC3_WIDE_HUD` | HUD in widescreen | `1` at the screen edges, `0` in place |
| `VC3_HAZE` | Haze / blur effect (section 2 of the normal and hard missions; on = arcade accurate) | `0` off (default), `1` on |
| `VC3_ANISOTROPIC` | Anisotropic filtering | `1` (off), `2`, `4`, `8`, `16` |
| `VC3_SMAA` | Anti-aliasing (SMAA) | `off`, `low`, `medium`, `high`, `ultra` |
| `VC3_SHADER_CACHE` | Shader cache | `1` on (default): shaders are kept in `work/shadercache` (about 50 MB; it doesn't grow: older cache versions, a graphics driver's copy unused for 30 days and duplicate entries are removed at startup) and built at startup; `0` off: nothing is kept or precompiled, every shader builds when first needed -- **the game stutters** whenever something new appears, every run. Off also sets `MESA_SHADER_CACHE_DISABLE=true` and `__GL_SHADER_DISK_CACHE=0` (unless already set) so Mesa and NVIDIA drivers keep no cache either; the AMD Windows driver's cache can only be limited or cleared in AMD Software |
| `VC3_FULLSCREEN` | Display mode | `1` fullscreen (default), `0` windowed |
| `VC3_WINDOW_SIZE` | Window size (windowed) | e.g. `1280x720` (default), `640x480`, `1920x1080` -- scaled down if larger than the screen; `auto`: the aspect ratio, most of the screen |
| `VC3_CROSSHAIR_IMAGE_P1`, `VC3_CROSSHAIR_IMAGE_P2` | Crosshair image P1 / P2 | path of an image file (PNG, BMP, TGA, JPG, GIF); used with the Custom style (empty: the built-in crosshair). Larger than the crosshair size, it is scaled down to fit; transparent parts stay see-through |
| `VC3_CROSSHAIR` | Crosshair | `on` (both players), `p1`, `p2` (that player only), `off` |
| `VC3_CROSSHAIR_STYLE` | Crosshair style | `standard` (default), `game` (the game's own cursor rings from its menus; P1 cyan, P2 red), `custom` (the images below; unset with images set = `custom`) |
| `VC3_CROSSHAIR_SIZE` | Crosshair size | `0.5` - `3` (1 = 5% of the screen height) |
| `VC3_CROSSHAIR_COLOR_P1`, `VC3_CROSSHAIR_COLOR_P2` | P1 / P2 crosshair color (Standard style) | a hex colour `rrggbb`, e.g. `ff2828` (red, P1 default), `288cff` (blue, P2 default) |
| `VC3_SINDEN_BORDER` | Sinden lightgun border | `0` off, or its thickness in percent of the screen height (`1` - `7`) |
| `VC3_GAMMA` | Gamma (mid-tones; black and white stay) | `0.8` ... `1` (original) ... `1.6` |
| `VC3_CONTRAST` | Contrast | `0.8` ... `1` (original) ... `1.3` |
| `VC3_BRIGHTNESS` | Brightness (added evenly) | `-0.1` ... `0` (original) ... `0.2` |
| `VC3_VSYNC` | Vertical sync | `1`, `0` |
| `VC3_AUDIO` | Sound | `1`, `0` |
| `VC3_VOLUME` | Master volume | `1` (100%) down to `0.1` (10%) in the launcher; any factor works (e.g. `0.25`) |
| `VC3_MUSIC_VOLUME` | Music volume (music and movie sound), times the master volume | `1` (100%) down to `0` (off) |
| `VC3_SFX_VOLUME` | Sound effects volume (effects and voices), times the master volume | `1` (100%) down to `0` (off) |
| `VC3_RUMBLE` | Rumble for both players (a pulse at each shot, a stronger one when hit; otherwise each player's own setting) | `0` off (default), `1` on |
| `VC3_ADAPTIVE_TRIGGERS` | Adaptive triggers for both players (DualSense: the fire and reload triggers resist like the weapon in hand; otherwise each player's own setting) | `0` off (default), `1` on |
| `VC3_OUTPUTS` | Recoil / force feedback (Controls tab) | `auto` (default), `mame`, `reaper`, `0` off -- see below |
| `VC3_RECOIL_MS` | Recoil pulse length: how long `P1/P2_CtmRecoil` stays on per shot (Controls tab) | milliseconds, `50` default (in steps of a game frame, 1/60 s) |
| `VC3_DAMAGE_MS` | Damage pulse length: how long `P1/P2_Damaged` stays on when hit (Controls tab) | milliseconds, `250` default |
| `VC3_CHECK_UPDATES` | Check for updates | `1`, `0` |
| `VC3_FREEPLAY` | Free play | `1`, `0` |
| `VC3_DIFFICULTY` | Difficulty (test menu GAME ASSIGNMENTS) | `menu` (the test menu selection), `0` very easy ... `2` normal ... `4` very hard |
| `VC3_LIFE` | Lives | `menu`, `1`-`9` (factory `3`) |
| `VC3_COLLISION` | Collision | `menu`, `1`-`5` (factory `3`) |
| `VC3_GUN_LOOSENESS` | Gun looseness | `menu`, `0`-`9` (factory `5`) |
| `VC3_ADVERTISE_SOUND` | Attract mode sound | `menu`, `1` on, `0` off |
| `VC3_CALIBRATION` | Aim calibration screen at game start | `0` no (launcher default), `1` yes, `menu` |
| `VC3_REGION` | Region (Japan: Japanese subtitles and screens; export: English; same voices) | `1` export (default), `0` Japan, `menu` |
| `VC3_CHEAT_AMMO` | Infinite ammo | `1`, `0` |
| `VC3_CHEAT_LIVES` | Infinite lives | `1`, `0` |
| `VC3_CHEAT_SLOWMO` | Infinite E.S. slow motion | `1`, `0` |
| `VC3_CHEAT_FINAL` | Start at the final stage | `1`, `0` |
| `VC3_CHEAT_TURBO` | Turbo fire | `0`, `1` (holding the trigger keeps firing the single-shot guns), `2` (each player's Turbo button does that; the trigger fires once per pull) |
| `VC3_CHEAT_FAST_FORWARD` | Fast-forward | `0` off, `2`, `4`, `8` (times as fast while its key is held: set next to it in the launcher, `fast_forward` in `settings.ini`, default `key:Tab`) |
| `VC3_CHEAT_WEAPON` | Weapon | `0` none, `3` G36C, `4` MP7, `5` M4, `6` M629, `10` SAM-92A, `11` LMG249, `99` all weapons |

Controls are set in the launcher's Controls tab (stored in `settings.ini`).

### Recoil / force feedback (MAMEHooker, QMamehook, RS3 Reaper)

Controls -> Recoil / force feedback (`VC3_OUTPUTS`): `auto` (default) = both below, `mame` = MAME outputs only,
`reaper` = RS3 Reaper only, `0` = off.

**RS3 Reaper**: Retro Shooter RS3 Reaper guns picked as a player's aiming device (Controls -> Player 1 / 2) are
driven (a Reaper not picked keeps its own recoil) over their own serial port (Retro Shooter's external control commands): recoil and the
side LEDs (rounds left) at each shot, the slide locked back when empty and home at a reload, rumble when hit. They are
found by their USB ids (any COM / ttyACM number) and handed back to their own control when the game closes. In
`auto` the game waits a few seconds at start and leaves alone any gun whose port another program (MAMEHooker, Hook
of the Reaper, QMamehook) already has open, so such a tool can keep driving it (e.g. player 1's Reaper by the game,
player 2's gun by MAMEHooker). Linux: be in the group of `/dev/ttyACM*` (`uucp` or `dialout`).
`VC3_TRACE_REAPER=1` logs every command sent.

**MAME outputs**: the game sends its outputs the way MAME does, under the game name `vcop3`,
so recoil guns, rumble and lamp tools can react:

- Windows: MAME's window-message protocol (the hidden `MAMEOutput` window) -- MAMEHooker and
  similar tools pick it up on their own.
- All systems: MAME's network outputs on TCP port 8000, on this PC only (127.0.0.1 / ::1) --
  for QMamehook and other tools that read MAME's `output network`. Each line ends in `\r`:
  `mame_start = vcop3`, then `name = value`, `pause = 1` / `pause = 0`, and `mame_stop = 1` at exit.

| Output | Value |
|---|---|
| `P1_CtmRecoil`, `P2_CtmRecoil` | `1` at each shot fired for the Recoil pulse length (50 ms by default), then `0` |
| `P1_Ammo`, `P2_Ammo` | rounds in the magazine |
| `P1_Clip`, `P2_Clip` | `1` rounds left, `0` empty |
| `P1_Life`, `P2_Life` | lives left (`0` when not playing) |
| `P1_Damaged`, `P2_Damaged` | `1` when hit, for the Damage pulse length (250 ms by default) |
| `P1_LmpStart`, `P2_LmpStart` | the start button lamps (blinking when the player can start) |
| `Lamp2`, `Lamp3`, `Lamp5`, `Lamp6` | the cabinet's other lamp outputs (lit normally, flashing when a player is hit) |
| `pause` | `1` while the pause menu is open |

## Other variables

| Variable | Effect |
|---|---|
| `RECOMPLAUNCHER`, `RECOMPLAUNCHER_DATA` | Set by [RecompLauncher](https://recomplauncher.com/game/vcop3-recomp) (`recomplauncher.json` in each release). Everything (`settings.ini`, `work/`, `vc3.log`) goes in `RECOMPLAUNCHER_DATA`; the launcher window is skipped once the game is installed (`--launcher` still opens it), and the program never checks for updates (RecompLauncher installs them). |
| `VC3_VK_DEVICE` | Vulkan: index of the graphics card to use (`0`, `1`, ...), when there are several. |
| `VC3_VK_VALIDATION` | Vulkan: `1` enables the validation layer (needs it installed; for reporting renderer bugs). |
| `VC3_WIDE_AIM` | `0` aims only in the 4:3 middle of a widescreen picture, as on the arcade (by default the whole picture, side areas included). |
| `VC3_TRACE_HITCH` | `1` writes every slow frame, with its cause, to `vc3.log` (for reporting stutter). |
| `VC3_GL_STATE_CACHE` | OpenGL: `0` sends every piece of drawing state again for each draw instead of only what changed (for a driver that misbehaves; slower). |
| `VC3_GL_SAMPLERS` | OpenGL: `0` writes texture filtering into each texture for every draw instead of using sampler objects (the older way; slower on some drivers). |

## Files

- `settings.ini`: in the per-user data folder (Linux: `~/.local/share/vcop3-recomp/vcop3-recomp/`).
- `vc3.log`: the log, one file with the last few runs (the newest at the end), in the data folder (the launcher's
  **Open log folder** button opens it). Attach it to bug reports: it lists the version, OS, CPU,
  graphics card and driver, display mode, settings, what the game was doing, slow frames and
  crashes. It holds no personal information: no user or computer names, no folder paths (the
  home folder shows as `~`, picked files by name only) and no clock times (lines give seconds
  since start).
- The installed game: `work/` in the data folder, or in the folder chosen in the launcher.
