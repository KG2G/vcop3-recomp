// Cabinet controls as seen by the JVS I/O board, fed by io/input.cpp (configurable
// bindings) or an input script. TEST/SERVICE (F2/F3) are the filter-board buttons (base
// board PINSA bits 7/6).
#pragma once
#include <SDL3/SDL.h>

#include <cstdint>
#include <string>

namespace vc3::io {

struct GunState {
    uint16_t x = 0x8000, y = 0x8000;  // analog position, 0..0xFFFF across the screen
    bool trigger = false, offscreen = false, pedal = false, change = false, start = false;
};

// One player's controls for one frame (deterministic mode / netplay: what both PCs agree the game sees).
struct PadFrame {
    uint16_t x = 0x8000, y = 0x8000;  // raw gun position
    int16_t px = 1280, py = 960;      // aim point, quarter screen pixels (widescreen side areas included)
    uint8_t bits = 0;                 // kPad* below
    uint8_t flags = 0;                // kPadFlag* (netplay, not game input)
};
enum : uint8_t {
    kPadFlagPause = 1,    // this player has the pause menu open (both games freeze)
    kPadFlagGpuSlow = 2,  // this PC's game waited for its GPU thread lately (the modelled GPU: slower, netplay.cpp)
    kPadFlagGpuFast = 4,  // ... hardly at all (the modelled GPU may get faster)
};
enum : uint8_t { kPadTrigger = 1, kPadPedal = 2, kPadChange = 4, kPadStart = 8, kPadCoin = 16, kPadOffscreen = 32, kPadTest = 64, kPadService = 128 };

struct CabinetState {
    GunState gun[2];
    bool coin[2] = {}, test = false, service = false;
};

// Where gun 0/1 is aimed, in 640x480 screen pixels.
void aim_point(int gun, float& x, float& y);
// Where gun 0/1's shots land: the aim point moved by a saved aim calibration (hooks.cpp; the same without one).
void shot_point(int gun, float& x, float& y);
// Widescreen shooting: how far (game pixels) a gun may aim beyond each side of the 4:3 screen -- the
// widescreen side areas (0 without widescreen, or with VC3_WIDE_AIM=0). The aim point (aim_point)
// keeps the real place; the game is told about it through a hook (hooks.cpp, wide_aim).
float aim_extent();
void set_wide_aim(bool on);  // (the pause menu)
// Turbo fire cheat (VC3_CHEAT_TURBO): while the trigger is held, the game sees it pressed and
// released over and over -- for a weapon that fires once per pull (set each vblank from the game).
void set_single_shot_weapon(int p, bool single);
bool single_shot_weapon(int p);  // (the Turbo fire cheat's Turbo button)
// The weapon cheat takes the Change weapon button over (hooks.cpp): the game doesn't see it then.
void set_change_taken(int p, bool taken);
bool change_taken(int p);

// Scripted input for testing (VC3_INPUT_SCRIPT=file). Lines: "<vblank> <action> [args]"
//   coin1|coin2|start1|start2|test|service|pedal1|change1|trigger1|trigger2|offscreen1 [down|up]  (no arg = 4-frame press)
//   aim1|aim2 <x 0..1> <y 0..1>
// Event-based scripts (any line using +N / wait / repeat / until / log / shot / quit): steps run in order.
//   +N <action> [args]   N vblanks after the step before (a line without a number: at once)
//   wait COND... [timeout N]   until all conditions hold (the game's values, game_state.h: e.g. state=GameLoop,
//                        stage=1, section>=3, p1=8; also vblank>=N, elapsed>=N: N vblanks since the wait / repeat began); timeout: the script fails and the game quits
//   repeat ... until COND... [timeout N]   the steps between again until the conditions hold
//   log TEXT / shot NAME (a picture for the picture checks) / quit
//   fast N (N times as fast; deterministic mode: as fast as it goes, ~2x here) / fast off. Use VC3_DETERMINISTIC=1:
//   outside it the vblanks (and so the timeouts) outrun a game that can't keep up
//   perf start [NAME] / perf stop (frame timing between the two, to the log)
//   match FILE... (fingerprints from tools/findframe.py) then wait / until picture>=N (a new picture matched one of
//   them N percent; the log keeps each one's best match and where it was)
// Called once per vblank from the video timing thread.
void script_tick(uint64_t vblank);
bool script_quit();                 // the script asked to quit (quit, or a failed wait)
bool script_shot(std::string& name);  // a picture asked for since the last call
void request_shot(const std::string& name);  // ask for a picture (the next new one, to work/checks/NAME.ppm)
void det_latch(uint64_t vblank);  // deterministic mode: the controls the game sees from this vblank on
CabinetState state();  // thread-safe snapshot (buttons: what the game is being shown)
// The game polls the controls (one I/O board message).
void begin_poll();
unsigned long long poll_count();  // polls so far (for the log)

// Live input (io/input.cpp). Aim in 640x480 screen pixels (off-screen positions allowed).
void set_player(int p, float x, float y, bool offscreen);
// A button's level now and how often it was pressed since the last call (a press already let
// go still shows for the game's next poll).
enum Button { kTrigger, kPedal, kChange, kStart, kCoin };
// press_event_ns: when the first of those presses happened, now_ns: now (SDL_GetTicksNS
// clock; 0 = unknown), for the timing in the log.
void set_button(int p, Button b, int presses, bool down, long long press_event_ns = 0, long long now_ns = 0);
std::string timing_report();  // input timing since the last call, for the log
void set_test_service(bool test, bool service);
// TEST went down within the last `seconds` (the game reboots for its test menu after TEST).
bool test_pressed_within(double seconds);
bool scripted();  // an input script is running: live input stays off

}  // namespace vc3::io
