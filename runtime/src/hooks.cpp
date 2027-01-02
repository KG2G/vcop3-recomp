// Hooks into lifted guest functions (see config/vc3_hooks.txt).
#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <cstring>
#include <mutex>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>
#include <thread>
#include <chrono>

#include "log.h"
#include "vc3/helpers.h"
#include "vc3/recomp.h"
#include "vc3/memory.h"
#include "io/outputs.h"
#include "io/reaper.h"
#include "io/input.h"
#include "kernel/ps.h"
#include "pause.h"
#include "scheduler.h"
#include "io/jvs.h"
#include "audio/apu.h"
#include "det.h"
#include "game_state.h"
#include "subtitles.h"

#include "gpu/gl_backend.h"

namespace vc3 {

namespace gpu { extern std::atomic<bool> g_fast_stop; extern std::atomic<int> g_scene_fast; }

// Free play (VC3_FREEPLAY=1). The game's credit library keeps its coin settings in a
// 32-byte block at 0x55FB18; byte 7 = 1 is free play (checked when starting and continuing;
// the cabinet's coin settings normally set it). The game copies the block to 0x3A6550,
// whose byte 7 picks "FREEPLAY" over "CREDIT(S)" on screen. Set both every vblank so a
// settings reload can't undo it. (Addresses of the vc3.xbe the code is recompiled from;
// the installer checks its SHA-1.)
// ---- Test-menu GAME ASSIGNMENTS from the launcher (VC3_DIFFICULTY, VC3_LIFE, VC3_COLLISION,
// VC3_GUN_LOOSENESS, VC3_ADVERTISE_SOUND, VC3_REGION, VC3_CALIBRATION; unset or "menu" = the test menu's own setting;
// calibration 1 = the aim calibration screen at game start (type 1; type 2 shows nothing here), launcher default 0).
// The game's live settings: 13 dwords at 0x3A64DC ("VC3X", then difficulty 0-4, life 1-9,
// advertise sound, country, language = the launcher's Region (0 Japan, 1 export: fn_00028480; picks the subtitles
// capdat_j/e, the explanation and tutorial pictures, ...), calibration, gun looseness 0-9, 3 unknown, collision 1-5, cabinet
// type, ...), read in play through fn_000282E0 (most callers use the returned pointer, so the
// launcher's values go into the block itself, every vblank, like free play). The block's real
// values -- whatever the game itself writes there (backup load, test menu, BACKUP DATA CLEAR) --
// are tracked, and put back while the game copies the block for its backup save or the test
// menu, so the launcher's choices never end up saved as the cabinet's settings. Test mode: no
// override at all.
namespace {
constexpr uint32_t kGameSettings = 0x003A64DC;
struct Assignment { const char* env; uint32_t off; int lo, hi; int want = -1; uint32_t real = 0, written = 0; bool known = false; };
Assignment g_assign[] = {{"VC3_DIFFICULTY", 0x04, 0, 4}, {"VC3_LIFE", 0x08, 1, 9}, {"VC3_ADVERTISE_SOUND", 0x0C, 0, 1},
                         {"VC3_REGION", 0x14, 0, 1}, {"VC3_CALIBRATION", 0x18, 0, 2}, {"VC3_GUN_LOOSENESS", 0x1C, 0, 9},
                         {"VC3_COLLISION", 0x2C, 1, 5}};
bool assignments_on() {
    static const bool on = [] {
        if (const char* tm = std::getenv("VC3_TEST_MODE"); tm && std::atoi(tm)) return false;
        bool any = false;
        for (Assignment& a : g_assign) {
            const char* e = std::getenv(a.env);
            if (!e || !*e || !std::strcmp(e, "menu")) continue;
            char* end;
            const long v = std::strtol(e, &end, 10);
            if (end == e || v < a.lo || v > a.hi) continue;
            a.want = int(v);
            any = true;
        }
        return any;
    }();
    return on;
}
bool settings_block_ready() { return rd<uint32_t>(kGameSettings) == 0x58334356; }  // "VC3X"
// After a restore the game copies the block right away (its save / the test menu): no override for
// a few vblanks, so one can't slip in between the restore and the copy (and end up saved).
std::mutex g_assign_m;
int g_assign_hold = 0;
void apply_assignments() {
    if (!assignments_on()) return;
    std::lock_guard lk(g_assign_m);
    if (g_assign_hold > 0) {
        --g_assign_hold;
        return;
    }
    if (!settings_block_ready()) return;
    for (Assignment& a : g_assign) {
        if (a.want < 0) continue;
        const uint32_t now = rd<uint32_t>(kGameSettings + a.off);
        if (!a.known || now != a.written) a.real = now;  // (the game wrote it: its real value)
        a.known = true;
        a.written = uint32_t(a.want);
        wr<uint32_t>(kGameSettings + a.off, a.written);
    }
}
void restore_assignments() {
    if (!assignments_on()) return;
    std::lock_guard lk(g_assign_m);
    g_assign_hold = 3;
    if (!settings_block_ready()) return;
    for (Assignment& a : g_assign)
        if (a.want >= 0 && a.known && rd<uint32_t>(kGameSettings + a.off) == a.written) {
            wr<uint32_t>(kGameSettings + a.off, a.real);
            a.written = a.real;  // (the next vblank sees no change by the game and applies again)
        }
}
}  // namespace

// ---- Cheats (VC3_CHEAT_AMMO, VC3_CHEAT_LIVES, VC3_CHEAT_WEAPON), for players in a game.
// Game data (vc3.xbe this build is recompiled from):
//   weapon block per player at 0x3DE3D8 + p * 0xD8: +0x04 flags, +0x58 weapon type,
//     +0x5A magazine, +0x5C reserve (u16, 1000 = unlimited), +0x8C/+0x8D/+0x8E the other
//     weapon (type, magazine, reserve), +0x84 special weapons held in reserve (+0x64/+0x65/
//     +0x66 type, magazine, reserve), +0x90/+0x91/+0x92 a pending pickup
//   weapon table at 0x1E61C0 + type * 16: +0 capacity, +2 starting reserve (u16), +4 fire rate
//   lives at 0x3F3F74 + p * 0xB0 (next to the player state byte, see player_in_game)
//   E.S. (slow motion, the pedal) gauge: s32 at +0x150 of the player's E.S. data, whose
//     address is at 0x3F3FEC + p * 0xB0 (full 4500; drained by fn_0009ae80 while E.S. is on)
namespace {
constexpr uint32_t kWeaponBlock = 0x003DE3D8, kWeaponStride = 0xD8, kWeaponTable = 0x001E61C0;
constexpr uint32_t kLives = 0x003F3F74, kStateStride = 0xB0, kEsPtr = 0x003F3FEC;
constexpr int8_t kHandgun = 7;

int cheat_setting(const char* env) {
    const char* e = std::getenv(env);
    return e ? std::atoi(e) : 0;
}

// ---- Aim calibration kept (setting calibration, VC3_CALIBRATION). The calibration screen at game start
// (test menu CALIBRATION; fn_00022df0: a shot near the centre is taken) copies GUN ADJUSTMENT (24 bytes per player
// at 0x3A4FA8), puts the shot's raw position in as its centre (+0x0C x, +0x0E y) and sets the player's aim from it
// (fn_0007c140(p, table), returning to 0x23028: weapon block centre +0xB8/+0xBA and slopes). The game's way moves
// only the centre -- the edge points stay, so the correction shrinks towards the edges (and the 4:3 edges no
// longer reach the widescreen sides) -- and is forgotten at the next setup. Here a calibration is saved in the
// data folder (aim_calibration.txt: the gun's raw position at the screen's centre) and applied as one constant
// offset on the gun's raw position each frame (wide_aim), the same everywhere; the aim setup itself stays
// GUN ADJUSTMENT's. The launcher's reset buttons take a player's out. Not in netplay's deterministic mode, nor
// in test mode, nor on the calibration screen itself (it measures the gun as it is).
constexpr uint32_t kGunAdjust = 0x003A4FA8;
struct AimCentre { int16_t x = 0, y = 0; bool on = false; };
AimCentre g_cal_saved[2];
bool g_cal_loaded = false;
std::string cal_file() {
    const char* e = std::getenv("VC3_HDD_DIR");
    return std::string(e && *e ? e : "work/hdd") + "/aim_calibration.txt";
}
bool cal_off() {
    static const bool test_mode = [] { const char* e = std::getenv("VC3_TEST_MODE"); return e && std::atoi(e); }();
    return det::g_on || test_mode;
}
unsigned long g_cal_vb = 0, g_cal_screen_vb = 0;  // vblanks (keep_aim_calibration); the calibration screen's last
// (Read again whenever the file changes: the launcher's reset buttons, between games in one run -- Exit to launcher.)
void cal_load() {
    static std::filesystem::file_time_type stamp{};
    static unsigned long checked = ~0ul;
    if (g_cal_loaded && checked == g_cal_vb / 30) return;  // (about twice a second)
    checked = g_cal_vb / 30;
    std::error_code ec;
    const auto t = std::filesystem::last_write_time(cal_file(), ec);
    const auto now = ec ? std::filesystem::file_time_type{} : t;
    if (g_cal_loaded && now == stamp) return;
    g_cal_loaded = true;
    stamp = now;
    g_cal_saved[0] = g_cal_saved[1] = {};
    if (std::FILE* f = std::fopen(cal_file().c_str(), "r")) {
        int p, x, y;
        while (std::fscanf(f, " p%d %d %d", &p, &x, &y) == 3)
            if (p >= 0 && p < 2) g_cal_saved[p] = {int16_t(x), int16_t(y), true};
        std::fclose(f);
        for (int q = 0; q < 2; ++q)
            if (g_cal_saved[q].on)
                std::fprintf(stderr, "[aim] player %d: saved calibration (centre %d,%d) in use\n", q + 1, g_cal_saved[q].x, g_cal_saved[q].y);
    }
}
// The slopes fn_0007bea0 gives for player p's GUN ADJUSTMENT points around centre (cx, cy).
bool cal_slopes(int p, int cx, int cy, float out[4]) {
    const uint32_t t = kGunAdjust + uint32_t(p) * 24;
    auto g = [&](uint32_t o) { return int(rd<int16_t>(t + o)); };
    const int m = g(0x02), d0 = g(0x08) - cx, d1 = g(0x10) - cx, d2 = g(0x06) - cy, d3 = g(0x16) - cy;
    if (!d0 || !d1 || !d2 || !d3) return false;
    out[0] = float(-double(320 - m) / d0);
    out[1] = float(double(320 - m) / d1);
    out[2] = float(double(240 - m) / d2);
    out[3] = float(-double(240 - m) / d3);
    return true;
}
// fn_0007c140 entry ([esp] return, +4 player, +8 table): a calibration when called by the calibration screen.
void aim_calibrated(Cpu& c) {
    if (rd<uint32_t>(c.esp) != 0x00023028u || cal_off()) return;
    const int p = int(rd<uint32_t>(c.esp + 4));
    if (p < 0 || p > 1) return;
    cal_load();
    const uint32_t t = rd<uint32_t>(c.esp + 8);
    AimCentre& sv = g_cal_saved[p];
    sv = {rd<int16_t>(t + 0x0C), rd<int16_t>(t + 0x0E), true};
    const std::string path = cal_file(), tmp = path + ".tmp";
    if (std::FILE* f = std::fopen(tmp.c_str(), "w")) {
        for (int q = 0; q < 2; ++q)
            if (g_cal_saved[q].on) std::fprintf(f, "p%d %d %d\n", q, g_cal_saved[q].x, g_cal_saved[q].y);
        std::fclose(f);
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
    }
    std::fprintf(stderr, "[aim] player %d calibrated: centre %d,%d (GUN ADJUSTMENT %d,%d), saved\n", p + 1, sv.x, sv.y,
                 rd<int16_t>(kGunAdjust + uint32_t(p) * 24 + 0x0C), rd<int16_t>(kGunAdjust + uint32_t(p) * 24 + 0x0E));
}
// The calibration screen ran lately (fn_00022df0 each of its frames): no offset then.
bool cal_screen() { return g_cal_screen_vb && g_cal_vb - g_cal_screen_vb < 4; }
int32_t g_cal_written[2][2];  // the raw position wide_aim last wrote (x, y): not offset twice in one frame
bool g_cal_wrote[2] = {};
// The offset for player p's raw reading (rx, ry), in raw units (0, 0 without a saved calibration). The calibration
// moved the centre by (sx - tx, sy - ty) raw units: that many screen pixels at the centre (GUN ADJUSTMENT's slope on
// that side); the same pixels everywhere -- converted with the slope on the reading's side (they differ left and
// right, up and down).
bool cal_offset(int p, int rx, int ry, int& dx, int& dy) {
    dx = dy = 0;
    if (cal_off() || cal_screen()) return false;
    cal_load();
    const AimCentre& sv = g_cal_saved[p];
    if (!sv.on) return false;
    const uint32_t t = kGunAdjust + uint32_t(p) * 24;
    const int tx = rd<int16_t>(t + 0x0C), ty = rd<int16_t>(t + 0x0E);
    float sl[4];  // x left, x right, y up (raw above the centre), y down
    if (!cal_slopes(p, tx, ty, sl)) return false;
    const double px = double(sv.x - tx) * (sv.x < tx ? sl[0] : sl[1]), py = double(sv.y - ty) * (sv.y > ty ? sl[2] : sl[3]);
    // The reading's aim, moved by those pixels, back to the raw position giving it (the slope on the new side).
    const double ax = double(rx - tx) * (rx < tx ? sl[0] : sl[1]) - px, ay = double(ry - ty) * (ry > ty ? sl[2] : sl[3]) - py;
    dx = rx - (tx + int(std::lround(ax / (ax < 0 ? sl[0] : sl[1]))));
    dy = ry - (ty + int(std::lround(ay / (ay > 0 ? sl[2] : sl[3]))));
    return dx || dy;
}
// ---- The XDK USB driver's TD completion (fn_001ac5a4, edx = a finished TD). For a transfer it ends early (a short
// packet, a cancel) it frees the transfer's remaining TDs, from its ED's HeadP up to the one marked last (+0x1C
// bit 1), reading each TD's NextTD before it checks that mark (and taking the ED's new HeadP from the TD after it).
// A rare crash (2026-12-15 Linux, before that Windows: "unmapped guest memory 7ffffff8") was that walk reaching a TD
// whose NextTD was 0xFFFFFFFF -- the ED's empty placeholder TD, reused with a stale "last" mark -- after the game's
// threads came back late from the start-up shader hold (the USB interrupt handled 127 ms late, then a timeout
// cancel). Here the walk is followed first: a NextTD outside RAM is pointed at the ED's tail (and that TD marked
// last), so the walk ends with the ED empty -- what the cancel wanted -- instead of crashing.
namespace {
void usb_td_walk_guard(const Cpu& c) {
    const uint32_t base = rd<uint32_t>(0x0059BBE0);  // physical -> virtual
    auto ok = [&](uint32_t virt) { return virt - base < mem::kRamSize - 0x40; };
    if (static const bool tr = std::getenv("VC3_TRACE_USB") != nullptr; tr) {  // (testing)
        static int n = 0;
        if (n++ < 20)
            std::fprintf(stderr, "[usb] %.2f s: TD done %08x (base %08x) status %08x ED %08x\n", log::uptime(), c.edx, base,
                         ok(c.edx) ? rd<uint32_t>(c.edx) : 0u, ok(c.edx) ? rd<uint32_t>(c.edx + 0x14) : 0u);
    }
    if (!base || !ok(c.edx)) return;
    const uint32_t ed = rd<uint32_t>(c.edx + 0x14);
    if (!ok(ed)) return;
    const uint32_t tail = rd<uint32_t>(ed + 4) & ~0xFu;
    static const bool off = std::getenv("VC3_USB_GUARD") && !std::strcmp(std::getenv("VC3_USB_GUARD"), "0");  // (testing)
    // The routine frees the finished TD first (its NextTD becomes 0xFFFFFFFF), then walks from the ED's HeadP. When a
    // cancel hands it a TD the controller never retired, that TD is still the HeadP: the walk comes back to it and
    // follows the freed NextTD (the same crash; seen in Ghost Squad, which shares this driver, after a 2 s file-read stall made transfers
    // time out and get cancelled). The HeadP is moved past it first, as the controller would have on retiring it.
    const uint32_t done_phys = c.edx - base;
    // VC3_TEST_USB_HEAD=S (testing): once, after S seconds, the cancel's state made on purpose (finished TD = HeadP).
    if (static const double th = std::getenv("VC3_TEST_USB_HEAD") ? std::atof(std::getenv("VC3_TEST_USB_HEAD")) : 0;
        th > 0 && log::uptime() > th && !(rd<uint8_t>(c.edx + 0x1C) & 2)) {
        static bool done = false;
        if (!done) {
            done = true;
            const uint32_t h = rd<uint32_t>(ed + 8);
            wr<uint32_t>(c.edx + 8, h & ~0xFu);  // (never retired: it still links to the rest of the list)
            wr<uint32_t>(ed + 8, done_phys | (h & 0xFu));
            std::fprintf(stderr, "[usb] test: TD %08x made its list's head\n", done_phys);
        }
    }
    const uint32_t head = rd<uint32_t>(ed + 8);
    if ((head & ~0xFu) == done_phys && !off) {
        const uint32_t next = rd<uint32_t>(c.edx + 8) & ~0xFu;
        const uint32_t to = next && next < mem::kRamSize - 0x40 ? next : tail;
        wr<uint32_t>(ed + 8, to | (head & 0xFu));
        static int logged = 0;
        if (logged++ < 10)
            std::fprintf(stderr, "[usb] %.2f s: a cancelled transfer's TD %08x was still its list's head: moved on to %08x (crash avoided)\n",
                         log::uptime(), done_phys, to);
    }
    // The walk as the routine does it: the finished TD freed first, then from the HeadP each TD freed in turn while the
    // one before wasn't marked last -- and each step reads the next TD's NextTD, even the step after the last. A link
    // that would lead out of RAM, back to a TD freed in this walk (a loop; the finished TD included), or to one already
    // on the free list ends the walk there instead: that TD's NextTD -> the ED's tail, marked last (the ED left empty).
    uint32_t seen[66];
    int n_seen = 0;
    seen[n_seen++] = done_phys;
    auto freed_before = [&](uint32_t ph) {
        for (int k = 0; k < n_seen; ++k)
            if (seen[k] == ph) return true;
        return false;
    };
    uint32_t phys = rd<uint32_t>(ed + 8) & ~0xFu;
    bool last_before = rd<uint8_t>(c.edx + 0x1C) & 2;  // (the finished TD's mark: the walk stops after it)
    uint32_t prev = done_phys;                          // (whose link led here)
    std::string chain;
    auto note = [&](uint32_t ph) {
        if (chain.size() < 400) {
            char t[24];
            std::snprintf(t, sizeof t, " %08x", ph);
            chain += t;
        }
    };
    note(done_phys);
    for (int i = 0; i < 64; ++i) {
        // VC3_TEST_USB_BREAK=S (testing): once, after S seconds, the crash's state made on purpose.
        if (static const double brk = std::getenv("VC3_TEST_USB_BREAK") ? std::atof(std::getenv("VC3_TEST_USB_BREAK")) : 0;
            brk > 0 && log::uptime() > brk && phys < mem::kRamSize - 0x40) {
            static bool done = false;
            if (!done) {
                done = true;
                wr<uint32_t>(base + phys + 8, 0xFFFFFFFFu);
                wr<uint8_t>(base + phys + 0x1C, uint8_t(rd<uint8_t>(base + phys + 0x1C) | 2));
                std::fprintf(stderr, "[usb] test: TD %08x NextTD broken\n", phys);
            }
        }
        const bool out = phys >= mem::kRamSize - 0x40;
        const bool loop = !out && freed_before(phys) && !last_before;
        // (this TD is read -- its NextTD -- even when the walk ends with the one before; a bad address crashes there)
        const uint32_t next = out ? 0xFFFFFFFFu : rd<uint32_t>(base + phys + 8);
        const bool bad_next = !out && !loop && (next & ~0xFu) >= mem::kRamSize - 0x40 && !last_before;
        if ((out || loop || bad_next) && !off) {
            // End the walk at the TD whose link leads on: `prev` for a bad address or a loop, this one for a bad NextTD.
            // (the first link is the ED's HeadP, read before the walk: mended there, the finished TD marked last)
            const uint32_t at = bad_next ? phys : prev;
            if (at == done_phys && !bad_next) wr<uint32_t>(ed + 8, tail | (rd<uint32_t>(ed + 8) & 0xFu));
            else wr<uint32_t>(base + at + 8, tail);
            wr<uint8_t>(base + at + 0x1C, uint8_t(rd<uint8_t>(base + at + 0x1C) | 2));
            note(phys);
            static int logged = 0;
            if (logged++ < 10)
                std::fprintf(stderr, "[usb] %.2f s: a broken transfer chain mended (%s at TD %08x; walk%s): TD %08x -> tail %08x, crash avoided\n",
                             log::uptime(), out ? "a link out of memory" : loop ? "a loop back to a freed TD" : "a broken NextTD", phys,
                             chain.c_str(), at, tail);
            return;
        }
        if (out || last_before) return;
        note(phys);
        if (n_seen < 66) seen[n_seen++] = phys;
        last_before = rd<uint8_t>(base + phys + 0x1C) & 2;
        prev = phys;
        phys = next & ~0xFu;
    }
}

// A guest function called from a hook (cdecl; arguments left to right), the registers kept as they were.
void guest_call(Cpu& c, uint32_t fn, std::initializer_list<uint32_t> args) {
    const Cpu saved = c;
    for (auto it = args.end(); it != args.begin();) push32(c, *--it);
    call_indirect(c, fn, 0);
    c = saved;
}

// ---- USB transfers cancelled after they finished: the cause of the rare "unmapped guest memory 7ffffff8" crash in
// fn_001ac5a4 (the TD walk above), found in Ghost Squad (same XDK driver, the same code 0x56F20 higher; crashes there
// from the cancel fn_001ac744's call, at loads with the fast-forward key held). XAPI's synchronous request (the caller
// at 0x1ae7cb) waits 100 ms for its transfer; on a timeout it re-initialises its event (KeInitializeEvent, not
// signalled), asks for a cancel (fn_001aace1(controller, urb)) and waits for the event without a limit. A slow file
// open or a long hold with the lock held (in VC3: shader holds, fast-forward, first launches) lets the transfer finish
// just after the wait gave up: its completion's signal is wiped, and the cancel can't find the transfer on its ED's
// list -- the search stops at the ED's tail, the empty placeholder TD, and cancels that one: HeadP = its NextTD
// (0xFFFFFFFF), a stale transfer completed, and the next walk of that list crashes.
// Here: a cancel request for a transfer already completed (+0x22 bit 0x08) is dropped, and the synchronous request's
// waiter woken (its completion routine 0x1adfc0 = KeSetEvent(context) run again): it returns its timeout error and
// the game asks again, as after any timeout. VC3_TEST_IO_STALL (kernel/io.cpp) makes the stalls; VC3_USB_GUARD=0: off.
bool usb_cancel_request(Cpu& c) {
    static const bool off = std::getenv("VC3_USB_GUARD") && !std::strcmp(std::getenv("VC3_USB_GUARD"), "0");  // (testing)
    if (off) return false;
    const uint32_t urb = rd<uint32_t>(c.esp + 8);  // (args: the controller, the URB)
    if ((urb & 0x7FFFFFFFu) >= mem::kRamSize - 0x40) return false;
    const uint16_t flags = rd<uint16_t>(urb + 0x22);
    if (!(flags & 0x08) || (flags & 0x03)) return false;  // (not completed, or queued / already being cancelled: the driver's own way)
    const uint32_t done_fn = rd<uint32_t>(urb + 8), ctx = rd<uint32_t>(urb + 0xC);
    static int logged = 0;
    if (logged++ < 10)
        std::fprintf(stderr, "[usb] %.2f s: a cancel asked for a transfer that had already finished (status %08x%s): dropped, crash avoided\n",
                     log::uptime(), rd<uint32_t>(urb + 4), done_fn == 0x001adfc0 ? ", its waiter woken" : "");
    if (done_fn == 0x001adfc0) guest_call(c, done_fn, {urb, ctx});
    c.eax = 0;
    c.esp += 4 + 8;  // (returned; stdcall, 2 arguments)
    return true;
}

// The cancel itself (fn_001ac744) with a transfer not on its ED's list (finished meanwhile, its TDs in the done queue)
// calls fn_001ac698 with the ED's tail, as above: skipped, the HeadP put back on the tail (the list as it was); the
// transfer completes through the done queue.
bool usb_cancel_guard(Cpu& c) {
    static const bool off = std::getenv("VC3_USB_GUARD") && !std::strcmp(std::getenv("VC3_USB_GUARD"), "0");  // (testing)
    if (off || rd<uint32_t>(c.esp) != 0x001ac7f1) return false;  // (only the cancel's call; esi = the ED there)
    const uint32_t base = rd<uint32_t>(0x0059BBE0);
    const uint32_t ed = c.esi;
    if (!base || ed - base >= mem::kRamSize - 0x40) return false;
    const uint32_t tail = rd<uint32_t>(ed + 4) & ~0xFu;
    if (c.edx - base != tail) return false;
    const uint32_t head = rd<uint32_t>(ed + 8);
    wr<uint32_t>(ed + 8, tail | (head & 0xFu));
    static int logged = 0;
    if (logged++ < 10)
        std::fprintf(stderr, "[usb] %.2f s: a cancel found its transfer already finished (ED %08x, HeadP was %08x): skipped, crash avoided\n",
                     log::uptime(), ed - base, head);
    c.esp += 4;  // (returned)
    return true;
}
}  // namespace

// Each vblank: a player with a saved calibration keeps GUN ADJUSTMENT's aim setup (the calibration screen's own,
// centre-only one put back).
void keep_aim_calibration() {
    ++g_cal_vb;
    for (int p = 0; p < 2; ++p) {  // the crosshair where the shots land (screen pixels: aim x right, aim y up)
        float dx = 0.0f, dy = 0.0f;
        const AimCentre& sv = g_cal_saved[p];
        const uint32_t t = kGunAdjust + uint32_t(p) * 24;
        float sl[4];
        if (!cal_off() && sv.on && cal_slopes(p, rd<int16_t>(t + 0x0C), rd<int16_t>(t + 0x0E), sl)) {
            const int tx = rd<int16_t>(t + 0x0C), ty = rd<int16_t>(t + 0x0E);
            dx = -float(double(sv.x - tx) * (sv.x < tx ? sl[0] : sl[1]));
            dy = float(double(sv.y - ty) * (sv.y > ty ? sl[2] : sl[3]));
        }
        io::input::set_calibration_offset(p, dx, dy);
    }
    if (cal_off()) return;
    cal_load();
    for (int p = 0; p < 2; ++p) {
        if (!g_cal_saved[p].on || cal_screen()) continue;
        const uint32_t blk = kWeaponBlock + uint32_t(p) * kWeaponStride, t = kGunAdjust + uint32_t(p) * 24;
        const int tx = rd<int16_t>(t + 0x0C), ty = rd<int16_t>(t + 0x0E);
        float sl[4];
        if (!cal_slopes(p, tx, ty, sl)) continue;
        bool same = rd<int16_t>(blk + 0xB8) == tx && rd<int16_t>(blk + 0xBA) == ty;
        bool blank = true;  // (not set up yet)
        for (int i = 0; i < 4; ++i) {
            const float f = rd<float>(blk + 0xBC + uint32_t(i) * 4);
            same = same && std::fabs(f - sl[i]) < 1e-4f;
            blank = blank && f == 0.0f;
        }
        if (same || blank) continue;
        wr<int16_t>(blk + 0xB8, int16_t(tx));
        wr<int16_t>(blk + 0xBA, int16_t(ty));
        for (int i = 0; i < 4; ++i) wr<float>(blk + 0xBC + uint32_t(i) * 4, sl[i]);
    }
}

// The game's bullets: a pool of 128 objects (0x3D8 bytes each, task data 0x12: the task list from 0x3D6A60), each
// flying for 200 frames (+0x68 counts them; fn_00020320, its update) though it hits what it hits on its first
// frames. A shot with no free object does nothing but its sound and ammo (fn_0001f050 / fn_0001eb30): no hit, no
// bullet hole. The shotgun's ~8 pellets a pull at a fast pace (turbo, quick clicking) fill all 128 within seconds
// while the camera stands still; then most shots were lost until it moved (user 2026-12-13). With few objects left,
// the oldest bullets already done hitting (update fn_00020320, no impact pending: flag 0x08 clear; nothing attached)
// are freed the way the game frees them (the flags word to 0), so a new shot always finds one.
void free_spent_bullets() {
    constexpr uint32_t kTaskList = 0x003D6A60, kTask = 0x12, kStride = 0x3D8, kBulletUpdate = 0x00020320;
    constexpr int kCount = 128, kKeepFree = 24;
    uint32_t node = kTaskList, pool = 0;
    for (int g = 0; node && g < 256; ++g, node = rd<uint32_t>(node + 0x38))
        if (rd<uint32_t>(node) == kTask && rd<uint32_t>(node + 4) == kTask) {
            pool = rd<uint32_t>(node + 0x10);
            break;
        }
    if (!pool || pool >= mem::kRamSize - 4 - kCount * kStride) return;
    int free_n = 0;
    std::pair<float, uint32_t> spent[kCount];
    int spent_n = 0;
    for (int i = 0; i < kCount; ++i) {
        const uint32_t o = pool + 4 + uint32_t(i) * kStride;
        const uint32_t f = rd<uint32_t>(o);
        if (!f) ++free_n;
        else if ((f & 1) && !(f & 0x08) && rd<uint32_t>(o + 0x10) == kBulletUpdate) spent[spent_n++] = {rd<float>(o + 0x68), o};
    }
    if (free_n >= kKeepFree) return;
    std::sort(spent, spent + spent_n, [](const auto& a, const auto& b) { return a.first > b.first; });  // oldest first
    for (int k = 0; k < spent_n && free_n < kKeepFree; ++k, ++free_n) wr<uint32_t>(spent[k].second, 0);
}

// The weapon cheat (VC3_CHEAT_WEAPON = weapon type + 1; types: 2 G36C, 3 MP7, 4 M4 shotgun,
// 5 M629 magnum, 9 SAM-92A missile launcher, 10 LMG249 (6: a 99-round handgun, not offered); 7 is
// the handgun, 0, 1 and 8 unused; 99 = all weapons). Runs in the player's update (hook at
// fn_0007ed30, the game's thread). Once the player has had only the handgun for a moment
// (the mission's set-up done, or the special weapon lost to a hit or used up), it hands over
// an item pickup the way the game's items do: the type in +0x94 and flag 0x4000000; the
// update (at 0x7EE1C) runs the pickup routine fn_0007c310 when the player can act and equips
// it, the handgun becoming the held one.
// All weapons: Change weapon (which the game then doesn't see, io/baseboard.cpp) steps
// through handgun, G36C, MP7, M4, M629, LMG249, SAM-92A: the next one replaces the one in
// hand, full, through the game's queued weapon switch (+0x90 type, +0x91 magazine, +0x92
// reserve, -1 = the weapon's own; flag 0x1000000; applied by the update at 0x7EEB5 with the
// HUD's weapon change), nothing held besides. A hit takes it away; it comes back as above.
// One weapon: a weapon picked up in the game goes in hand, the cheat's one onto the held stack
// (+0x84 = 2) and Change weapon then swaps the pickup and the handgun (+0x8C, the other one).
// While a pickup is held, Change weapon is ours instead: it gives the cheat's weapon back in
// place of the pickup -- first the handgun alone (queued switch, nothing held), then the cheat's
// weapon handed over as a pickup again (no wait), so the player ends as at the mission's start.
constexpr int kWeaponDelay = 30;  // frames with only the handgun first
constexpr int8_t kCycle[] = {kHandgun, 2, 3, 4, 5, 10, 9};
void weapon_cheat(Cpu& c) {
    static const int weapon = cheat_setting("VC3_CHEAT_WEAPON");
    if (weapon <= 0) return;
    const uint32_t w = rd<uint32_t>(c.esp + 4);  // the player's weapon block
    if (w < kWeaponBlock || (w - kWeaponBlock) % kWeaponStride || (w - kWeaponBlock) / kWeaponStride > 1) return;
    const int p = int((w - kWeaponBlock) / kWeaponStride);
    const uint32_t flags = rd<uint32_t>(w + 0x04);
    static const bool trace = std::getenv("VC3_TRACE_WEAPON") != nullptr;
    if (trace) {  // dev: the weapon slots whenever they change; VC3_DEV_PICKUP=type hands P1 that pickup
        static std::string last[2];
        char b[256];
        std::snprintf(b, sizeof b, "cur %d/%d/%d other %d/%d/%d held %d (%d/%d/%d) pend %d/%d/%d pick %d flags %08x chg %d",
                      rd<int8_t>(w + 0x58), rd<uint8_t>(w + 0x5A), rd<uint16_t>(w + 0x5C), rd<int8_t>(w + 0x8C),
                      rd<uint8_t>(w + 0x8D), rd<uint16_t>(w + 0x8E), rd<int32_t>(w + 0x84), rd<int8_t>(w + 0x64),
                      rd<uint8_t>(w + 0x65), rd<uint16_t>(w + 0x66), rd<int8_t>(w + 0x90), rd<int8_t>(w + 0x91),
                      rd<int16_t>(w + 0x92), rd<int8_t>(w + 0x94), flags, int(io::state().gun[p].change));
        if (last[p] != b) last[p] = b, std::fprintf(stderr, "[weapon] %.2f P%d %s\n", log::uptime(), p + 1, b);
        static int n = 0;
        static const int dev_pick = cheat_setting("VC3_DEV_PICKUP");
        if (p == 0 && dev_pick && rd<int8_t>(w + 0x58) == int8_t(weapon - 1) && ++n == 600) {
            wr<int8_t>(w + 0x94, int8_t(dev_pick));
            wr<uint32_t>(w + 0x04, flags | 0x4000000u);
            std::fprintf(stderr, "[weapon] dev pickup %d\n", dev_pick);
        }
    }
    auto switch_to = [&](int8_t type) {
        wr<int32_t>(w + 0x84, 0);  // nothing held besides
        wr<int8_t>(w + 0x90, type);
        wr<int8_t>(w + 0x91, -1);
        wr<int16_t>(w + 0x92, -1);
        wr<uint32_t>(w + 0x04, rd<uint32_t>(w + 0x04) | 0x1000000u);
    };
    static int sel[2] = {1, 1};  // all weapons: index in kCycle of the chosen one (G36C first)
    static bool was_down[2] = {false, false}, taken[2] = {false, false}, restore[2] = {false, false};
    const bool down = io::state().gun[p].change, pressed = down && !was_down[p];
    was_down[p] = down;
    const bool in_game = player_in_game(p);
    if (weapon == 99) {
        io::set_change_taken(p, true);
        if (pressed && in_game && !(flags & 0x1000000u)) {
            sel[p] = (sel[p] + 1) % int(sizeof kCycle);
            switch_to(kCycle[sel[p]]);
        }
        if (!in_game) sel[p] = 1;
    } else {
        const int8_t mine = int8_t(weapon - 1);
        const auto picked = [&](int8_t t) { return t != kHandgun && t != mine && t >= 0 && t <= 10; };
        // (the other one counts only while something is held: a hit leaves it stale)
        const bool pickup = in_game && (picked(rd<int8_t>(w + 0x58)) ||
                                        (rd<int32_t>(w + 0x84) > 0 && picked(rd<int8_t>(w + 0x8C))));
        if (pickup && pressed && !restore[p] && !(flags & 0x5000000u)) {
            restore[p] = true;
            switch_to(kHandgun);
        }
        if (!in_game) restore[p] = false;
        // Taken while a pickup is held or the swap runs, and until the button is let go.
        taken[p] = in_game && (pickup || restore[p] || (taken[p] && down));
        io::set_change_taken(p, taken[p]);
    }
    static int handgun_only[2] = {0, 0};
    // Only the handgun: it's the current weapon, none is held (+0x84 counts those; a hit's
    // drop routine fn_0007c480 sets it to 0) and no pickup or switch is waiting.
    const bool alone = player_in_game(p) && rd<int8_t>(w + 0x58) == kHandgun && rd<int32_t>(w + 0x84) == 0 &&
                       !(flags & 0x5000000u);
    handgun_only[p] = alone ? handgun_only[p] + 1 : 0;
    if (handgun_only[p] < (restore[p] ? 1 : kWeaponDelay)) return;
    handgun_only[p] = 0;
    restore[p] = false;
    if (weapon == 99) {
        if (kCycle[sel[p]] != kHandgun) switch_to(kCycle[sel[p]]);  // the chosen one back
        return;
    }
    wr<int8_t>(w + 0x94, int8_t(weapon - 1));
    wr<uint32_t>(w + 0x04, flags | 0x4000000u);
}

// Outputs for recoil / force-feedback tools (io/outputs.h), from the game's own data each
// vblank: a shot is the magazine going down with the same weapon in hand; a hit, a life lost.
// Pulses (recoil, damage) stay on a few vblanks; a shot while one is on turns it off for one
// vblank first, so every shot is its own pulse.
struct OutPlayer {
    int8_t type = -1;
    int mag = -1, lives = -1;
    int recoil = 0, damaged = 0;  // vblanks left on
    bool recoil_again = false;
};
OutPlayer g_out[2];
// Pulse lengths (settings recoil_ms, damage_ms; issue #36): in game frames, at least one.
int pulse_vblanks(const char* env, int def_ms) {
    const char* e = std::getenv(env);
    const int ms = e && std::atoi(e) > 0 ? std::atoi(e) : def_ms;
    return std::clamp(int(std::lround(ms * 60.0 / 1000.0)), 1, 600);
}

void game_outputs() {
    namespace o = io::outputs;
    static const int kRecoilVblanks = pulse_vblanks("VC3_RECOIL_MS", 50), kDamageVblanks = pulse_vblanks("VC3_DAMAGE_MS", 250);
    for (int p = 0; p < 2; ++p) {
        OutPlayer& s = g_out[p];
        const auto id = [p](o::Id p1) { return o::Id(p1 + p); };  // P1_x, P2_x are next to each other
        const uint32_t w = kWeaponBlock + uint32_t(p) * kWeaponStride;
        const int8_t type = rd<int8_t>(w + 0x58);
        const bool playing = player_in_game(p) && type >= 0 && type <= 10;
        const int mag = playing ? rd<uint8_t>(w + 0x5A) : 0;
        const int raw_lives = rd<uint8_t>(kLives + uint32_t(p) * kStateStride);
        const int lives = playing ? raw_lives : 0;
        const bool shot = playing && type == s.type && s.mag >= 0 && mag < s.mag && s.mag - mag <= 3;
        // (the last life: the player is out of the game the same vblank)
        const bool hit = s.lives > 0 && raw_lives < s.lives;
        // (the magazine is remembered after the cheats ran: remember_outputs)
        s.type = playing ? type : -1;
        s.lives = playing ? lives : -1;
        if (shot) {
            if (s.recoil > 0) s.recoil_again = true, s.recoil = 0;
            else s.recoil = kRecoilVblanks;
        } else if (s.recoil > 0) --s.recoil;
        else if (s.recoil_again) s.recoil_again = false, s.recoil = kRecoilVblanks;
        if (hit) s.damaged = kDamageVblanks;
        else if (s.damaged > 0) --s.damaged;
        // Gamepad rumble (settings p1_/p2_rumble, off by default): a light pulse per shot, a strong one when hit.
        if (shot) io::input::rumble(p, 0.25f, 0.55f, 80);
        if (hit) io::input::rumble(p, 0.9f, 0.6f, 250);
        io::input::trigger_weapon(p, playing ? type : -1, playing && mag == 0);  // (DualSense adaptive triggers)
        io::reaper::update(p, playing, mag, type, shot, hit);  // (RS3 Reaper light guns)
        o::set(id(o::P1_CtmRecoil), s.recoil > 0);
        o::set(id(o::P1_Damaged), s.damaged > 0);
        o::set(id(o::P1_Ammo), mag);
        o::set(id(o::P1_Clip), mag > 0);
        o::set(id(o::P1_Life), lives);
        // Turbo fire for the weapons that fire once per pull (not the G36C, MP7 and LMG249).
        io::set_single_shot_weapon(p, playing && type != 2 && type != 3 && type != 10);
        if (hit && std::getenv("VC3_TRACE_OUTPUTS")) std::fprintf(stderr, "[outputs] P%d hit (%d lives)\n", p + 1, lives);
        if (shot && std::getenv("VC3_TRACE_OUTPUTS")) std::fprintf(stderr, "[outputs] P%d shot (%d left)\n", p + 1, mag);
        if (hit && std::getenv("VC3_TRACE_OUTPUTS")) std::fprintf(stderr, "[outputs] P%d hit (%d lives)\n", p + 1, lives);
    }
}
// The magazines as the next vblank starts from (after infinite ammo refilled them).
void remember_outputs() {
    for (int p = 0; p < 2; ++p) {
        const uint32_t w = kWeaponBlock + uint32_t(p) * kWeaponStride;
        g_out[p].mag = g_out[p].type >= 0 ? rd<uint8_t>(w + 0x5A) : -1;
    }
}

void cheats() {
    static const bool ammo = cheat_setting("VC3_CHEAT_AMMO") != 0, lives = cheat_setting("VC3_CHEAT_LIVES") != 0,
                      slowmo = cheat_setting("VC3_CHEAT_SLOWMO") != 0;
    if (!ammo && !lives && !slowmo) return;
    static int32_t es_full[2] = {0, 0};
    if (slowmo)
        for (int p = 0; p < 2; ++p) {
            const uint32_t es = rd<uint32_t>(kEsPtr + uint32_t(p) * kStateStride);
            if (!player_in_game(p) || es < 0x10000 || es >= mem::kRamSize - 0x200) {
                es_full[p] = 0;
                continue;
            }
            const int32_t g = rd<int32_t>(es + 0x150);
            if (g > es_full[p] && g <= 100000) es_full[p] = g;  // the gauge full (4500)
            else if (g < es_full[p]) wr<int32_t>(es + 0x150, es_full[p]);
        }
    static uint8_t start_lives[2] = {0, 0};
    for (int p = 0; p < 2; ++p) {
        if (!player_in_game(p)) {
            start_lives[p] = 0;
            continue;
        }
        const uint32_t w = kWeaponBlock + uint32_t(p) * kWeaponStride;
        const int8_t type = rd<int8_t>(w + 0x58);
        if (type < 0 || type > 10) continue;  // not set up yet
        if (ammo) {
            const uint32_t t = kWeaponTable + uint32_t(rd<int8_t>(w + 0x58)) * 16;
            const uint8_t cap = rd<uint8_t>(t);
            if (rd<uint8_t>(w + 0x5A) < cap) wr<uint8_t>(w + 0x5A, cap);
            const uint16_t res = rd<uint16_t>(t + 2);
            if (rd<uint16_t>(w + 0x5C) < res) wr<uint16_t>(w + 0x5C, res);
        }
        if (lives) {
            const uint32_t l = kLives + uint32_t(p) * kStateStride;
            const uint8_t n = rd<uint8_t>(l);
            if (!start_lives[p]) start_lives[p] = n;
            if (n < start_lives[p]) wr<uint8_t>(l, start_lives[p]);
        }
    }
}
}  // namespace

// Section skipping (testing) is not done yet: requesting the game's GameSceneClear state
// mid-section left it in an empty room without HUD. request_scene_skip() is a no-op for now.
void request_scene_skip() {}

std::atomic<unsigned long> g_vblanks{0};  // per_vblank calls (for logs)

// Stall reports (issue #23: the game sometimes stops at an area change; pause + resume gets it
// going again). A watchdog: while someone is playing and the game isn't paused, the stage's frame
// counter ([0x3DDC60]) not moving for 3 s logs what every guest thread is doing. (The first few
// times per run; also when it moves again, how long it stood.)
void stall_watchdog() {
    using Clock = std::chrono::steady_clock;
    int32_t last = -1;
    Clock::time_point since = Clock::now();
    int reported = 0;  // dumps for this stall: at 3 s, and again at 10 s (what changed: who spins)
    int reports = 0;
    // VC3_STALL_MS=N (testing): dump after N ms instead (one dump per stall; for short hitches).
    static const int short_ms = std::getenv("VC3_STALL_MS") ? std::atoi(std::getenv("VC3_STALL_MS")) : 0;
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(short_ms > 0 ? 20 : 200));
        const int32_t frame = rd<int32_t>(0x003DDC60);
        const bool playing = player_in_game(0) || player_in_game(1);
        const auto now = Clock::now();
        if (frame != last || !playing || pause::active()) {
            if (reported)
                std::fprintf(stderr, "[stall] %.0f s: the game moved on after %.1f s (%s)\n", log::uptime(),
                             std::chrono::duration<double>(now - since).count(),
                             pause::active() ? "paused" : !playing ? "no player in game" : "by itself");
            last = frame;
            since = now;
            reported = 0;
            continue;
        }
        const int secs = reported == 0 ? 3 : 10;
        if (short_ms > 0) {
            if (reported >= 1 || now - since < std::chrono::milliseconds(short_ms) || reports >= 200) continue;
            ++reported;
            ++reports;
            std::fprintf(stderr, "[stall] %.1f s: the game hasn't advanced for %d ms (stage frame %d, vblank %lu); %s\n%s",
                         log::uptime(), short_ms, frame, g_vblanks.load(), sched::describe_lock().c_str(),
                         kernel::ps::dump_threads().c_str());
            continue;
        }
        if (reported >= 2 || now - since < std::chrono::seconds(secs) || reports >= 10) continue;
        ++reported;
        ++reports;
        std::fprintf(stderr, "[stall] %.0f s: the game hasn't advanced for %d s (stage %d, stage frame %d, vblank %lu); %s\n%s",
                     log::uptime(), secs, rd<int32_t>(0x003DDC54), frame, g_vblanks.load(), sched::describe_lock().c_str(),
                     kernel::ps::dump_threads().c_str());
    }
}

void per_vblank() {
    static const bool watchdog = [] {
        if (!(std::getenv("VC3_STALL_WATCH") && !std::strcmp(std::getenv("VC3_STALL_WATCH"), "0"))) std::thread(stall_watchdog).detach();
        return true;
    }();
    (void)watchdog;
    g_vblanks.fetch_add(1, std::memory_order_relaxed);
    game::progress_tick(g_vblanks.load(std::memory_order_relaxed));
    // VC3_TRACE_GAMESTEP=1 (testing): how far the game's stage frame counter moved per vblank, every 5 s (a camera
    // panning unevenly while every picture arrives on time: updates per vblank other than 1).
    if (static const bool gs = std::getenv("VC3_TRACE_GAMESTEP") != nullptr; gs) {
        static int32_t last = 0;
        static unsigned long n[4] = {}, total = 0;
        const int32_t f = rd<int32_t>(0x003DDC60);
        const int32_t d = f - last;
        last = f;
        if (d >= 0 && d < 3) ++n[d];
        else ++n[3];
        if (++total % 300 == 0) {
            std::fprintf(stderr, "[gamestep] %.2f s: last 300 vblanks: +0 %lu, +1 %lu, +2 %lu, other %lu (stage frame %d)\n", log::uptime(), n[0], n[1], n[2], n[3], f);
            n[0] = n[1] = n[2] = n[3] = 0;
        }
    }
    game_outputs();
    apply_assignments();
    keep_aim_calibration();
    cheats();
    remember_outputs();
    // VC3_FAST_STOP_FRAME=N (testing): end VC3_FAST_UNTIL's fast-forward once the game has
    // been N frames in the current stage ([0x3DDC60]) with someone playing.
    static const long fast_stop_frame = cheat_setting("VC3_FAST_STOP_FRAME");
    if (fast_stop_frame > 0 && (player_in_game(0) || player_in_game(1)) &&
        rd<int32_t>(0x003DDC60) >= fast_stop_frame && !gpu::g_fast_stop.exchange(true))
        std::fprintf(stderr, "[dev] %.0f s: stage frame %d, normal speed from here\n", log::uptime(), rd<int32_t>(0x003DDC60));
    // VC3_RAM_DUMP=N,N,...: save guest RAM 0-16 MiB at those vblanks to work/ramdump/N.bin (dev).
    static const char* dump = std::getenv("VC3_RAM_DUMP");
    static unsigned long vb = 0;
    ++vb;
    // VC3_RAM_POKE=ADDR=VAL@VBLANK,... (hex address, decimal value): write a guest byte at that
    // vblank, or every vblank from it with @VBLANK+ (dev: e.g. hand a player a weapon:
    // 3DE430 = P1's weapon type, see cheats()).
    struct Poke { uint32_t addr; uint8_t val; unsigned long from; bool keep; };
    static const std::vector<Poke> pokes = [] {
        std::vector<Poke> v;
        if (const char* e = std::getenv("VC3_RAM_POKE"))
            for (const char* p = e; *p;) {
                char* end;
                Poke k{uint32_t(std::strtoul(p, &end, 16)), 0, 0, false};
                if (*end == '=') k.val = uint8_t(std::strtoul(end + 1, &end, 10));
                if (*end == '@') k.from = std::strtoul(end + 1, &end, 10);
                if (*end == '+') k.keep = true, ++end;
                v.push_back(k);
                p = *end ? end + 1 : end;
            }
        return v;
    }();
    for (const Poke& k : pokes)
        if (vb == k.from || (k.keep && vb > k.from)) wr<uint8_t>(k.addr, k.val);
    // VC3_TRACE_TASKS=1 (dev): log the game's task list (linked from 0x3D6A60: +0x04 id,
    // +0x08 flags, +0x38 next) whenever it changes.
    static const bool trace_tasks = std::getenv("VC3_TRACE_TASKS") != nullptr;
    if (trace_tasks) {
        static std::string last;
        std::string cur;
        int guard = 0;
        for (uint32_t t = 0x003D6A60; t && t < mem::kRamSize && guard < 64; t = rd<uint32_t>(t + 0x38), ++guard) {
            char b[96];
            std::snprintf(b, sizeof b, " [id %d fl %x cb %x %x %x %x]", rd<int32_t>(t + 0x04), rd<uint32_t>(t + 0x08),
                          rd<uint32_t>(t + 0x18), rd<uint32_t>(t + 0x1C), rd<uint32_t>(t + 0x20), rd<uint32_t>(t + 0x24));
            cur += b;
        }
        if (cur != last) {
            std::fprintf(stderr, "[tasks] vblank %lu:%s\n", vb, cur.c_str());
            last = cur;
        }
    }
    // VC3_RAM_WATCH=ADDR,ADDR,... (hex): log changes of those guest bytes per vblank (dev).
    static const std::vector<uint32_t> watch = [] {
        std::vector<uint32_t> v;
        if (const char* e = std::getenv("VC3_RAM_WATCH"))
            for (const char* p = e; *p;) {
                char* end;
                v.push_back(uint32_t(std::strtoul(p, &end, 16)));
                p = *end ? end + 1 : end;
            }
        return v;
    }();
    static std::vector<int> last(watch.size(), -1);
    for (size_t i = 0; i < watch.size(); ++i)
        if (const int b = rd<uint8_t>(watch[i]); b != last[i]) {
            std::fprintf(stderr, "[watch] vblank %lu %#x: %d -> %d\n", vb, watch[i], last[i], b);
            last[i] = b;
        }
    if (dump) {
        for (const char* p = dump; *p;) {
            char* end;
            const unsigned long n = std::strtoul(p, &end, 10);
            if (n == vb) {
                std::filesystem::create_directories("work/ramdump");
                if (std::FILE* f = std::fopen(("work/ramdump/" + std::to_string(n) + ".bin").c_str(), "wb")) {
                    std::fwrite(host_ptr(0), 1, (std::getenv("VC3_RAM_DUMP_MB") ? std::atoi(std::getenv("VC3_RAM_DUMP_MB")) : 16) * (1u << 20), f);
                    std::fclose(f);
                }
            }
            p = *end ? end + 1 : end;
        }
    }
    static const bool freeplay = [] {
        const char* e = std::getenv("VC3_FREEPLAY");
        return e && std::strcmp(e, "0");
    }();
    if (!freeplay) return;
    wr<uint8_t>(0x0055FB1F, 1);
    wr<uint8_t>(0x003A6557, 1);
}

// ---- Widescreen shooting (issue #10). The game only knows its 640x480 screen: a gun's raw position
// (centred units, [block+0x1C]/[+0x20]) goes through the GUN ADJUSTMENT calibration -- per side of the
// calibrated centre ([+0xB8] x, [+0xBA] y, s16) a slope ([+0xBC] left, [+0xC0] right, [+0xC8] / [+0xC4]
// for y) -- into the aim, [+0x0C] = screen x - 320, [+0x10] = 240 - screen y (fn_0007be20, called by
// fn_0007de30 each frame; the off-screen bit skips it). Everything after works from the aim with the
// view's projection, which the widescreen picture keeps (the middle is the original, the 3D view
// continues into the sides), so an aim beyond +-320 is a shot into the side areas. When a player
// aims into a side area (io::aim_extent), the raw position is set to the one the game's own
// calibration turns into that aim; inside the 4:3 screen nothing changes (calibration as before).
float rd_f32(uint32_t a) {
    const uint32_t u = rd<uint32_t>(a);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
void wide_aim(Cpu& c) {
    const uint32_t blk = rd<uint32_t>(c.esp + 4);
    if (blk < kWeaponBlock || blk >= kWeaponBlock + 2 * kWeaponStride || (blk - kWeaponBlock) % kWeaponStride) return;
    const int p = int((blk - kWeaponBlock) / kWeaponStride);
    // A saved aim calibration: the gun's raw position offset (once per new reading).
    int dx = 0, dy = 0;
    const int32_t rx = rd<int32_t>(blk + 0x1C), ry = rd<int32_t>(blk + 0x20);
    if (cal_offset(p, rx, ry, dx, dy)) {
        if (!g_cal_wrote[p] || rx != g_cal_written[p][0] || ry != g_cal_written[p][1]) {
            wr<int32_t>(blk + 0x1C, rx - dx);
            wr<int32_t>(blk + 0x20, ry - dy);
        }
        g_cal_written[p][0] = rd<int32_t>(blk + 0x1C);
        g_cal_written[p][1] = rd<int32_t>(blk + 0x20);
        g_cal_wrote[p] = true;
    } else {
        g_cal_wrote[p] = false;
    }
    if (io::aim_extent() <= 0.0f) return;
    float ax, ay;
    io::aim_point(p, ax, ay);
    if (ax >= 0.0f && ax < 640.0f) return;  // on the 4:3 screen: the game's own result
    const int want = int(std::lround(ax)) - 320;
    const int cx = int(rd<int16_t>(blk + 0xB8));
    const float left = rd_f32(blk + 0xBC), right = rd_f32(blk + 0xC0);
    // The game: aim = (int)((raw - cx) * slope), the slope by the side of the centre (truncated).
    auto aim_for = [&](int raw) { return int(double(raw - cx) * double(raw < cx ? left : right)); };
    const float slope = want < 0 ? left : right;
    if (!(std::fabs(slope) > 1e-4f)) return;
    int raw = cx + int(std::lround(double(want) / double(slope)));
    for (int d : {0, -1, 1, -2, 2})
        if (aim_for(raw + d) == want) {
            raw += d;
            break;
        }
    if (g_cal_wrote[p]) {  // (in a side area the aim point is the place: with the calibration's offset too)
        int ox, oy;
        cal_offset(p, raw, g_cal_written[p][1], ox, oy);
        raw -= ox;
    }
    wr<int32_t>(blk + 0x1C, raw);
    if (g_cal_wrote[p]) g_cal_written[p][0] = raw;
}

// Each player's state byte (P1 0x3F3F68, P2 0x3F4018, 0xB0 apart): 0 not playing,
// 2 playing (from pressing start, mission select included), 8 continue countdown,
// 16 game over, 128 attract-mode demo.
bool player_in_game(int p) {
    const uint8_t st = rd<uint8_t>(p ? 0x003F4018 : 0x003F3F68);
    return st == 2 || st == 8;
}

// ---- The subway trains in the Brand fight area (mission 1, section 0x0E). Each has its own update:
// fn_00094ff0 (ambience channel 2) and fn_00094e30 (channel 1, from section frame 1570 on). Each frame
// it starts its rumble when its "sound on" flag (0x4000) is clear (fn_000b2a80(ch, 1)), then stops it
// again (fn_000b2a80(ch, 0), flag cleared) if the nearest car (fn_0008d9a0: the car closest to the
// camera, if one is within 1000) is over 127 away. Two things go wrong with that:
// - While the train is far, that is a start and a stop every frame: each pair allocates and frees a
//   DSOUND voice (~0.5 ms of the single guest CPU, 60 times a second), and a pair just before the real
//   start can strand that start's voice (see train_update). The hook marks the sound as on while the
//   train is out of range, so the game skips the start; its own range check then clears the flag and
//   posts a stop that finds nothing playing. In range nothing changes.
// - A train is retired (handler 0x8AE90) the frame it passes x 650 -- fn_00094e30 at once, fn_00094ff0
//   after 3000 section frames -- without clearing the sound flag or stopping the sound. If it is still
//   in range then, nothing ever turns the rumble off: it looped through the whole Brand fight and the
//   ending in every run (a hardware recording has no rumble there). The retired handler's hook sends the
//   game's own stop for that train's channel. (Likewise if the section ends with a train's sound on.)
// VC3_TRAIN_FIX=0 turns all of it off.
namespace {
struct Train { uint32_t obj; int channel; uint32_t entry; };
Train g_trains[2] = {{0, 2, 0x00094ff0}, {0, 1, 0x00094e30}};

bool train_fix_off() {
    static const bool off = std::getenv("VC3_TRAIN_FIX") && std::getenv("VC3_TRAIN_FIX")[0] == '0';
    return off;
}

// The game's "ambience channel off" (fn_000b2a80(channel, 0), cdecl) for a train whose sound is on.
void train_sound_off(Cpu& c, const Train& t, uint32_t ret_addr, const char* why) {
    wr<uint32_t>(t.obj, rd<uint32_t>(t.obj) & ~0x4000u);
    const Cpu saved = c;
    push32(c, 0);
    push32(c, uint32_t(t.channel));
    call_indirect(c, 0x000b2a80, ret_addr);
    c = saved;
    std::fprintf(stderr, "[sound] %.0f s: subway train (channel %d) %s with its rumble on: rumble stopped\n", log::uptime(),
                 t.channel, why);
}

void train_update(Cpu& c, int which) {
    if (train_fix_off()) return;
    Train& t = g_trains[which];
    const uint32_t train = rd<uint32_t>(c.esp + 4), es = rd<uint32_t>(0x003F3FEC);
    if (train < 0x10000 || train >= mem::kRamSize - 0x100 || !es) return;
    t.obj = train;
    const uint32_t flags = rd<uint32_t>(train);
    if (std::getenv("VC3_TRACE_SOUND")) {  // (dev) each train's sound flag as the update sees it
        static uint32_t last[2] = {0, 0};
        if ((flags ^ last[which]) & 0x4000u)
            std::fprintf(stderr, "[train] vblank %lu: train %d (channel %d) sound %s, x %.1f, section frame %d\n",
                         g_vblanks.load(std::memory_order_relaxed), which + 1, t.channel, flags & 0x4000 ? "on" : "off",
                         rd<float>(train + 0x80), rd<int32_t>(es + 0x18));
        last[which] = flags;
    }
    if (rd<int32_t>(es + 0x24) != 0x0E) {  // the update returns at once outside its section
        if (flags & 0x4000) train_sound_off(c, t, t.entry, "left behind");
        return;
    }
    if (flags & 0x4000) return;
    const uint32_t cam = rd<uint32_t>(0x003A5254) + 8;
    const double cx = rd<float>(cam), cy = rd<float>(cam + 4), cz = rd<float>(cam + 8);
    double nearest = 1e30;
    uint32_t node = rd<uint32_t>(rd<uint32_t>(train + 0x6C));
    for (int i = 0, n = rd<uint8_t>(train + 0x58); i < n && node >= 0x10000 && node < mem::kRamSize - 0x100; ++i) {
        const double dx = rd<float>(node + 0xA4) - cx, dy = rd<float>(node + 0xA8) - cy, dz = rd<float>(node + 0xAC) - cz;
        nearest = std::min(nearest, std::sqrt(dx * dx + dy * dy + dz * dz));
        node = rd<uint32_t>(node);
    }
    // Exactly the game's threshold, without a margin: start/stop pairs left in the frames just before
    // the train comes in range made the real start collide with the previous pair's release (DSOUND
    // then took the new voice's buffer for stopped when the old voice went idle, the sound engine
    // freed its slot, and nothing could stop that rumble any more: one stray copy per pass, heard as
    // hiss up to the results screen). Beyond 1000 (where the game's routine returns stale data) the
    // start is skipped too; the game then starts it when a car is really in range.
    if (nearest > 127.0) wr<uint32_t>(train, flags | 0x4000);
}

void train_retired(Cpu& c) {
    if (train_fix_off()) return;
    const uint32_t obj = rd<uint32_t>(c.esp + 4);
    for (const Train& t : g_trains)
        if (t.obj && obj == t.obj && (rd<uint32_t>(obj) & 0x4000)) train_sound_off(c, t, 0x0008ae90, "retired");
}
}  // namespace

// Voice lines at the arcade's pace. The game starts most of its voice lines (the radio talk) at fixed
// frames of a scene's timeline, counted in game frames, so their spacing in seconds depends on the frame
// rate. The arcade runs many of those scenes below 60 fps (vsync drops to 30, or ~40-50 in the final
// stage), so its lines come further apart than at our 60. Measured from a full arcade (Chihiro)
// playthrough: each line's exact sample found in the recording's audio (cross-correlation), the time
// between consecutive scripted lines divided into their frame gap = the arcade's frame rate there
// (kArcadeLinePace, for gaps of up to 260 frames; longer ones can include waiting on enemies). A line in
// the table starts its frame gap after the previous line at that rate, whatever our frame rate; others
// keep the game's timing (lines the game chains on the previous one ending, e.g. mission 2's intro, are
// right at any speed). A line is a note-on (status 0x9N, velocity != 0) for the voice sample bank (low
// byte 0x0F); one not due yet is held on the sound thread (its request becomes a no-op) and put back into
// the engine's request ring (the one its loop fn_0010f180 runs, 0x3A0, write index +0x5B5, count +0x5A0
// -- as fn_0010ed60 adds) when due. Not in deterministic mode (netplay): wall-clock timing would differ.
namespace {
constexpr uint32_t kSoundState = 0x005B890C, kStageFrame = 0x003DDC60;
struct LinePace { int stage; uint32_t cmd; double fps; };
constexpr LinePace kArcadeLinePace[] = {
    // stage 1 (simple mission), the late talk: the arcade at 30 fps
    {1, 0x9f167a0f, 30.0}, {1, 0x9f4d7a0f, 29.9}, {1, 0x9f4e7a0f, 30.2}, {1, 0x9f4f7a0f, 30.1},
    {1, 0x9f507a0f, 29.9}, {1, 0x9f1b7a0f, 47.7},
    // stage 2 (hard mission), section 2, the talk after the manhole
    {2, 0x9f397a0f, 41.3}, {2, 0x9f3a7a0f, 42.9}, {2, 0x9f3b7a0f, 41.3},
    // stage 3 (final stage)
    {3, 0x9f017a0f, 44.7}, {3, 0x9f237a0f, 39.5}, {3, 0x9f287a0f, 42.4}, {3, 0x9f2a7a0f, 40.4},
    {3, 0x9f277a0f, 49.8}, {3, 0x9f067a0f, 50.8}, {3, 0x9f077a0f, 40.2}, {3, 0x9f087a0f, 44.5},
    {3, 0x9f0a7d0f, 36.3}, {3, 0x9f0c7a0f, 40.0}, {3, 0x9f0d7a0f, 46.9}, {3, 0x9f1b7a0f, 42.3},
    {3, 0x9f227d0f, 49.9},
};
constexpr int kMaxPacedGap = 260;  // frames
std::atomic<int> g_line_stage{-1};  // the stage being played (set-stage hook)
int g_stage_start_frame = -1;        // the stage frame it was set at
using SteadyClock = std::chrono::steady_clock;
struct HeldLine { uint32_t cmd; SteadyClock::time_point due; };
std::vector<HeldLine> g_held_lines;
HeldLine g_reposted{};  // put back into the ring, not run yet (cmd 0: none)
int g_last_line_frame = -1;
SteadyClock::time_point g_last_line_due{}, g_last_line_at{};
const bool g_dump_voices = std::getenv("VC3_DUMP_VOICES") != nullptr;
std::mutex g_post_frame_mutex;
std::map<uint32_t, int> g_post_frame;  // request (as the sound thread sees it) -> game frame posted

double arcade_line_fps(int stage, uint32_t cmd) {
    for (const auto& p : kArcadeLinePace)
        if (p.stage == stage && p.cmd == cmd) return p.fps;
    return 60.0;
}

bool is_voice_line(uint32_t cmd) {
    return (cmd >> 28) == 0x9 && (cmd & 0xFF) == 0x0F && (cmd & 0x7F00) != 0;
}

// Mission 2's (simple) Gale escape: after his "ここまでだ" (0x9f347a0f) the scene moves on to the next
// area's red corridor. The arcade loads that area meanwhile and then catches up on the game frames it
// fell behind: as the corridor's HUD comes up (sound 0x9f447f00) its camera races to the spot where
// Janet's radio call starts (beep 0x9f6b7f00) in ~0.15 s, where ours takes the game's 91 frames (1.5 s)
// -- her line came 1.3 s late (measured: every sound of the scene found in an arcade recording; the
// camera position checked by the door's size). Here the game's frame clock runs 4x for that stretch (a fast PC
// gets ~2x through it, 0.75-0.85 s: Janet ~0.4 s behind the arcade instead of 1.3 s)
// (as the fast-forward cheat does). Setting arcade_timing (VC3_ARCADE_TIMING, default off); not in deterministic mode (netplay).
std::atomic<int> g_gale_line_frame{-1}, g_catch_up_from{-1};
// Then Janet's call (0x9f107a0f, right after the beep) and the reply ("了解", chained on her line's end, in
// real time) play while the camera flies down the corridor; the arcade draws that part at ~36 fps (door
// reached 5.2 s after her line starts, ours 186 frames), so her talk ends in the red room. Paced here
// (intro_at_arcade_pace) for the 190 frames from her line on.
std::atomic<int> g_beep_frame{-1}, g_janet_call_from{-1};
constexpr int kJanetCallFrames = 190;
constexpr double kJanetCallFps = 36.0;
void gale_escape_catch_up(uint32_t cmd) {
    if (!cheat_setting("VC3_ARCADE_TIMING") || det::g_on || g_line_stage.load(std::memory_order_relaxed) != 1) return;
    const int frame = rd<int32_t>(kStageFrame);
    if (cmd == 0x9f347a0fu) g_gale_line_frame = frame;
    else if (cmd == 0x9f447f00u && g_gale_line_frame >= 0 && frame - g_gale_line_frame > 0 &&
             frame - g_gale_line_frame < 600 && g_catch_up_from < 0) {
        g_catch_up_from = frame;
        constexpr int factor = 4;  // (16 measured no faster: the game itself runs ~125 frames a second there)
        gpu::g_scene_fast.store(factor, std::memory_order_relaxed);
        std::fprintf(stderr, "[game] %.1f s: frame %d, catching up as the arcade (x%d)\n", log::uptime(), frame, factor);
    } else if (cmd == 0x9f107a0fu && g_beep_frame >= 0 && frame - g_beep_frame >= 0 && frame - g_beep_frame < 60) {
        g_janet_call_from = frame;
        g_beep_frame = -1;
    } else if (cmd == 0x9f6b7f00u && g_catch_up_from >= 0) {
        g_beep_frame = frame;
        gpu::g_scene_fast.store(0, std::memory_order_relaxed);
        std::fprintf(stderr, "[game] %.1f s: frame %d, caught up\n", log::uptime(), frame);
        g_gale_line_frame = -1, g_catch_up_from = -1;
    }
}
void catch_up_watchdog() {  // (per game frame) never longer than the stretch itself, and off with the setting
    const int from = g_catch_up_from.load();
    if (from >= 0 && (rd<int32_t>(kStageFrame) - from > 150 || !cheat_setting("VC3_ARCADE_TIMING"))) {
        gpu::g_scene_fast.store(0, std::memory_order_relaxed);
        std::fprintf(stderr, "[game] %.1f s: catching up ended (no beep)\n", log::uptime());
        g_gale_line_frame = -1, g_catch_up_from = -1;
    }
}

void voice_lines_at_arcade_pace(Cpu& c) {
    static const bool off = std::getenv("VC3_VOICE_PACE") && !std::strcmp(std::getenv("VC3_VOICE_PACE"), "0");  // (testing)
    if (det::g_on || off) return;
    static const bool trace = std::getenv("VC3_TRACE_SOUND") != nullptr;
    const uint32_t cmd = rd<uint32_t>(c.esp + 4);
    const auto now = SteadyClock::now();
    gale_escape_catch_up(cmd);
    if (is_voice_line(cmd)) {
        if (cmd == g_reposted.cmd) {  // a held line, now due
            g_reposted.cmd = 0;
            return;
        }
        const int frame = rd<int32_t>(kStageFrame);
        auto due = now;
        // (the game running faster than 70 frames a second meanwhile = fast-forward: the game's timing)
        const double since = std::chrono::duration<double>(now - g_last_line_at).count();
        const bool fast = since > 0 && (frame - g_last_line_frame) / since > 70.0;
        if (!cheat_setting("VC3_ARCADE_TIMING")) {
            // Arcade scene timing off: the scenes run at 60, so the lines keep the game's timing (as its subtitles
            // do) -- held only while the line before is still playing (at 60 some would start over it).
            g_last_line_frame = frame;
            g_last_line_due = due;
            g_last_line_at = now;
            if (!fast && (audio::apu::voice_line_left() > 0 || !g_held_lines.empty() || g_reposted.cmd)) {
                if (g_held_lines.size() < 16) g_held_lines.push_back({cmd, due});
                if (trace)
                    std::fprintf(stderr, "[sound] voice line %08x (stage frame %d) held: the line before plays %.2f s more\n", cmd,
                                 frame, audio::apu::voice_line_left());
                wr<uint32_t>(c.esp + 4, 0);
            }
            return;
        }
        if (g_last_line_frame >= 0 && frame >= g_last_line_frame && frame - g_last_line_frame <= kMaxPacedGap && !fast) {
            const double fps = arcade_line_fps(g_line_stage.load(std::memory_order_relaxed), cmd);
            due = std::max(now, g_last_line_due + std::chrono::duration_cast<SteadyClock::duration>(
                                    std::chrono::duration<double>((frame - g_last_line_frame) / fps)));
        }
        g_last_line_frame = frame;
        g_last_line_due = due;
        g_last_line_at = now;
        if (due - now > std::chrono::milliseconds(20) || !g_held_lines.empty() || g_reposted.cmd) {
            if (g_held_lines.size() < 16) g_held_lines.push_back({cmd, due});
            if (trace)
                std::fprintf(stderr, "[sound] voice line %08x (stage frame %d) held %.2f s: arcade pace\n", cmd, frame,
                             std::chrono::duration<double>(due - now).count());
            wr<uint32_t>(c.esp + 4, 0);  // the engine ignores requests below 0x80000000
        }
        return;
    }
    if (g_reposted.cmd && now - g_reposted.due > std::chrono::seconds(1)) g_reposted.cmd = 0;  // (never came)
    const double playing = audio::apu::voice_line_left();
    while (!g_held_lines.empty() && playing <= 0 && now - g_held_lines.front().due > std::chrono::seconds(3) &&
           cheat_setting("VC3_ARCADE_TIMING"))
        g_held_lines.erase(g_held_lines.begin());  // (no requests ran meanwhile: stale)
    if (g_reposted.cmd || g_held_lines.empty() || g_held_lines.front().due > now) return;
    if (!cheat_setting("VC3_ARCADE_TIMING") && playing > 0) return;  // (after the line before ends)
    const uint32_t s = rd<uint32_t>(kSoundState);
    const uint8_t count = rd<uint8_t>(s + 0x5A0);
    if (count >= 0x3F) return;
    const uint8_t w = rd<uint8_t>(s + 0x5B5);
    wr<uint32_t>(s + 0x3A0 + w * 4u, g_held_lines.front().cmd);
    wr<uint8_t>(s + 0x5B5, uint8_t((w + 1) & 0x3F));
    wr<uint8_t>(s + 0x5A0, uint8_t(count + 1));
    if (trace) std::fprintf(stderr, "[sound] voice line %08x started\n", g_held_lines.front().cmd);
    g_reposted = {g_held_lines.front().cmd, now};
    g_held_lines.erase(g_held_lines.begin());
}

// Mission 1's intro at the arcade's pace. The arcade renders the street scene after the map (the police
// lined up, then the camera flight to the bank with Janet's briefing) below 60 fps: ~30 on the street, 39-60
// later (measured from an arcade recording: each of its frames matched to ours by picture). The camera
// moves one step per rendered frame, but Janet's lines after her first follow each other in real time,
// so on the arcade her talk ends while the camera is still on its way (at our 60 she talked ~1.7 s past
// the arcade's point, into the mission title). Here the game's frame interval ([0x1F03F4]+0x6C, which
// fn_00084020 sets: vblanks per frame) is 2 for enough frames to give the arcade's frame rate per part of
// the scene, keyed by frames since the stage was set (the intro starts at the same frame either way: voice
// line 02 at +121). Setting arcade_timing (VC3_ARCADE_TIMING, default off); not in deterministic mode (netplay).
struct IntroPace { int from; double fps; };
constexpr IntroPace kIntroPace[] = {
    {20, 30.5}, {125, 45.0}, {165, 48.0}, {212, 51.0}, {263, 54.0}, {317, 45.0}, {455, 57.0},
    {512, 60.0}, {572, 58.0}, {630, 55.0}, {740, 52.0}, {790, 60.0},
};
void intro_at_arcade_pace() {
    static int last = -1;
    static double owed = 0;  // vblanks behind the arcade's pace
    static bool set = false;
    const uint32_t vid = rd<uint32_t>(0x001F03F4);
    if (vid < 0x10000 || vid >= mem::kRamSize - 0x100) return;
    if (!cheat_setting("VC3_ARCADE_TIMING") || det::g_on) {  // (turned off in the pause menu meanwhile: back to 1)
        if (set) wr<uint32_t>(vid + 0x6C, 1u), set = false;
        g_janet_call_from = -1;
        return;
    }
    const int frame = rd<int32_t>(kStageFrame);
    if (frame == last) return;  // (once a frame: the hook runs per player)
    last = frame;
    const int rel = frame - g_stage_start_frame;
    double fps = 60.0;
    if (g_line_stage.load(std::memory_order_relaxed) == 0 && g_stage_start_frame >= 0 && rel >= 0)
        for (const auto& p : kIntroPace)
            if (rel >= p.from) fps = p.fps;
    if (const int from = g_janet_call_from.load(); from >= 0) {  // mission 2's red corridor (above)
        if (g_line_stage.load(std::memory_order_relaxed) == 1 && frame >= from && frame - from < kJanetCallFrames)
            fps = kJanetCallFps;
        else
            g_janet_call_from = -1;
    }
    if (fps >= 60.0) {
        if (set) wr<uint32_t>(vid + 0x6C, 1u), set = false;
        owed = 0;
        return;
    }
    owed += 60.0 / fps - 1.0;
    const bool two = owed >= 0.5;
    if (two) owed -= 1.0;
    const uint32_t cur = rd<uint32_t>(vid + 0x6C);
    if (cur > 2 || (cur == 2 && !set)) return;  // (the game's own slow-down: leave it)
    wr<uint32_t>(vid + 0x6C, two ? 2u : 1u);
    set = true;
}
}  // namespace

bool guest_hook(Cpu& c, uint32_t entry) {
    switch (entry) {
        case 0x000398c0: {
            // fn_000398C0(fov, aspect, near, far) builds the four frustum planes the game culls
            // objects against (the projection matrix is built separately). In widescreen,
            // widen the culling aspect to the displayed width so objects in the side areas
            // are drawn instead of popping in at the old 4:3 edge.
            static const bool off = std::getenv("VC3_WIDE_CULL") && std::getenv("VC3_WIDE_CULL")[0] == '0';
            const double k = gpu::pgraph::glb::widescreen_factor();
            if (k < 1.0 && !off) {
                const uint32_t arg = c.esp + 8;  // [esp] return address, +4 fov, +8 aspect
                wr<float>(arg, float(double(rd<float>(arg)) / k));
            }
            break;
        }
        case 0x001ac5a4:
            usb_td_walk_guard(c);
            break;
        case 0x001ac698: return usb_cancel_guard(c);
        case 0x001aace1: return usb_cancel_request(c);
        case 0x00022df0: {
            // The aim calibration screen at game start, each frame. A player's Start (bit 0 of their input byte,
            // 0x3DF1C8 + p * 0x224) skips it for them; with Start and the trigger on one button (a mouse or gun
            // set up so: a click starts the game) every shot at the target skipped it instead. Start pressed
            // together with the trigger is no Start here; Start alone still skips.
            g_cal_screen_vb = g_cal_vb;
            const io::CabinetState st = io::state();
            for (int p = 0; p < 2; ++p) {
                const uint32_t in = 0x003DF1C8u + uint32_t(p) * 0x224u;
                if (st.gun[p].trigger && (rd<uint8_t>(in) & 1)) wr<uint8_t>(in, uint8_t(rd<uint8_t>(in) & ~1u));
            }
            break;
        }
        case 0x0007c140:  // set a gun's aim from a GUN ADJUSTMENT table: the calibration screen's result
            aim_calibrated(c);
            break;
        case 0x000282e0: {  // copy the live game settings ([esp+4]: buffer or 0, returns the block)
            // For the backup save and the backup / test-menu code: the real settings, see above.
            const uint32_t ret = rd<uint32_t>(c.esp);
            if (ret == 0x0001e71f || ret == 0x0001e9d5 || ret == 0x0001e9f7 || ret == 0x0001ea0c || ret == 0x000b6d8a ||
                ret == 0x000b6e3e)
                restore_assignments();
            break;
        }
        case 0x000a6b20:  // (dev) from enemy setup (fn_00067c10, ret 0x67d44): its esi = the enemy, +0x38 = its timer,
                          // just scaled by the difficulty (0x1E4AC8[difficulty])
            if (std::getenv("VC3_TRACE_DIFFICULTY") && rd<uint32_t>(c.esp) == 0x00067d44)
                std::fprintf(stderr, "[difficulty] %.2f s: enemy %08x timer %.1f\n", log::uptime(), c.esi, rd_f32(c.esi + 0x38));
            break;
        case 0x000a2580:  // an enemy's hit-area scale ([esp+4] object, [esp+8] float; only called when it isn't 1)
            if (std::getenv("VC3_TRACE_COLLISION"))
                std::fprintf(stderr, "[collision] %.2f s: object %08x scale %.2f\n", log::uptime(), rd<uint32_t>(c.esp + 4),
                             rd_f32(c.esp + 8));
            break;
        case 0x000261a0: subtitles::guest_draw(c); break;  // the game draws the current subtitle picture
        case 0x000b4e52: subtitles::guest_print(c); break;  // the game prints text (formatted, not yet drawn)
        case 0x000b4e92: subtitles::guest_print_done(); break;  // ... and has drawn it
        case 0x0007be20: wide_aim(c); break;  // a gun's aim from its raw position (widescreen shooting)
        case 0x0007ed30:  // player update
            intro_at_arcade_pace();
            catch_up_watchdog();
            weapon_cheat(c);
            free_spent_bullets();  // (before its shot this frame)
            break;
        case 0x000a46a0: {  // a shot hits something; its damage (s8 at +0x6278: the hits this
            // frame) is read right after. VC3_TEST_ONEHIT=1 (testing, not a setting): the most a
            // hit can do, 127 -- every enemy at once, bosses in a few bullets.
            static const bool onehit = std::getenv("VC3_TEST_ONEHIT") != nullptr;
            const uint32_t shot = rd<uint32_t>(c.esp + 4);
            if (std::getenv("VC3_TRACE_HITS"))  // (dev) each hit with the players' aims (widescreen shooting)
                std::fprintf(stderr, "[hit] %.2f s: object %08x, aims P1 x %d y %d, P2 x %d y %d\n", log::uptime(), c.esi,
                             rd<int32_t>(kWeaponBlock + 0x0C), rd<int32_t>(kWeaponBlock + 0x10),
                             rd<int32_t>(kWeaponBlock + kWeaponStride + 0x0C), rd<int32_t>(kWeaponBlock + kWeaponStride + 0x10));
            if (std::getenv("VC3_TRACE_COLLISION") && shot) {  // (dev) hit-area scale
                static std::set<uint32_t> seen_c;
                if (seen_c.insert(shot).second)
                    std::fprintf(stderr, "[collision] %.2f s: object %08x scale %.2f\n", log::uptime(), shot, rd_f32(shot + 0x64DC));
            }
            if (std::getenv("VC3_TRACE_ENEMIES")) {  // (dev) which objects get hit
                static std::set<uint32_t> seen;
                if (seen.insert(c.esi).second)
                    std::fprintf(stderr, "[enemy] hit object %08x hp %d flag156 %d shot %08x\n", c.esi,
                                 c.esi < mem::kRamSize - 0x200 ? rd<int32_t>(c.esi + 0x140) : 0,
                                 c.esi < mem::kRamSize - 0x200 ? rd<uint8_t>(c.esi + 0x156) : 0, shot);
            }
            if (onehit && shot) {
                wr<int8_t>(shot + 0x6278, 127);
                // Bosses have more health than that: the enemy being hit is in the caller's esi,
                // its health an s32 at +0x140 (fn_0005ee40 and the other hit routines): left at 1.
                const uint32_t enemy = c.esi;
                if (enemy >= 0x10000 && enemy < mem::kRamSize - 0x200) {
                    const int32_t hp = rd<int32_t>(enemy + 0x140);
                    if (hp > 1 && hp <= 1000000) wr<int32_t>(enemy + 0x140, 1);
                }
            }
            break;
        }
        case 0x000ae7c0: {  // mission select, each frame ([esp+4]: its data)
            // Start at the final stage: no mission select. Its state machine (data +0: 0 fade in,
            // 1 choose, 2/3 selection animation, 4 done -> the task ends the game's way and its
            // end routine fn_000adbf0 sets the stage from the card in +0x10) is put at "done"
            // with a card chosen; the set-stage hook below makes it the final stage.
            static const bool final_stage = cheat_setting("VC3_CHEAT_FINAL") != 0;
            const uint32_t data = rd<uint32_t>(c.esp + 4);
            if (final_stage && data && (player_in_game(0) || player_in_game(1))) {
                wr<int32_t>(data + 0x10, 1);
                wr<int32_t>(data, 4);
            }
            break;
        }
        case 0x00077c20: {  // set the current stage ([esp+4]; kept in [0x3DDC54])
            sched::anti_starvation(true);  // the game is running (boot's thread setup is done)
            sched::set_game_running();
            // VC3_CHEAT_FINAL: the final stage instead of the chosen mission. Stage table rows
            // at 0x1E4DC0: 0, 1, 2 the three missions, 3 the final stage (fld_stage4a); 9 the
            // attract demo.
            static const bool final_stage = cheat_setting("VC3_CHEAT_FINAL") != 0;
            // VC3_DEV_STAGE=n (testing): play stage n (0-3) whichever mission card is picked.
            if (const char* ds = std::getenv("VC3_DEV_STAGE"); ds && *ds) {
                const int32_t st = rd<int32_t>(c.esp + 4);
                if (st >= 0 && st <= 3 && (player_in_game(0) || player_in_game(1))) wr<int32_t>(c.esp + 4, std::atoi(ds));
            }
            const int32_t stage = rd<int32_t>(c.esp + 4);
            if (final_stage && stage >= 0 && stage <= 2 && (player_in_game(0) || player_in_game(1))) {
                wr<int32_t>(c.esp + 4, 3);
                gpu::pgraph::glb::hide_stale_map();  // not the chosen mission's map over its intro
            }
            {  // for the log: what the game was doing when something went wrong
                const int32_t s = rd<int32_t>(c.esp + 4);
                static const char* const kNames[] = {"mission 1", "mission 2", "mission 3", "final stage"};
                gpu::pgraph::glb::set_stage(s);
                g_line_stage.store(s, std::memory_order_relaxed);
                g_stage_start_frame = rd<int32_t>(kStageFrame);
                std::fprintf(stderr, "[game] %.0f s: %s (frame %d)\n", log::uptime(),
                             s >= 0 && s <= 3 ? kNames[s] : s == 9 ? "attract demo" : "stage", rd<int32_t>(kStageFrame));
            }
            break;
        }
        case 0x00094ff0: train_update(c, 0); break;  // the subway trains (Brand fight area), see above
        case 0x00094e30: train_update(c, 1); break;
        case 0x001123b0:  // the sound engine picks a DSP effects image (bank, index) -- VC3_TRACE_SOUND
            if (std::getenv("VC3_TRACE_SOUND"))
                std::fprintf(stderr, "[sound] vblank %lu sf %d: effects image select %u %u\n", g_vblanks.load(std::memory_order_relaxed),
                             rd<int32_t>(0x003DDC60), rd<uint8_t>(c.esp + 4), rd<uint8_t>(c.esp + 8));
            break;
        case 0x0017e0e4: {  // DSOUND DownloadEffectsImage(ds, image, size, loc, desc) -- VC3_TRACE_SOUND saves each image
            if (!std::getenv("VC3_TRACE_SOUND")) break;
            const uint32_t img = rd<uint32_t>(c.esp + 8), size = rd<uint32_t>(c.esp + 12);
            uint64_t h = 1469598103934665603ull;
            for (uint32_t i = 0; i < size && size < (8u << 20); ++i) h = (h ^ rd<uint8_t>(img + i)) * 1099511628211ull;
            std::fprintf(stderr, "[sound] vblank %lu: DownloadEffectsImage %08x size %u hash %016llx\n",
                         g_vblanks.load(std::memory_order_relaxed), img, size, (unsigned long long)h);
            char name[96];
            std::snprintf(name, sizeof name, "work/dsp_images/%016llx.bin", (unsigned long long)h);
            std::filesystem::create_directories("work/dsp_images");
            if (!std::filesystem::exists(name) && size < (8u << 20))
                if (std::FILE* f = std::fopen(name, "wb")) {
                    std::fwrite(host_ptr(img), 1, size, f);
                    std::fclose(f);
                }
            break;
        }
        case 0x0008ae90:  // an object's "retired" update handler ([esp+4]: the object)
            train_retired(c);
            break;
        case 0x00115f80: {  // the sound thread starts a sequence ([esp+4]) -- VC3_DUMP_VOICES (testing)
            if (!g_dump_voices) break;
            const uint32_t cmd = rd<uint32_t>(c.esp + 4);
            int frame = -1;
            {
                std::lock_guard<std::mutex> lk(g_post_frame_mutex);
                if (auto it = g_post_frame.find(cmd & ~0x40u); it != g_post_frame.end()) frame = it->second;
            }
            audio::apu::set_sequence_tag(cmd, frame);
            break;
        }
        case 0x0010e130: {  // the sound thread runs a request (cmd word in [esp+4]) -- VC3_TRACE_SOUND
            audio::apu::set_request_tag(rd<uint32_t>(c.esp + 4));
            voice_lines_at_arcade_pace(c);
            static const bool trace = std::getenv("VC3_TRACE_SOUND") != nullptr;
            if (!trace) break;
            const uint32_t cmd = rd<uint32_t>(c.esp + 4);
            static std::map<uint32_t, int> seen;
            const int n = ++seen[cmd];
            if (n <= 3 || n % 300 == 0)
                std::fprintf(stderr, "[sound] vblank %lu: run %08x from %06x (x%d)\n", g_vblanks.load(std::memory_order_relaxed),
                             cmd, rd<uint32_t>(c.esp), n);
            break;
        }
        case 0x0010dc10: {  // the sound engine's request post (cmd word in [esp+4]) -- VC3_TRACE_SOUND
            if (g_dump_voices) {  // (testing) the game frame each request was posted at, for VC3_DUMP_VOICES
                std::lock_guard<std::mutex> lk(g_post_frame_mutex);
                g_post_frame[__builtin_bswap32(rd<uint32_t>(c.esp + 4))] = rd<int32_t>(kStageFrame);
            }
            static const bool trace = std::getenv("VC3_TRACE_SOUND") != nullptr;
            if (!trace) break;
            const uint32_t cmd = rd<uint32_t>(c.esp + 4);
            static std::map<std::string, int> seen;
            char b[48];
            std::snprintf(b, sizeof b, "cmd %08x from", cmd);
            std::string key = b;
            for (uint32_t i = 0, n = 0; i < 64 && n < 6; ++i) {  // return addresses on the guest stack
                const uint32_t w = rd<uint32_t>(c.esp + 4 * i);
                if (w >= 0x00011000u && w < 0x001B3000u) {
                    std::snprintf(b, sizeof b, " %06x", w);
                    key += b;
                    ++n;
                }
            }
            const int n = ++seen[key];
            if (n <= 3 || n % 300 == 0)
                std::fprintf(stderr, "[sound] vblank %lu sf %d: %s (x%d)\n", g_vblanks.load(std::memory_order_relaxed), rd<int32_t>(0x003DDC60), key.c_str(), n);
            break;
        }
        case 0x001885ce: {  // DSOUND: wait for a stopping voice ([this+0x12] bit 0x8000) to be off -- VC3_TRACE_APU
            static const bool trace = std::getenv("VC3_TRACE_APU") != nullptr;
            if (!trace) break;
            const uint16_t flags = rd<uint16_t>(c.ecx + 0x12);
            if ((flags & 0x8001) != 0x8001) break;  // nothing to wait for
            std::string chain;
            for (uint32_t i = 0, n = 0; i < 48 && n < 6; ++i) {
                const uint32_t w = rd<uint32_t>(c.esp + 4 * i);
                if (w >= 0x00011000u && w < 0x001B3000u) {
                    char b[12];
                    std::snprintf(b, sizeof b, " %06x", w);
                    chain += b;
                    ++n;
                }
            }
            std::fprintf(stderr, "[dsound] %.2f s: waiting for voice object %08x to stop (flags %04x); from%s\n", log::uptime(),
                         c.ecx, flags, chain.c_str());
            break;
        }
        case 0x0018785e: {  // DSOUND: the 500 ms wait for a stopping voice timed out: forced off -- VC3_TRACE_APU
            static const bool trace = std::getenv("VC3_TRACE_APU") != nullptr;
            if (trace)
                std::fprintf(stderr, "[dsound] %.2f s: voice object %08x never reported off: forced off after 500 ms (flags %04x)\n",
                             log::uptime(), c.ecx, rd<uint16_t>(c.ecx + 0x12));
            break;
        }
        case 0x001878c3:    // DSOUND voice release / voice activate: who calls them (sound tracing)
        case 0x00188ac3: {
            static const bool trace = std::getenv("VC3_TRACE_APU") != nullptr;
            if (!trace) break;
            static std::map<std::string, int> seen;
            std::string chain;
            for (uint32_t i = 0, n = 0; i < 96 && n < 10; ++i) {  // return addresses on the guest stack
                const uint32_t w = rd<uint32_t>(c.esp + 4 * i);
                if (w >= 0x00011000u && w < 0x001B3000u) {
                    char b[12];
                    std::snprintf(b, sizeof b, " %06x", w);
                    chain += b;
                    ++n;
                }
            }
            if (++seen[chain] <= 3 || seen[chain] % 500 == 0)
                std::fprintf(stderr, "[dsound] %s called from:%s (x%d)\n", entry == 0x001878c3 ? "release" : "activate",
                             chain.c_str(), seen[chain]);
            break;
        }
        default: break;
    }
    return false;
}

}  // namespace vc3

