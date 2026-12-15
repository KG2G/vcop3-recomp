#include "det.h"
#include "gpu/gl_backend.h"
#include "jvs.h"
#include "input.h"
#include "netplay.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <atomic>
#include <chrono>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace vc3 { bool player_in_game(int p); }  // (hooks.cpp)

namespace vc3::io {

static std::mutex g_m;
static CabinetState g_state;

// Live buttons pass straight through as levels (as on real hardware). The one addition: a
// press already let go before the game's next poll (a click shorter than the gap between
// polls) still shows for that one poll, then clears; nothing is ever held back or queued.
struct LiveButton {
    bool down = false;
    bool tap = false, tap_shown = false;
    bool shown() const { return down || tap; }
    void set(int presses, bool now) {
        if (presses > 0 && !now) {
            tap = true;
            tap_shown = false;
        }
        down = now;
    }
    void poll() {  // a poll starts: a tap the last poll showed is done
        if (tap && tap_shown) tap = false;
        else if (tap) tap_shown = true;
    }
};
struct LiveButtons {
    LiveButton trigger[2], pedal[2], change[2], start[2], coin[2];
};
static LiveButtons g_q;

// Timing for the log: polls (gaps between them) and how long a press takes from the input
// event to the game's next poll.
using StatClock = std::chrono::steady_clock;
static StatClock::time_point g_last_poll{}, g_press_waiting{};
static double g_poll_gap_max = 0, g_press_sum = 0, g_press_max = 0;
static unsigned g_press_n = 0;

// Screen position (0..1 across the 640x480 frame) -> raw 16-bit gun channel.
//
// The game converts raw readings to centred "gun units" as
//   ux = floor(raw_x * 640 / 65536) - 320,   uy = 240 - floor(raw_y * 480 / 65536)
// and then maps units to the screen per axis, piecewise-linearly through the
// five GUN ADJUSTMENT points (LEFT/CENTER/RIGHT for x, TOP/CENTER/BOTTOM for y)
// whose targets are the dots at pixels 15.5 / 319.5 / 623.5 and 15.5 / 239.5 /
// 463.5. The factory DEFAULT calibration is skewed (a real gun's sensor), so a
// plain linear mapping lands up to ~60px off. We invert the default table
// instead, so the cursor sits under the mouse with DEFAULT calibration (and a
// fresh calibration done with the mouse reproduces those defaults).
// VC3_GUN_LINEAR=1 switches to the plain linear mapping (ux = px - 320), for
// use with a calibration recorded under it.
namespace {
struct Axis { float px[3]; float unit[3]; };
constexpr Axis kDefX{{15.5f, 319.5f, 623.5f}, {-318.f, -10.f, 242.f}};
constexpr Axis kDefY{{15.5f, 239.5f, 463.5f}, {233.f, 15.f, -204.f}};

float to_unit(const Axis& a, float px) {
    const int i = px < a.px[1] ? 0 : 1;  // segment, extrapolated past the outer dots
    const float t = (px - a.px[i]) / (a.px[i + 1] - a.px[i]);
    return a.unit[i] + t * (a.unit[i + 1] - a.unit[i]);
}

uint16_t to_raw(float v) { return uint16_t(std::clamp(v, 0.0f, 65535.0f)); }
}  // namespace

// Last aim point of each gun on the 640x480 screen (the renderer keeps shot effects there
// inside the 4:3 part in widescreen).
static std::atomic<float> g_aim_px[2][2] = {{320.0f, 240.0f}, {320.0f, 240.0f}};
static void set_aim(GunState& g, float nx, float ny) {
    // The aim point keeps the real place, the widescreen side areas included (aim_extent); the
    // analog value the game reads stays within its 4:3 screen (the side areas reach the game by a hook).
    const float ext = aim_extent() / 640.0f;
    float ex, ey;  // VC3_TEST_GUN_ERROR: a gun that reads off (added past the screen edges' clamp: all stays reachable)
    input::test_gun_error(ex, ey);
    if (ex != 0.0f || ey != 0.0f) {
        nx = std::clamp(nx, -ext, 1.0f + ext) + ex / 640.0f;
        ny = std::clamp(ny, 0.0f, 1.0f) + ey / 480.0f;
    }
    const int gi = &g == &g_state.gun[1] ? 1 : 0;
    g_aim_px[gi][0] = (ex != 0.0f ? nx : std::clamp(nx, -ext, 1.0f + ext)) * 640.0f;
    nx = std::clamp(nx, 0.0f, 1.0f);
    ny = std::clamp(ny, 0.0f, 1.0f);
    g_aim_px[gi][1] = ny * 480.0f;
    static const bool linear = std::getenv("VC3_GUN_LINEAR") != nullptr;
    if (linear) {
        g.x = to_raw(nx * 65535.0f);
        g.y = to_raw(ny * 65535.0f);
        return;
    }
    const float ux = to_unit(kDefX, nx * 640.0f), uy = to_unit(kDefY, ny * 480.0f);
    g.x = to_raw((ux + 320.0f + 0.5f) * 65536.0f / 640.0f);  // centre of the unit's raw bucket
    g.y = to_raw((240.0f - uy + 0.5f) * 65536.0f / 480.0f);
}

// Both guns start aimed at the screen centre.
static const bool g_aim_init = [] {
    for (auto& g : g_state.gun) set_aim(g, 0.5f, 0.5f);
    return true;
}();

// Turbo fire (cheat_turbo 1, the trigger held): polls the trigger has been held (counted per poll); 2 polls pressed,
// 2 released (~15 pulls a second at the game's 60 polls a second), the first one at once. (Shots that went without a
// hit at this pace were the game's bullet pool running out: hooks.cpp free_spent_bullets.) cheat_turbo 2: input.cpp.
static unsigned g_turbo_polls[2] = {0, 0};
static std::atomic<bool> g_single_shot[2] = {false, false};
void set_single_shot_weapon(int p, bool single) { g_single_shot[p & 1] = single; }
bool single_shot_weapon(int p) { return g_single_shot[p & 1]; }
static std::atomic<bool> g_change_taken[2] = {false, false};
void set_change_taken(int p, bool taken) { g_change_taken[p & 1] = taken; }
bool change_taken(int p) { return g_change_taken[p & 1]; }
static bool turbo_on() {
    static const bool on = std::getenv("VC3_CHEAT_TURBO") && std::atoi(std::getenv("VC3_CHEAT_TURBO")) == 1;
    return on;
}
static CabinetState g_det_state;  // (det_latch)
static bool trigger_held(int p) { return det::g_on ? g_det_state.gun[p].trigger : scripted() ? g_state.gun[p].trigger : g_q.trigger[p].shown(); }

// The controls as they are now, taps included (g_m held).
static CabinetState live_state() {
    CabinetState st = g_state;
    if (!scripted())  // (test scripts set exact levels per vblank)
        for (int p = 0; p < 2; ++p) {
            st.gun[p].trigger = g_q.trigger[p].shown();
            st.gun[p].pedal = g_q.pedal[p].shown();
            st.gun[p].change = g_q.change[p].shown();
            st.gun[p].start = g_q.start[p].shown();
            st.coin[p] = g_q.coin[p].shown();
        }
    return st;
}

CabinetState state() {
    std::lock_guard lk(g_m);
    CabinetState st = det::g_on ? g_det_state : live_state();
    if (turbo_on())
        for (int p = 0; p < 2; ++p)
            if (st.gun[p].trigger && g_single_shot[p] && g_turbo_polls[p] > 0) st.gun[p].trigger = (g_turbo_polls[p] - 1) % 4 < 2;
    return st;
}

std::atomic<unsigned long long> g_polls{0};
unsigned long long poll_count() { return g_polls.load(); }

std::string timing_report() {
    std::lock_guard lk(g_m);
    char buf[160];
    std::snprintf(buf, sizeof buf, "longest gap between polls %.0f ms; press to game avg %.0f ms, worst %.0f ms (%u presses)",
                  g_poll_gap_max, g_press_n ? g_press_sum / g_press_n : 0.0, g_press_max, g_press_n);
    g_poll_gap_max = g_press_sum = g_press_max = 0;
    g_press_n = 0;
    return buf;
}

// Deterministic mode: once per vblank (a det event) the controls are latched for the game; a tap shows in
// that one frame. Netplay: both PCs' controls for the frame are agreed on first (netplay::sync_frame).
static float g_det_px[2][2] = {{320.0f, 240.0f}, {320.0f, 240.0f}};  // (the aim points latched with them)

static PadFrame det_local(int p) {  // (g_m held) this PC's controls for player p, as a frame
    PadFrame f;
    const GunState& g = g_state.gun[p];
    f.x = g.x;
    f.y = g.y;
    f.px = int16_t(std::clamp(std::lround(g_aim_px[p][0].load() * 4.0f), -32767L, 32767L));
    f.py = int16_t(std::clamp(std::lround(g_aim_px[p][1].load() * 4.0f), -32767L, 32767L));
    const bool live = !scripted();
    auto take = [&](LiveButton& b, bool scripted_level, uint8_t bit) {
        if (live ? b.shown() : scripted_level) f.bits |= bit;
        b.tap = false;
    };
    take(g_q.trigger[p], g.trigger, kPadTrigger);
    take(g_q.pedal[p], g.pedal, kPadPedal);
    take(g_q.change[p], g.change, kPadChange);
    take(g_q.start[p], g.start, kPadStart);
    take(g_q.coin[p], g_state.coin[p], kPadCoin);
    if (g.offscreen) f.bits |= kPadOffscreen;
    if (g_state.test) f.bits |= kPadTest;
    if (p == 0 && g_state.service) f.bits |= kPadService;
    if (netplay::pause_wanted()) {  // (netplay pause menu: this player presses nothing meanwhile)
        f.bits &= kPadOffscreen;
        f.flags |= kPadFlagPause;
    }
    return f;
}

void det_latch(uint64_t frame) {
    PadFrame f[2];
    {
        std::lock_guard lk(g_m);
        f[0] = det_local(0);
        f[1] = det_local(1);
    }
    if (netplay::sync_active()) {
        // This PC's player plays with this PC's Player 1 controls, whichever side they took.
        const int me = netplay::my_player();
        if (me == 1) f[1] = f[0];
        f[me ^ 1] = PadFrame{};
        netplay::sync_frame(frame, f);  // (waits for the other player's)
    }
    if (netplay::sync_active()) {
        // Netplay: both players start in the game without pressing Start -- pressed for each player not in yet,
        // a tap every 20 frames (on the agreed frames and the game's own state: the same on both PCs), until
        // both have been in together. (After that, Start is theirs again: no continue by itself after a game over.)
        static bool both_in = false;
        if (!both_in) {
            if (player_in_game(0) && player_in_game(1)) both_in = true;
            else if (frame % 20 < 4)
                for (int p = 0; p < 2; ++p)
                    if (!player_in_game(p)) f[p].bits |= kPadStart;
        }
    }
    std::lock_guard lk(g_m);
    CabinetState st;
    for (int p = 0; p < 2; ++p) {
        GunState& g = st.gun[p];
        g.x = f[p].x;
        g.y = f[p].y;
        g.trigger = f[p].bits & kPadTrigger;
        g.pedal = f[p].bits & kPadPedal;
        g.change = f[p].bits & kPadChange;
        g.start = f[p].bits & kPadStart;
        g.offscreen = f[p].bits & kPadOffscreen;
        st.coin[p] = f[p].bits & kPadCoin;
        g_det_px[p][0] = f[p].px / 4.0f;
        g_det_px[p][1] = f[p].py / 4.0f;
    }
    // TEST / SERVICE: the host's in netplay (whichever player it is), else this PC's.
    uint8_t cab = uint8_t(f[0].bits | f[1].bits);
    if (netplay::sync_active()) cab = f[netplay::is_host() ? netplay::my_player() : netplay::my_player() ^ 1].bits;
    st.test = cab & kPadTest;
    st.service = cab & kPadService;
    g_det_state = st;
}

void begin_poll() {
    ++g_polls;
    std::lock_guard lk(g_m);
    const auto now = StatClock::now();
    if (g_last_poll.time_since_epoch().count())
        g_poll_gap_max = std::max(g_poll_gap_max, std::chrono::duration<double, std::milli>(now - g_last_poll).count());
    g_last_poll = now;
    if (g_press_waiting.time_since_epoch().count()) {
        const double ms = std::chrono::duration<double, std::milli>(now - g_press_waiting).count();
        g_press_sum += ms;
        g_press_max = std::max(g_press_max, ms);
        ++g_press_n;
        g_press_waiting = {};
    }
    for (int p = 0; p < 2; ++p) {
        g_turbo_polls[p] = trigger_held(p) ? g_turbo_polls[p] + 1 : 0;
        if (det::g_on) continue;  // (taps are latched per frame instead: det_latch)
        g_q.trigger[p].poll();
        g_q.pedal[p].poll();
        g_q.change[p].poll();
        g_q.start[p].poll();
        g_q.coin[p].poll();
    }
}


namespace {
struct ScriptEvent {
    uint64_t at;
    std::string action;
    float a = 0, b = 0;
    int press = -1;  // -1 tap, 1 down, 0 up
};
std::vector<ScriptEvent> load_script() {
    std::vector<ScriptEvent> ev;
    const char* path = std::getenv("VC3_INPUT_SCRIPT");
    if (!path) return ev;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        ScriptEvent e;
        std::string arg;
        ss >> e.at >> e.action;
        if (e.action.rfind("aim", 0) == 0) ss >> e.a >> e.b;
        else if (ss >> arg) e.press = arg == "down" ? 1 : 0;
        if (e.press == -1 && e.action.rfind("aim", 0) != 0) {  // tap: expand into down + up
            ScriptEvent up = e;
            e.press = 1;
            up.press = 0;
            up.at += 4;
            ev.push_back(e);
            ev.push_back(up);
            continue;
        }
        ev.push_back(e);
    }
    std::fprintf(stderr, "[input] loaded %zu scripted events\n", ev.size());
    return ev;
}
}  // namespace

void note_test(bool down);  // (below: remembers when TEST went down)

void script_tick(uint64_t vblank) {
    static std::vector<ScriptEvent> events = load_script();
    if (events.empty()) return;
    std::lock_guard lk(g_m);
    // "offscreen" like a real gun (and the live reload): the screen sensor 3 vblanks ahead of
    // the trigger when pressing, the trigger let go 3 vblanks before the sensor comes back.
    static uint64_t trig_at[2] = {0, 0}, back_at[2] = {0, 0};
    for (int p = 0; p < 2; ++p) {
        if (trig_at[p] == vblank) g_state.gun[p].trigger = true;
        if (back_at[p] == vblank) g_state.gun[p].offscreen = false;
    }
    for (const auto& e : events) {
        if (e.at != vblank) continue;
        const bool down = e.press == 1;
        const std::string& a = e.action;
        const int p = a.back() == '2' ? 1 : 0;
        auto& g = g_state.gun[p];
        if (a.rfind("aim", 0) == 0) set_aim(g, e.a, e.b);
        else if (a.rfind("coin", 0) == 0) g_state.coin[p] = down;
        else if (a.rfind("start", 0) == 0) g.start = down;
        else if (a.rfind("trigger", 0) == 0) g.trigger = down;
        else if (a.rfind("away", 0) == 0) g.offscreen = down;  // aimed off screen, trigger untouched
        else if (a.rfind("offscreen", 0) == 0) {
            if (down) {
                g.offscreen = true;
                trig_at[p] = vblank + 3;
            } else {
                g.trigger = false;
                trig_at[p] = 0;
                back_at[p] = vblank + 3;
            }
        }
        else if (a.rfind("pedal", 0) == 0) g.pedal = down;
        else if (a.rfind("change", 0) == 0) g.change = down;
        else if (a == "test") note_test(down), g_state.test = down;
        else if (a == "service") g_state.service = down;
        std::fprintf(stderr, "[input] vblank %llu: %s %s\n", (unsigned long long)vblank, a.c_str(),
                     a.rfind("aim", 0) == 0 ? "" : (down ? "down" : "up"));
    }
}

void set_player(int p, float x, float y, bool offscreen) {
    std::lock_guard lk(g_m);
    GunState& g = g_state.gun[p & 1];
    set_aim(g, x / 640.0f, y / 480.0f);
    g.offscreen = offscreen;
}
void set_button(int p, Button b, int presses, bool down, long long press_event_ns, long long now_ns) {
    std::lock_guard lk(g_m);
    const int i = p & 1;
    LiveButton* q[] = {&g_q.trigger[i], &g_q.pedal[i], &g_q.change[i], &g_q.start[i], &g_q.coin[i]};
    q[b]->set(presses, down);
    if (presses > 0 && press_event_ns) {  // input event -> now, then now -> the next poll
        const auto age = std::chrono::nanoseconds(std::max<long long>(0, now_ns - press_event_ns));
        if (!g_press_waiting.time_since_epoch().count()) g_press_waiting = StatClock::now() - age;
    }
}
std::atomic<long long> g_test_press_ns{0};  // when TEST last went down (steady clock)
void note_test(bool down) {
    if (down && !g_state.test)
        g_test_press_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
bool test_pressed_within(double seconds) {
    const long long t = g_test_press_ns.load();
    const long long now = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    return t && double(now - t) / 1e9 < seconds;
}
void set_test_service(bool test, bool service) {
    std::lock_guard lk(g_m);
    note_test(test);
    g_state.test = test;
    g_state.service = service;
}
bool scripted() { return std::getenv("VC3_INPUT_SCRIPT") != nullptr; }

static std::atomic<int> g_wide_aim{-1};  // -1: from VC3_WIDE_AIM
void set_wide_aim(bool on) { g_wide_aim = on; }
float aim_extent() {
    if (g_wide_aim < 0) g_wide_aim = !(std::getenv("VC3_WIDE_AIM") && !std::strcmp(std::getenv("VC3_WIDE_AIM"), "0"));
    const double k = gpu::pgraph::glb::widescreen_factor();  // 4:3 width / picture width (1: no widescreen)
    return !g_wide_aim || k >= 0.999 ? 0.0f : float(320.0 / k - 320.0);
}

void shot_point(int gun, float& x, float& y) {
    aim_point(gun, x, y);
    float dx, dy;
    input::calibration_offset(gun & 1, dx, dy);
    x += dx;
    y += dy;
}
void aim_point(int gun, float& x, float& y) {
    if (det::g_on) {  // (what the game was given this frame: the same on both PCs in netplay)
        std::lock_guard lk(g_m);
        x = g_det_px[gun & 1][0];
        y = g_det_px[gun & 1][1];
        return;
    }
    x = g_aim_px[gun & 1][0].load(std::memory_order_relaxed);
    y = g_aim_px[gun & 1][1].load(std::memory_order_relaxed);
}

}  // namespace vc3::io
