#include "det.h"
#include "gpu/gl_backend.h"
#include "gpu/nv2a.h"
#include "gpu/frame_match.h"
#include "jvs.h"
#include "input.h"
#include "netplay.h"
#include "game_state.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
        if (!netplay::pause_from_peer()) f.flags |= kPadFlagPause;  // (a menu the other player's pause opened: theirs)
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
    uint64_t at = 0;
    std::string action;
    float a = 0, b = 0;
    int press = -1;  // -1 tap, 1 down, 0 up
};
// Event-based scripts (any line with "+N", "wait", "repeat", "until", "log", "shot" or "quit"): steps run in
// order, each after the one before it.
struct Step {
    enum Kind { kAct, kWait, kRepeat, kUntil, kLog, kShot, kQuit, kFast, kPerf, kMatch } kind = kAct;
    bool absolute = false;  // kAct: at vblank ev.at (not before); else delay vblanks after the step before
    uint64_t delay = 0;
    ScriptEvent ev;
    std::vector<std::string> conds;  // kWait / kUntil: all true
    uint64_t timeout = 0;            // kWait / kUntil (vblanks, 0 none): the script fails, the game quits
    std::string text;                // kLog / kShot / kPerf ("start NAME" / "stop") / kFast (the factor)
    size_t match = 0;                // kUntil: its repeat
    int line = 0;
};
std::vector<ScriptEvent> g_events;  // frame-numbered scripts (every line "<vblank> <action>")
std::vector<Step> g_steps;
std::atomic<bool> g_script_quit{false};
std::atomic<unsigned> g_shot_requests{0};
std::string g_shot_name;
std::mutex g_shot_m;

bool parse_action(std::istringstream& ss, ScriptEvent& e) {
    std::string arg;
    if (!(ss >> e.action)) return false;
    if (e.action.rfind("aim", 0) == 0) ss >> e.a >> e.b;
    else if (ss >> arg) e.press = arg == "down" ? 1 : 0;
    return true;
}

void load_script() {
    const char* path = std::getenv("VC3_INPUT_SCRIPT");
    if (!path) return;
    std::ifstream f(path);
    std::vector<std::string> lines;
    bool steps = false;
    for (std::string line; std::getline(f, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(line);
        std::istringstream ss(line);
        std::string w;
        ss >> w;
        if (!w.empty() && (w[0] == '+' || w == "wait" || w == "repeat" || w == "until" || w == "log" || w == "shot" ||
                           w == "quit" || w == "fast" || w == "perf" || w == "match"))
            steps = true;
    }
    std::vector<size_t> open;  // repeats waiting for their until
    for (size_t n = 0; n < lines.size(); ++n) {
        const std::string& line = lines[n];
        std::istringstream ss(line);
        std::string w;
        if (!(ss >> w) || w[0] == '#') continue;
        if (!steps) {  // frame-numbered: as always
            ScriptEvent e;
            std::istringstream ls(line);
            ls >> e.at;
            if (!parse_action(ls, e)) continue;
            if (e.press == -1 && e.action.rfind("aim", 0) != 0) {  // tap: expand into down + up
                ScriptEvent up = e;
                e.press = 1;
                up.press = 0;
                up.at += 4;
                g_events.push_back(e);
                g_events.push_back(up);
                continue;
            }
            g_events.push_back(e);
            continue;
        }
        Step st;
        st.line = int(n + 1);
        if (w[0] == '+' || std::isdigit(static_cast<unsigned char>(w[0]))) {  // a time ahead of a command
            std::string k;
            const std::streampos rest = ss.tellg();
            if ((ss >> k) && (k == "wait" || k == "until" || k == "repeat" || k == "log" || k == "shot" || k == "quit" ||
                              k == "fast" || k == "perf" || k == "match")) {
                Step pause;  // (a step doing nothing at that time)
                pause.line = st.line;
                if (w[0] == '+') pause.delay = std::strtoull(w.c_str() + 1, nullptr, 10);
                else pause.absolute = true, pause.ev.at = std::strtoull(w.c_str(), nullptr, 10);
                pause.ev.action = "nop";
                pause.ev.press = 0;
                g_steps.push_back(pause);
                w = k;
            } else {
                ss.clear();
                ss.seekg(rest);
            }
        }
        if (w == "wait" || w == "until") {
            st.kind = w == "wait" ? Step::kWait : Step::kUntil;
            for (std::string c; ss >> c;) {
                if (c == "timeout") ss >> st.timeout;
                else st.conds.push_back(c);
            }
            if (st.kind == Step::kUntil) {
                if (open.empty()) {
                    std::fprintf(stderr, "[script] line %d: until without repeat (ignored)\n", st.line);
                    continue;
                }
                st.match = open.back();
                open.pop_back();
            }
        } else if (w == "repeat") {
            st.kind = Step::kRepeat;
            open.push_back(g_steps.size());
        } else if (w == "log" || w == "shot" || w == "fast" || w == "perf" || w == "match") {
            st.kind = w == "log" ? Step::kLog : w == "shot" ? Step::kShot : w == "fast" ? Step::kFast : w == "perf" ? Step::kPerf
                                                                                                   : Step::kMatch;
            std::getline(ss >> std::ws, st.text);
        } else if (w == "quit") {
            st.kind = Step::kQuit;
        } else {  // an action: "+N action", "N action" (at vblank N) or "action" (at once)
            std::istringstream ls(line);
            if (w[0] == '+') {
                st.delay = std::strtoull(w.c_str() + 1, nullptr, 10);
                ls >> w;
            } else if (std::isdigit(static_cast<unsigned char>(w[0]))) {
                st.absolute = true;
                st.ev.at = std::strtoull(w.c_str(), nullptr, 10);
                ls >> w;
            } else {
                ls.str(line);
            }
            if (!parse_action(ls, st.ev)) continue;
        }
        g_steps.push_back(st);
    }
    for (size_t r : open) std::fprintf(stderr, "[script] line %d: repeat without until (runs once)\n", g_steps[r].line);
    if (steps) std::fprintf(stderr, "[input] loaded %zu script steps (event-based)\n", g_steps.size());
    else std::fprintf(stderr, "[input] loaded %zu scripted events\n", g_events.size());
}
}  // namespace

void note_test(bool down);  // (below: remembers when TEST went down)

namespace {
// "offscreen" like a real gun (and the live reload): the screen sensor 3 vblanks ahead of
// the trigger when pressing, the trigger let go 3 vblanks before the sensor comes back.
uint64_t g_trig_at[2] = {0, 0}, g_back_at[2] = {0, 0};
std::vector<ScriptEvent> g_pending;  // taps' releases (event-based scripts)

void apply(const ScriptEvent& e, uint64_t vblank, bool log) {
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
            g_trig_at[p] = vblank + 3;
        } else {
            g.trigger = false;
            g_trig_at[p] = 0;
            g_back_at[p] = vblank + 3;
        }
    }
    else if (a.rfind("pedal", 0) == 0) g.pedal = down;
    else if (a.rfind("change", 0) == 0) g.change = down;
    else if (a == "test") note_test(down), g_state.test = down;
    else if (a == "service") g_state.service = down;
    if (log)
        std::fprintf(stderr, "[input] vblank %llu: %s %s\n", (unsigned long long)vblank, a.c_str(),
                     a.rfind("aim", 0) == 0 ? "" : (down ? "down" : "up"));
}

// All of a wait's conditions ("vblank>=N" here, the rest from the game's memory).
// "elapsed>=N": N vblanks since the wait (or the until's repeat) began.
bool conds_true(const Step& st, uint64_t vblank, uint64_t from, std::string& err) {
    for (const std::string& c : st.conds) {
        for (const char* k : {"vblank", "elapsed"}) {
            const size_t kl = std::strlen(k);
            if (c.rfind(k, 0) != 0) continue;
            const bool ge = c.compare(kl, 2, ">=") == 0;
            const uint64_t n = std::strtoull(c.c_str() + kl + (ge ? 2 : 1), nullptr, 10);
            const uint64_t v = k[0] == 'v' ? vblank : vblank - from;
            if (!(ge ? v >= n : v == n)) return false;
            goto next;
        }
        if (c.rfind("picture", 0) == 0) {  // picture>=N: the last picture matched a "match" one N percent
            const bool ge = c.compare(7, 2, ">=") == 0;
            if (!ge) {
                err = "use picture>=N";
                return false;
            }
            if (gpu::match::score() < std::atoi(c.c_str() + 9)) return false;
            continue;
        }
        if (!game::condition(c, &err)) return false;
        if (!err.empty()) return false;
    next:;
    }
    return true;
}

std::string joined(const std::vector<std::string>& v) {
    std::string s;
    for (const auto& c : v) s += (s.empty() ? "" : " ") + c;
    return s;
}

void run_steps(uint64_t vblank) {
    static size_t at = 0;
    static uint64_t anchor = 0, wait_from = 0;
    static bool waiting = false;
    static std::map<size_t, uint64_t> repeat_from;
    for (auto it = g_pending.begin(); it != g_pending.end();) {
        if (it->at <= vblank) {
            apply(*it, vblank, true);
            it = g_pending.erase(it);
        } else {
            ++it;
        }
    }
    auto fail = [&](const Step& st, const std::string& why) {
        std::fprintf(stderr, "[script] FAILED line %d at vblank %llu: %s\n", st.line, (unsigned long long)vblank, why.c_str());
        at = g_steps.size();
        gpu::match::report();
        g_script_quit = true;
    };
    for (int budget = 0; at < g_steps.size() && budget < 10000; ++budget) {
        const Step& st = g_steps[at];
        switch (st.kind) {
            case Step::kAct: {
                const uint64_t due = st.absolute ? st.ev.at : anchor + st.delay;
                if (vblank < due) return;
                ScriptEvent e = st.ev;
                if (e.action.rfind("aim", 0) != 0)  // a button: an earlier tap's release no longer comes
                    g_pending.erase(std::remove_if(g_pending.begin(), g_pending.end(),
                                                   [&](const ScriptEvent& u) { return u.action == e.action; }),
                                    g_pending.end());
                if (e.press == -1 && e.action.rfind("aim", 0) != 0) {  // tap
                    e.press = 1;
                    ScriptEvent up = e;
                    up.press = 0;
                    // (fast outside deterministic mode: held as long in game time, the vblanks outrun the game)
                    up.at = vblank + 4 * uint64_t(det::g_on ? 1 : gpu::script_fast());
                    g_pending.push_back(up);
                }
                if (e.action != "nop") apply(e, vblank, e.action.rfind("aim", 0) != 0);
                anchor = vblank;
                ++at;
                break;
            }
            case Step::kWait:
            case Step::kUntil: {
                if (!waiting) waiting = true, wait_from = vblank;
                std::string err;
                const uint64_t from = st.kind == Step::kUntil ? repeat_from[st.match] : wait_from;
                const bool ok = conds_true(st, vblank, from, err);
                if (!err.empty()) return fail(st, err);
                if (ok) {
                    std::fprintf(stderr, "[script] vblank %llu: %s %s: done after %llu vblanks\n", (unsigned long long)vblank,
                                 st.kind == Step::kWait ? "wait" : "until", joined(st.conds).c_str(),
                                 (unsigned long long)(vblank - from));
                    waiting = false;
                    anchor = vblank;
                    ++at;
                    break;
                }
                if (st.timeout && vblank - from >= st.timeout) {
                    waiting = false;
                    return fail(st, (st.kind == Step::kWait ? "wait " : "until ") + joined(st.conds) + " timed out after " +
                                        std::to_string(st.timeout) + " vblanks");
                }
                if (st.kind == Step::kWait) return;
                waiting = false;  // until: the loop again
                at = st.match + 1;
                if (at == g_steps.size() || &g_steps[at] == &st) return;  // (an empty loop: check again next vblank)
                break;
            }
            case Step::kRepeat:
                repeat_from[at] = vblank;
                ++at;
                break;
            case Step::kLog:
                std::fprintf(stderr, "[script] vblank %llu: %s\n", (unsigned long long)vblank, st.text.c_str());
                ++at;
                break;
            case Step::kShot: {
                request_shot(st.text);
                std::fprintf(stderr, "[script] vblank %llu: shot %s\n", (unsigned long long)vblank, st.text.c_str());
                ++at;
                break;
            }
            case Step::kMatch: {
                std::vector<std::string> files;
                std::istringstream fs(st.text);
                for (std::string f; fs >> f;) files.push_back(f);
                if (!gpu::match::load(files)) return fail(st, "match: a picture can't be read");
                ++at;
                break;
            }
            case Step::kFast: {
                const int f = st.text == "off" ? 1 : std::max(1, std::atoi(st.text.c_str()));
                gpu::set_script_fast(f);
                std::fprintf(stderr, "[script] vblank %llu: fast %s\n", (unsigned long long)vblank, f > 1 ? st.text.c_str() : "off");
                ++at;
                break;
            }
            case Step::kPerf: {
                static std::string name;
                if (st.text.rfind("start", 0) == 0) {
                    name = st.text.size() > 6 ? st.text.substr(6) : "";
                    gpu::perf_mark();
                    std::fprintf(stderr, "[script] vblank %llu: perf start %s\n", (unsigned long long)vblank, name.c_str());
                } else {
                    std::fprintf(stderr, "[script] vblank %llu: perf %s: %s\n", (unsigned long long)vblank, name.c_str(),
                                 gpu::perf_since_mark().c_str());
                }
                ++at;
                break;
            }
            case Step::kQuit:
                std::fprintf(stderr, "[script] vblank %llu: quit\n", (unsigned long long)vblank);
                gpu::match::report();
                g_script_quit = true;
                at = g_steps.size();
                return;
        }
    }
}
}  // namespace

void script_tick(uint64_t vblank) {
    static const bool loaded = (load_script(), true);
    (void)loaded;
    if (g_events.empty() && g_steps.empty()) return;
    std::lock_guard lk(g_m);
    for (int p = 0; p < 2; ++p) {
        if (g_trig_at[p] == vblank) g_state.gun[p].trigger = true;
        if (g_back_at[p] == vblank) g_state.gun[p].offscreen = false;
    }
    if (!g_steps.empty()) return run_steps(vblank);
    for (const auto& e : g_events)
        if (e.at == vblank) apply(e, vblank, true);
}

void request_shot(const std::string& name) {
    {
        std::lock_guard lk(g_shot_m);
        g_shot_name = name;
    }
    g_shot_requests.fetch_add(1);
}
bool script_quit() { return g_script_quit.load(); }
bool script_shot(std::string& name) {
    static unsigned taken = 0;
    if (g_shot_requests.load() == taken) return false;
    taken = g_shot_requests.load();
    std::lock_guard lk(g_shot_m);
    name = g_shot_name;
    return true;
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
