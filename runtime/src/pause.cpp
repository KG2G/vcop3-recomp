#include "pause.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#include "audio/apu.h"
#include "io/outputs.h"
#include "kernel/ke.h"
#include "kernel/ps.h"
#include "log.h"
#include "netplay.h"
#include "scheduler.h"

namespace vc3::pause {

namespace {
std::atomic<bool> g_active{false};
std::mutex g_m;
bool g_menu = false, g_hold = false;  // (g_m) the two reasons to stand still: the pause menu, a hold
}

bool active() { return g_active.load(std::memory_order_relaxed); }
std::atomic<bool> g_menu_open{false};
bool menu_open() { return g_menu_open.load(std::memory_order_relaxed); }

std::atomic<unsigned> g_resumes{0};
unsigned resumes() { return g_resumes.load(); }

namespace {
void apply(bool paused, const char* why) {  // (g_m held)
    if (paused == active()) return;
    if (netplay::in_game()) {
        // Netplay: both games freeze together at the frame the pause reaches the other PC (netplay::sync_frame);
        // the clocks, sound and threads aren't stopped here (that would make this PC's game differ).
        g_active = paused;
        netplay::set_pause_wanted(paused);
        if (!paused) ++g_resumes;
        std::fprintf(stderr, "[pause] %.1f s: %s (netplay)\n", log::uptime(), paused ? "paused" : "resumed");
        return;
    }
    if (paused) {
        kernel::ke::pause_clock(true);  // clocks first: nothing that still runs sees time pass
        g_active = true;
        audio::apu::set_paused(true);
        kernel::ps::pause_threads(true);
    } else {
        kernel::ps::pause_threads(false);
        audio::apu::set_paused(false);
        g_active = false;
        kernel::ke::pause_clock(false);
        ++g_resumes;
    }
    io::outputs::set_paused(paused);
    std::fprintf(stderr, "[pause] %.1f s: %s%s\n", log::uptime(), paused ? "paused" : "resumed", why);
}
}  // namespace

void set(bool paused) {
    std::lock_guard lk(g_m);
    g_menu = paused;
    g_menu_open = paused;
    apply(g_menu || g_hold, g_hold && !paused ? " (still held)" : "");
}

void hold(bool on) {
    static const bool off = std::getenv("VC3_NO_HOLD") != nullptr;  // (testing)
    if (off) return;
    if (netplay::in_game()) return;  // (netplay: the game's own frames wait instead; a stop here would differ between the PCs)
    std::lock_guard lk(g_m);
    g_hold = on;
    apply(g_menu || g_hold, on ? " (held while shaders build)" : "");
    // The start-up hold is over: the game's threads get NT's anti-starvation boost from here on rather than from
    // the first stage (~5 s later). After a long hold (a first launch's shader build) some game threads waited
    // 5.4-5.9 s for a turn until then (every such Windows log), and the crash seen only on those launches --
    // the USB driver's transfers timing out (0.45 s without the driver re-queueing any after the hold), its
    // clean-up then walking a freed descriptor (fn_001ac5a4, "unmapped guest memory 7ffffff8") -- fits that.
    if (!on) sched::anti_starvation(true);
}

}  // namespace vc3::pause
