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

namespace vc3::pause {

namespace {
std::atomic<bool> g_active{false};
std::mutex g_m;
bool g_menu = false, g_hold = false;  // (g_m) the two reasons to stand still: the pause menu, a hold
}

bool active() { return g_active.load(std::memory_order_relaxed); }

std::atomic<unsigned> g_resumes{0};
unsigned resumes() { return g_resumes.load(); }

namespace {
void apply(bool paused, const char* why) {  // (g_m held)
    if (paused == active()) return;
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
    apply(g_menu || g_hold, g_hold && !paused ? " (still held)" : "");
}

void hold(bool on) {
    static const bool off = std::getenv("VC3_NO_HOLD") != nullptr;  // (testing)
    if (off) return;
    std::lock_guard lk(g_m);
    g_hold = on;
    apply(g_menu || g_hold, on ? " (held while shaders build)" : "");
}

}  // namespace vc3::pause
