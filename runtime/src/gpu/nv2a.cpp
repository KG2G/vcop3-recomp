#include "det.h"
#include "log.h"
#include "io/jvs.h"
#include "gpu/frame_match.h"
#include "io/input.h"
#ifdef VC3_HAVE_VULKAN
#include "gpu/vk_present.h"
#include "gpu/gl_device.h"
#endif
#include "nv2a.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <deque>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>
#include <vector>

#include <epoxy/gl.h>

#include "gpu/gl_backend.h"
#include "gpu/pgraph.h"
#include "gpu/device.h"
#include "io/input.h"
#include "platform.h"
#include "pause.h"
namespace vc3::gpu::pgraph::glb { uint64_t draw_count(); }
#include "gpu/timed_device.h"
#include "pause_menu.h"
#include "subtitles.h"
#include "scheduler.h"
#include "gpu/crosshair_image.h"
#include "io/jvs.h"
#include "kernel/ke.h"
#include "mmio.h"
#include "profiler.h"
#include <immintrin.h>
#include "vc3/helpers.h"
#include "vc3/memory.h"

namespace vc3::gpu {

// VC3_FAST_UNTIL (testing): set when fast-forward should end early (VC3_FAST_STOP_FRAME, hooks.cpp).
std::atomic<bool> g_fast_stop{false};
std::atomic<bool> g_fast_hold{false};  // the fast-forward key is held (set_fast_forward)
std::atomic<int> g_script_fast{1};     // an input script's "fast N" (set_script_fast)
std::atomic<u64> g_perf_frames{0}, g_perf_over20{0}, g_perf_over33{0}, g_perf_sum_us{0}, g_perf_worst_us{0};  // (perf_mark)
std::atomic<int> g_scene_fast{0};      // a scene the arcade catches up on: frame clock this many times faster (hooks.cpp)

namespace {

using Clock = std::chrono::steady_clock;

constexpr u32 kBase = 0xFD000000;
constexpr u32 kRaminSize = 0x100000;
constexpr u32 kRaminRamOffset = mem::kRamSize - kRaminSize;  // PRAMIN = top 1 MiB of RAM
constexpr u32 kIrqVector = 0x33;                              // IRQ 3

// Block offsets
constexpr u32 PMC = 0x000000, PBUS = 0x001000, PFIFO = 0x002000, PTIMER = 0x009000, PFB = 0x100000,
              PGRAPH = 0x400000, PCRTC = 0x600000, PRMCIO = 0x601000, PRAMDAC = 0x680000, PRAMIN = 0x700000,
              USER = 0x800000;

bool trace() {
    static const bool on = std::getenv("VC3_TRACE_GPU") != nullptr;
    return on;
}

struct Subchannel {
    u32 handle = 0, instance = 0, cls = 0;
};

struct State {
    std::recursive_mutex m;
    std::condition_variable_any cv;
    std::unordered_map<u32, u32> regs;  // generic register file, keyed by offset from kBase

    // PMC / PCRTC / PGRAPH interrupt state
    u32 pmc_intr = 0, pmc_intr_en = 0;
    u32 pcrtc_intr = 0, pcrtc_intr_en = 0, pcrtc_start = 0;
    u32 pgraph_intr = 0, pgraph_intr_en = 0;
    // PGRAPH FIFO access (0x400720 bit 0). D3D's interrupt handler clears it on entry
    // and sets it again when it's done with a trapped method; the pusher stays
    // stalled until then, not just until the interrupt bit is acknowledged.
    bool fifo_access = true;
    bool irq_raised = false;

    // Channel 0 (the only one D3D uses)
    // Push buffer pointers: shared between the CPU (registers) and the GPU thread,
    // which renders without holding `m` so register access never waits on rendering.
    std::atomic<u32> dma_put{0}, dma_get{0}, ref{0};
    // CACHE1_DMA_SUBROUTINE: return offset | 1 while a push-buffer `call` is active.
    // D3D reads it to locate the GPU when DMA_GET points into a called sub-buffer.
    std::atomic<u32> subroutine{0};
    std::array<Subchannel, 8> sub{};
    std::vector<u32> call_stack;

    // Kelvin (NV097) method state, captured for the renderer
    std::array<u32, 0x2000 / 4> kelvin{};
    u32 semaphore_offset = 0, report_value = 0;
    u32 flip_read = 0, flip_write = 0, flip_modulo = 0;

    std::mutex counts_m;                                 // guards method_counts (trace only)
    std::map<std::pair<u32, u32>, u64> method_counts;  // (class, method) -> count
    u64 frames = 0;
    std::atomic<u64> flips{0};
} g;

const Clock::time_point g_epoch = Clock::now();

u32 ram32(u32 phys) { return rd<u32>(phys & (mem::kRamSize - 1)); }
u32 ramin32(u32 off) { return rd<u32>(kRaminRamOffset + (off & (kRaminSize - 1))); }

// ------------------------------------------------------------------ interrupts
void update_irq() {
    if (g.pcrtc_intr & g.pcrtc_intr_en) g.pmc_intr |= 1u << 24; else g.pmc_intr &= ~(1u << 24);
    if (g.pgraph_intr & g.pgraph_intr_en) g.pmc_intr |= 1u << 12; else g.pmc_intr &= ~(1u << 12);
    // Level-triggered: deliver while asserted (deliveries are deduplicated), so a
    // cause that appears while the ISR is running is not lost.
    const bool active = (g.pmc_intr & 0x7FFFFFFF) && (g.pmc_intr_en & 1);
    if (active) kernel::ke::raise_interrupt(kIrqVector);
    g.irq_raised = active;
}

// ------------------------------------------------------------------ objects
// DMA object in RAMIN: w0 = class/flags (adjust in bits 20-31), w1 = limit, w2 = frame | flags.
u32 dma_base(u32 instance_off) {
    if (!instance_off) return 0;
    const u32 w0 = ramin32(instance_off), w2 = ramin32(instance_off + 8);
    return (w2 & 0xFFFFF000u) + ((w0 >> 20) & 0xFFF);
}

// RAMHT lookup (PFIFO_RAMHT at 0x2210: base in bits 4-8 (x4 KiB), size in bits 16-17 (4 KiB << n)).
u32 ramht_lookup(u32 handle) {
    const u32 reg = g.regs[PFIFO + 0x210];
    const u32 base = ((reg >> 4) & 0x1F) << 12;
    const u32 size = 0x1000u << ((reg >> 16) & 3);
    const u32 bits = __builtin_ctz(size) - 1;  // entries are 8 bytes
    u32 hash = 0;
    for (u32 h = handle; h; h >>= bits) hash ^= h & ((1u << bits) - 1);
    // channel 0: no channel term
    u32 e = base + hash * 8;
    if (ramin32(e) != handle) {
        for (u32 o = base; o < base + size; o += 8)
            if (ramin32(o) == handle) { e = o; break; }
    }
    if (ramin32(e) != handle) {
        std::fprintf(stderr, "[nv2a] RAMHT: handle %08x not found\n", handle);
        return 0;
    }
    return (ramin32(e + 4) & 0xFFFF) << 4;
}
// VC3_TRACE_HITCH=1: frame times as the display sees them (vblanks at which the
// picture changed: a new display buffer, or a new frame written into it). Logs every frame longer than
// 20 ms with what happened meanwhile, and a summary every 5 s.
extern std::atomic<u64> g_gpu_busy_total_ns;
extern std::atomic<u64> g_gpu_wait_ns;
// Without it, the log still gets a performance line every minute and frames over 100 ms
// (the first 50), for bug reports.
void note_frame_light() {
    static auto last = Clock::now(), report = Clock::now();
    static u64 n = 0, over20 = 0, over33 = 0, logged = 0;
    static double worst = 0, sum = 0;
    const auto now = Clock::now();
    // What the program did meanwhile (for the minute line on slow frames): GPU-thread time, shader
    // builds, file reads, the longest guest-lock hold.
    static u64 last_busy = g_gpu_busy_total_ns.load(), last_io = sched::g_io_ns.load(), last_sn = 0, last_sns = 0;
    static u64 minute_busy0 = g_gpu_busy_total_ns.load();
    static u64 slow_n = 0, slow_shaders = 0;
    static double slow_ms = 0, slow_busy = 0, slow_shader_ms = 0, slow_io = 0, slow_hold = 0;
    static int slow_hold_prio = 0;
    u64 sn, sns;
    pgraph::glb::shader_stats(sn, sns);
    const u64 busy = g_gpu_busy_total_ns.load(), io = sched::g_io_ns.load();
    u64 hold;
    int hold_prio;
    sched::take_max_hold(hold, hold_prio);
    const double d_busy = double(busy - last_busy) / 1e6, d_io = double(io - last_io) / 1e6, d_sns = double(sns - last_sns) / 1e6;
    const u64 d_sn = sn - last_sn;
    last_busy = busy, last_io = io, last_sn = sn, last_sns = sns;
    static unsigned resumes = 0;
    if (pause::resumes() != resumes) {  // the first frame after the pause menu: not a slow frame
        resumes = pause::resumes();
        last = now;
        return;
    }
    const double ms = std::chrono::duration<double, std::milli>(now - last).count();
    last = now;
    if (ms > 20.0) {
        ++slow_n;
        slow_ms += ms;
        slow_busy += d_busy;
        slow_shaders += d_sn;
        slow_shader_ms += d_sns;
        slow_io += d_io;
        if (double(hold) / 1e6 > slow_hold) slow_hold = double(hold) / 1e6, slow_hold_prio = hold_prio;
    }
    if (ms > 100.0 && logged < 50 && log::uptime() > 15.0) {  // (not while starting up)
        ++logged;
        std::fprintf(stderr, "[perf] %.0f s: one frame took %.0f ms\n", log::uptime(), ms);
    }
    ++n;
    sum += ms;
    worst = std::max(worst, ms);
    g_perf_frames.fetch_add(1, std::memory_order_relaxed);
    g_perf_over20.fetch_add(ms > 20.0, std::memory_order_relaxed);
    g_perf_over33.fetch_add(ms > 33.0, std::memory_order_relaxed);
    g_perf_sum_us.fetch_add(u64(ms * 1000.0), std::memory_order_relaxed);
    if (u64 us = u64(ms * 1000.0), w = g_perf_worst_us.load(std::memory_order_relaxed); us > w) g_perf_worst_us.store(us, std::memory_order_relaxed);
    over20 += ms > 20.0;
    over33 += ms > 33.0;
    // VC3_PERF_SECONDS=N (testing): the report every N s instead of every minute.
    static const int every_s = std::getenv("VC3_PERF_SECONDS") ? std::max(1, std::atoi(std::getenv("VC3_PERF_SECONDS"))) : 60;
    if (now - report > std::chrono::seconds(every_s)) {
        static unsigned long long last_polls = 0;
        const unsigned long long polls = io::poll_count();
        const double secs = std::chrono::duration<double>(now - report).count();
        std::fprintf(stderr, "[perf] %.0f s: last minute %llu frames, avg %.1f ms, worst %.0f ms, over 20 ms: %llu, over 33 ms: %llu; I/O polls %.1f/s\n",
                     log::uptime(), (unsigned long long)n, sum / double(n), worst, (unsigned long long)over20,
                     (unsigned long long)over33, double(polls - last_polls) / secs);
        std::fprintf(stderr, "[perf] memory %.0f MB; GPU command thread occupied %.0f%% of the minute", platform::memory_mb(),
                     double(busy - minute_busy0) / 1e7 / secs);
        if (slow_n)
            std::fprintf(stderr, "; in the slow frames (avg %.1f ms): GPU command thread occupied avg %.1f ms, %llu shaders built (%.0f ms), "
                                 "file reads %.0f ms, longest lock hold %.1f ms (priority %d)",
                         slow_ms / double(slow_n), slow_busy / double(slow_n), (unsigned long long)slow_shaders, slow_shader_ms,
                         slow_io, slow_hold, slow_hold_prio);
        std::fprintf(stderr, "\n");
        // Per guest frame, where the GPU command thread's time went (device calls; the rest is decoding).
        {
            static u64 wait0 = 0;
            const u64 wait = g_gpu_wait_ns.load();
            const double frames = std::max<double>(1, double(n));
            const double busy_ms = double(busy - minute_busy0) / 1e6 / frames, wait_ms = double(wait - wait0) / 1e6 / frames;
            wait0 = wait;
            double dev_ms = 0;
            const std::string dev = gpu::dev::take_timing_report(frames, &dev_ms);
            const std::string dec = pgraph::glb::take_decode_report(frames);
            std::fprintf(stderr, "[perf] GPU thread per frame: working %.2f ms (graphics API %.2f ms, decoding the game's commands %.2f ms), "
                                 "waiting %.2f ms; API: %s; decoding: %s\n",
                         busy_ms - wait_ms, dev_ms, std::max(0.0, busy_ms - wait_ms - dev_ms), wait_ms, dev.c_str(), dec.c_str());
        }
        minute_busy0 = busy;
        slow_n = slow_shaders = 0;
        slow_ms = slow_busy = slow_shader_ms = slow_io = slow_hold = 0;
        last_polls = polls;
        double h_avg, h_max;
        unsigned long long h_n;
        sched::take_handoff_stats(h_avg, h_max, h_n);
        std::fprintf(stderr, "[perf] input: %s; longest window-loop gap %.0f ms; thread handoffs %.0f/s, avg %.0f us, worst %.0f us\n",
                     io::timing_report().c_str(), io::input::take_loop_gap_ms(), double(h_n) / secs, h_avg, h_max);
        report = now;
        n = over20 = over33 = 0;
        worst = sum = 0;
    }
}
void note_frame() {
    static const bool on = std::getenv("VC3_TRACE_HITCH") != nullptr;
    if (!on) {
        note_frame_light();
        return;
    }
    static auto last = Clock::now(), report = Clock::now();
    static u64 last_busy = 0, last_sn = 0, last_sns = 0, n = 0, over20 = 0, over33 = 0;
    static double worst = 0, sum = 0;
    const auto now = Clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - last).count();
    last = now;
    u64 sn, sns;
    pgraph::glb::shader_stats(sn, sns);
    const u64 busy = g_gpu_busy_total_ns.load();
    static u64 last_io = 0;
    const u64 io = sched::g_io_ns.load();
    u64 hold;
    int hold_prio;
    sched::take_max_hold(hold, hold_prio);
    if (ms > 20.0)
        std::fprintf(stderr, "[hitch] frame at vblank %llu (flip %llu): %.1f ms (gpu thread busy %.1f ms, %llu shaders %.1f ms, file reads %.1f ms, longest lock hold %.1f ms by p%d)\n",
                     (unsigned long long)g.frames, (unsigned long long)g.flips.load(), ms, double(busy - last_busy) / 1e6,
                     (unsigned long long)(sn - last_sn), double(sns - last_sns) / 1e6, double(io - last_io) / 1e6,
                     double(hold) / 1e6, hold_prio);
    last_io = io;
    last_busy = busy;
    last_sn = sn;
    last_sns = sns;
    ++n;
    sum += ms;
    worst = std::max(worst, ms);
    g_perf_frames.fetch_add(1, std::memory_order_relaxed);
    g_perf_over20.fetch_add(ms > 20.0, std::memory_order_relaxed);
    g_perf_over33.fetch_add(ms > 33.0, std::memory_order_relaxed);
    g_perf_sum_us.fetch_add(u64(ms * 1000.0), std::memory_order_relaxed);
    if (u64 us = u64(ms * 1000.0), w = g_perf_worst_us.load(std::memory_order_relaxed); us > w) g_perf_worst_us.store(us, std::memory_order_relaxed);
    over20 += ms > 20.0;
    over33 += ms > 33.0;
    if (now - report > std::chrono::seconds(5)) {
        std::fprintf(stderr, "[hitch] %llu frames, avg %.2f ms, worst %.1f ms, >20 ms: %llu, >33 ms: %llu\n",
                     (unsigned long long)n, sum / double(n), worst, (unsigned long long)over20, (unsigned long long)over33);
        report = now;
        n = over20 = over33 = 0;
        worst = sum = 0;
    }
}


// ------------------------------------------------------------------ methods
// VC3_FLIP_STALL=0: old behaviour (never stall on a full flip queue).
std::atomic<s64> g_flip_write_ns{0};  // when the latest FLIP_INCREMENT_WRITE was processed (VC3_TRACE_GAMESTEP)
s64 to_ns(Clock::time_point t);
const bool g_flip_stall = !(std::getenv("VC3_FLIP_STALL") && !std::strcmp(std::getenv("VC3_FLIP_STALL"), "0"));
// Deterministic mode (det.h, netplay): the GPU runs only while the guest waits for it (det_drain), so everything
// it writes to guest memory lands at fixed points. A FLIP_STALL that would block parks it (the guest carries on;
// the vblank handler frees it, and the next drain runs on). (From hotd3-recomp.)
std::condition_variable_any g_drain_cv;  // (with g.m)
bool g_det_flip_parked = false;
std::atomic<u64> g_park_ns[2] = {};  // (deterministic GPU thread) time parked at flips / traps
std::atomic<u64> g_park_n[2] = {};
// VC3_DET_TRACE_FRAME=from:to (testing): GPU/guest events with wall and virtual times, guest vblanks from..to.
std::atomic<bool> g_tf_on{false};
std::atomic<u64> g_meth_n{0};  // (traces) method words processed
std::map<u32, u64> g_meth_hist;  // (traces, GPU thread) words per (subchannel, first method) while tracing
void tf(const char* what, unsigned long long a = 0, unsigned long long b = 0) {
    if (!g_tf_on.load(std::memory_order_relaxed)) return;
    static const auto t0 = Clock::now();
    std::fprintf(stderr, "[tf] %9.3f v%10.3f %s %llu %llu\n", std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                 double(det::now_ns()) / 1e6, what, a, b);
}
bool g_det_draining = false;     // (under g.m) the GPU may run only while a drain waits for it
// Late-patched kickoff slots. D3D ends most kickoffs with a spare command (SET_COLOR_CLEAR_VALUE 0) and later, while
// it believes the GPU hasn't got there yet (from GET), turns it into a software method (trap) -- a callback when the
// GPU reaches it. The GPU thread runs ahead of what the guest sees, so whether it read the slot before or after the
// patch depended on this PC's speed (netplay desync). So: each PUT write's last command as the GPU thread read it;
// when the guest sees that PUT done (a fixed point), a slot patched into a trap after the GPU read it raises the trap
// there and then, as a GPU that read it in time would have stopped (a "virtual" trap: later work waits for the ack).
struct TailSlot {
    u64 idx;
    u32 addr;  // (guest RAM) the slot's two words
    bool trapped;  // the GPU thread took the trap there itself
};
std::deque<TailSlot> g_tails;  // (under g.m)
// After the guest lets the GPU go on (a trap answered, a flip let past), its handler may still write into the
// commands just ahead (the next callback). The GPU thread reads on only once the guest has run a little further
// (virtual time) or waits for the GPU itself (then it writes nothing meanwhile): the same words on every PC.
s64 g_release_vt = 0;            // (under g.m) virtual time of the last release
bool g_guest_waits_gpu = false;  // (under g.m) the guest waits in a drain for the GPU thread
void det_publish(bool block);
void gpu_settle(std::unique_lock<std::recursive_mutex>& lk) {
    static const s64 settle = [] {
        const char* e = std::getenv("VC3_DET_SETTLE_US");
        return e ? s64(std::atoll(e)) * 1000 : s64(200'000);
    }();
    const s64 until = g_release_vt + settle;
    if (settle <= 0 || det::now_ns() >= until) return;
    lk.unlock();
    det_publish(true);
    lk.lock();
    const auto w0 = Clock::now();
    while (det::now_ns() < until && !g_guest_waits_gpu) g.cv.wait_for(lk, std::chrono::microseconds(100));
    tf("gpu settled", u64(det::now_ns() - g_release_vt) / 1000, g_guest_waits_gpu);
    g_gpu_wait_ns += u64(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - w0).count());
}
u32 g_trap_get = ~0u;          // (under g.m) where the GPU thread took its last trap
bool g_vtrap = false;          // (under g.m) a virtual trap waits for the ISR (drains stop at its PUT write)
struct { bool pending; u32 regs[2]; u64 idx; } g_saved_trap{};  // (under g.m) the GPU thread's own trap meanwhile
bool g_det_trap_parked = false;  // (under g.m) stalled at a software method until the ISR acknowledges
// Pipelined deterministic mode (the default; VC3_DET_PIPELINE=0: the GPU runs only inside drains, as above).
// The GPU runs beside the guest, and what the guest could see of its work waits for the next drain: the report and
// semaphore writes to guest memory, and the software-method interrupt. Drains come at fixed points only -- each
// vblank, every guest access to a GPU register (except PUT), a guest with nothing to run, and every
// VC3_DET_DRAIN_US of virtual time (testing; default none: it cost more than it helped) -- and finish the GPU's work up to there first, so the guest sees
// the same as before, just at fewer points. (Serialised, the guest and the GPU thread's work added up: too slow for
// the Steam Deck.)
bool det_pipe() {
    static const bool on = det::g_on && !(std::getenv("VC3_DET_PIPELINE") && !std::strcmp(std::getenv("VC3_DET_PIPELINE"), "0"));
    return on;
}
struct DetWrite {
    u32 addr;
    u32 value;
    bool report;  // GET_REPORT: {time at the drain, value, 0}; else a semaphore word
    u64 idx;      // (pipelined) the PUT write whose commands made it
};
std::deque<DetWrite> g_det_writes;  // (under g.m)
bool g_det_irq = false;              // (under g.m) an interrupt the GPU raised, for the next drain (unpipelined)
// Lagged drains (pipelined). A drain needn't wait for ALL the commands the guest has given: the guest's PUT writes
// are numbered, and most drains wait only for those written VC3_DET_LAG_US (default 14000: heavy scenes keep more frames than at 12000; 16000 hung mission 1 once, 18000 the attract demo) of virtual time earlier
// -- the GPU may trail the game as on the real machine, instead of catching up at every look. What the guest sees
// (GET, the GPU's memory writes, the software-method interrupt) is the GPU's state at the end of that numbered
// write's commands -- or where it stopped before it (a FLIP_STALL or a software method waiting for the guest):
// fixed points either way. A guest polling GET without giving new commands moves the point on one write per read,
// so a wait for the GPU ends; registers it writes (other than PUT, the interrupt acknowledge, the FIFO access and
// the vblank handler's flip increment) and an idle guest that still waits for something drain completely.
struct PutRec {
    u64 idx;
    u32 val;
    s64 t;  // virtual time the guest sees these commands done (det_put_locked)
};
s64 g_model_free = 0;  // (under g.m, cost model) virtual time the modelled GPU finishes the commands so far
// The modelled GPU's speed: virtual ns per KB of commands (0: a fixed lag instead). Changed only at fixed frames
// (det_cost_adapt, from netplay's synced controls), so it is the same on both PCs at every PUT.
s64 g_cost_ns_kb = [] {
    const char* e = std::getenv("VC3_DET_COST_NS_KB");
    return e ? s64(std::atoll(e)) : s64(16000);
}();
u64 g_model_bytes = 0;  // (under g.m) command bytes the model has costed, for det_gpu_load
std::deque<PutRec> g_puts;              // (under g.m) PUT writes past the one the guest sees as done
u64 g_put_idx = 0;                      // (under g.m) the latest PUT write's number
u64 g_vis_idx = 0;                      // (under g.m) the guest sees the GPU done up to this one...
u32 g_vis_get = 0;                      // ...and GET there
std::atomic<u64> g_done_idx{0};         // the GPU has finished the commands up to this PUT write (for the guest)
std::atomic<u64> g_proc_idx{0};         // (GPU thread) ... processed them (done once the picture write-backs landed)
std::atomic<u32> g_watch_val{~0u};      // (GPU thread) the next PUT value to pass (~0: none), and its number
u64 g_watch_idx = 0;                    // (under g.m)
bool g_trap_pending = false, g_trap_shown = false;  // (under g.m) a software method reached / shown to the guest
u64 g_trap_idx = 0;
u32 g_trap_regs[2] = {};  // (under g.m) its TRAPPED_ADDR / DATA, for the guest when shown
struct DetMark {
    u32 addr, bytes;
    u64 idx;
};
std::deque<DetMark> g_det_marks;          // (under g.m) render-target marks, shown with their commands
void det_mark_hook(u32 addr, u32 bytes) {  // (GPU thread)
    std::lock_guard lk(g.m);
    g_det_marks.push_back({addr, bytes, g_proc_idx.load() + 1});
}
u64 g_get_seen_put = ~0ull, g_get_seen_vis = ~0ull;  // (guest) the last GET read: polling without new commands?
s64 det_lag_ns() {
    static const s64 ns = [] {
        const char* e = std::getenv("VC3_DET_LAG_US");
        return s64(e ? std::max(0.0, std::atof(e)) : 14000.0) * 1000;
    }();
    return ns;
}
// The displayed picture's write-back to guest RAM (asynchronous) doesn't hold back "done": it lands in render-target
// pages, which aren't game state (the netplay fingerprint skips them; the game logic doesn't read them). Holding it
// (VC3_DET_RB_HOLD=1, testing) kept the guest waiting ~1.5 ms a frame for the GPU's copy at each frame's trap.
bool det_rb_hold() {
    static const bool on = std::getenv("VC3_DET_RB_HOLD") && std::strcmp(std::getenv("VC3_DET_RB_HOLD"), "0");
    return on;
}
// (GPU thread, after each command) passed the watched PUT value: those writes are done.
void det_passed(u32 base, u32 get) {
    std::lock_guard lk(g.m);
    while (g_watch_val.load(std::memory_order_relaxed) == get) {
        g_proc_idx.store(g_watch_idx, std::memory_order_relaxed);
        if (!det_rb_hold() || !pgraph::glb::readbacks_pending()) g_done_idx.store(g_watch_idx, std::memory_order_release);
        if (get >= 8) g_tails.push_back({g_watch_idx, (base + get - 8) & (mem::kRamSize - 1), g_trap_get == get - 8});
        tf("gpu passed", g_watch_idx, get);
        u32 next = ~0u;
        for (const PutRec& r : g_puts)
            if (r.idx > g_watch_idx) { next = r.val, g_watch_idx = r.idx; break; }
        g_watch_val.store(next, std::memory_order_release);
    }
    g_drain_cv.notify_all();
}
// (GPU thread) Commands processed but held back from "done" for a picture write-back on its way: done once it
// has landed (block: wait for the GPU -- before the thread parks or idles, where the guest may wait for it).
void det_publish(bool block) {
    if (g_done_idx.load(std::memory_order_relaxed) == g_proc_idx.load(std::memory_order_relaxed)) return;
    if (!det_rb_hold()) return;
    pgraph::glb::finish_readbacks(block);
    if (pgraph::glb::readbacks_pending()) return;
    std::lock_guard lk(g.m);
    g_done_idx.store(g_proc_idx.load(std::memory_order_relaxed), std::memory_order_release);
    g_drain_cv.notify_all();
}
void det_lag_event();
// (guest, under g.m) a PUT write: numbered before the GPU can see it.
void det_put_locked(u32 v) {
    if (!g_puts.empty() ? g_puts.back().val == v : g.dma_put.load() == v) return;  // (no new commands)
    const u32 prev = !g_puts.empty() ? g_puts.back().val : g.dma_put.load();
    const u64 idx = ++g_put_idx;
    const s64 now = det::now_ns();
    // When the guest sees these commands done. Fixed lag: the lag from now. Cost model (VC3_DET_COST_NS_KB): a
    // modelled GPU working through them at a fixed speed per byte (from the commands alone: the same on every PC)
    // -- light frames show soon, heavy ones late, as on a slow real GPU (the game then skips a picture and keeps
    // its pace, as in single play, instead of the whole game waiting for this PC's GPU thread).
    s64 due = now + det_lag_ns();
    if (const s64 ns_kb = g_cost_ns_kb; ns_kb > 0) {
        static const s64 min_ns = std::getenv("VC3_DET_COST_MIN_US") ? std::atoll(std::getenv("VC3_DET_COST_MIN_US")) * 1000 : 2'000'000;
        const u64 bytes = v > prev ? v - prev : 64 * 1024;  // (a wrap or jump: a typical batch)
        const s64 start = std::max(g_model_free, now);
        g_model_free = start + s64(bytes * u64(ns_kb) / 1024);
        g_model_bytes += bytes;
        due = std::max(g_model_free, now + min_ns);
    }
    g_puts.push_back({idx, v, due});
    tf("guest put", idx, u64(due - now) / 1000);
    det::schedule(due, [] { det_lag_event(); });
    if (g_watch_val.load(std::memory_order_relaxed) == ~0u) g_watch_idx = idx, g_watch_val.store(v, std::memory_order_release);
}
// (guest, under g.m, the GPU stopped) GET set by the guest: all done, from there.
void det_get_reset_locked() {
    g_puts.clear();
    g_tails.clear();
    g_done_idx.store(g_put_idx);
    g_proc_idx.store(g_put_idx);
    g_vis_idx = g_put_idx;
    g_vis_get = g.dma_get.load();
    g_watch_val.store(~0u);
}
// The GPU's own clock (report time stamps, the scanline): virtual in deterministic mode.
s64 gpu_clock_ns() {
    return det::g_on ? det::now_ns() : s64(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - g_epoch).count());
}
// Reports whose z-pass counts the renderer has by now (see GET_REPORT).
void zpass_poll() {
    static std::vector<std::pair<u32, u32>> done;
    done.clear();
    pgraph::glb::zpass_finished(done);
    static const bool tr = std::getenv("VC3_TRACE_ZPASS") != nullptr;  // (testing) the counts, every 30th
    static u64 k = 0;
    for (const auto& [a, n] : done) {
        wr<u32>(a, n);
        if (tr && ++k % 30 == 0) std::fprintf(stderr, "[zpass] report %08x: %u pixels (flip %llu)\n", a, n, (unsigned long long)g.flips.load());
    }
}
void kelvin_method(u32 method, u32 data) {
    g.kelvin[method / 4] = data;
    pgraph::method(method, data);
    switch (method) {
        case 0x0110: break;  // WAIT_FOR_IDLE
        // Flip queue (NV_PGRAPH_SURFACE READ_3D/WRITE_3D/MODULO_3D). Present queues a
        // buffer (INCREMENT_WRITE) and FLIP_STALL makes the GPU wait while the queue is
        // full (read == write) until D3D's vblank handler has shown one and advanced
        // READ_3D through NV_PGRAPH_INCREMENT. Without the stall the GPU could finish
        // two frames inside one vblank, and D3D would only ever display the newer one.
        case 0x0120: { std::lock_guard lk(g.m); g.flip_read = data; break; }
        case 0x0124: { std::lock_guard lk(g.m); g.flip_write = data; break; }
        case 0x0128: { std::lock_guard lk(g.m); g.flip_modulo = data; break; }
        case 0x012C: {  // FLIP_INCREMENT_WRITE
            g_flip_write_ns.store(to_ns(Clock::now()), std::memory_order_relaxed);
            std::lock_guard lk(g.m);
            if (g.flip_modulo) g.flip_write = (g.flip_write + 1) % g.flip_modulo;
            break;
        }
        case 0x0130: {  // FLIP_STALL
            if (pgraph::glb::active() && !det::g_on) zpass_poll();
            if (static const char* e = std::getenv("VC3_TRACE_FLIPS"); e && std::strchr(e, ':')) {
                const u64 f = g.flips.load();
                g_tf_on = f >= std::strtoull(e, nullptr, 10) && f <= std::strtoull(std::strchr(e, ':') + 1, nullptr, 10);
                if (f == std::strtoull(std::strchr(e, ':') + 1, nullptr, 10)) {
                    std::vector<std::pair<u64, u32>> v;
                    for (auto& [k, n] : g_meth_hist) v.push_back({n, k});
                    std::sort(v.rbegin(), v.rend());
                    for (size_t i = 0; i < v.size() && i < 25; ++i)
                        std::fprintf(stderr, "[mh] subch %u method %04x words %llu\n", v[i].second >> 16, v[i].second & 0xFFFF, (unsigned long long)v[i].first);
                }
                tf("gpu flip-stall", f, g_meth_n.load());
            }
            if (det_pipe()) det_publish(true);  // (the guest may wait for what came before)
            std::unique_lock lk(g.m);
            if (det::g_on && g.flip_modulo) {
                if (g.flip_read == g.flip_write) {
                    g_det_flip_parked = true;
                    g_drain_cv.notify_all();
                    const auto p0 = Clock::now();
                    tf("gpu flip-park", g_done_idx.load());
                    g.cv.wait(lk, [] { return g.flip_read != g.flip_write && (g_det_draining || det_pipe()); });
                    tf("gpu flip-go");
                    const u64 pw = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - p0).count());
                    g_park_ns[0] += pw, ++g_park_n[0], g_gpu_wait_ns += pw;
                    g_det_flip_parked = false;
                }
                if (det_pipe()) gpu_settle(lk);
            } else if (g.flip_modulo && g_flip_stall) {
                const auto w0 = Clock::now();
                const bool ok = g.cv.wait_for(lk, std::chrono::milliseconds(100), [] { return g.flip_read != g.flip_write; });
                tf("gpu flip-go");
                g_gpu_wait_ns += u64(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - w0).count());
                if (!ok) {
                    static int n = 0;
                    if (n++ < 3) std::fprintf(stderr, "[nv2a] FLIP_STALL timed out (read %u write %u modulo %u)\n", g.flip_read, g.flip_write, g.flip_modulo);
                }
            }
            ++g.flips;
            // VC3_SCRIPT_BY_FLIP: the input script counts game frames instead of vblanks
            // (identical input timing for renderers of any speed).
            if (static const bool by_flip = std::getenv("VC3_SCRIPT_BY_FLIP") != nullptr; by_flip) io::script_tick(g.flips.load());
            break;
        }
        // Z-pass pixel counts (occlusion queries; the game measures its lights' visibility for lens flares and glare):
        // the renderer counts, and a report's count lands once known (zpass_poll); deterministic runs keep 0 (a
        // count from the GPU could differ between the two PCs of a netplay game).
        case 0x17C8:  // CLEAR_REPORT_VALUE
            g.report_value = 0;
            if (pgraph::glb::active() && !det::g_on) pgraph::glb::zpass_clear();
            break;
        case 0x17CC:  // SET_ZPASS_PIXEL_COUNT_ENABLE
            if (pgraph::glb::active() && !det::g_on) pgraph::glb::zpass_enable(data != 0);
            break;
        case 0x17D0: {                           // GET_REPORT(offset | type << 24): {u64 time, u32 value, u32 status=0}
            const u32 addr = (dma_base(g.kelvin[0x01A8 / 4]) + (data & 0xFFFFFF)) & (mem::kRamSize - 1);
            if (det_pipe()) {
                std::lock_guard lk(g.m);
                g_det_writes.push_back({addr, g.report_value, true, g_proc_idx.load() + 1});
                break;
            }
            const u64 ns = u64(gpu_clock_ns());
            wr<u64>(addr, ns);
            if (pgraph::glb::active() && !det::g_on) {
                pgraph::glb::zpass_report(addr + 8);  // the count: when the GPU has it (until then the slot's last one)
                zpass_poll();
            } else {
                wr<u32>(addr + 8, g.report_value);
            }
            wr<u32>(addr + 12, 0);
            if (trace()) std::fprintf(stderr, "[nv2a] GET_REPORT %08x -> dma inst %05x base %08x addr %08x\n", data, g.kelvin[0x01A8 / 4], dma_base(g.kelvin[0x01A8 / 4]), addr);
            break;
        }
        case 0x1D6C: g.semaphore_offset = data; break;
        case 0x1D70: {       // BACK_END_WRITE_SEMAPHORE_RELEASE
            const u32 dma = g.kelvin[0x01A4 / 4];  // SET_CONTEXT_DMA_SEMAPHORE (instance after binding)
            const u32 addr = dma_base(dma) + g.semaphore_offset;
            if (trace()) std::fprintf(stderr, "[nv2a] SEMAPHORE_RELEASE %08x -> %08x\n", data, addr);
            if (det_pipe()) {
                std::lock_guard lk(g.m);
                g_det_writes.push_back({addr & (mem::kRamSize - 1), data, false, g_proc_idx.load() + 1});
                break;
            }
            wr<u32>(addr & (mem::kRamSize - 1), data);
            break;
        }
        default: break;
    }
}

const bool g_gpu_dump = std::getenv("VC3_GPU_DUMP") != nullptr;  // (VC3_GPU_DUMP logs every method: no bulk path)

void method(int subch, u32 m, u32 data) {
    auto& s = g.sub[size_t(subch)];
    if (m == 0) {  // SET_OBJECT
        s.handle = data;
        s.instance = ramht_lookup(data);
        s.cls = ramin32(s.instance) & 0xFF;
        if (trace()) std::fprintf(stderr, "[nv2a] subch %d <- object %08x class %02x (inst %05x)\n", subch, data, s.cls, s.instance);
        return;
    }
    if (trace()) {
        std::lock_guard lk(g.counts_m);
        ++g.method_counts[{s.cls, m}];
    }
    // VC3_GPU_DUMP=N: write the method stream of the Nth frame (FLIP_STALL to FLIP_STALL) to work/gpu_frame.txt.
    static const long dump_frame = std::getenv("VC3_GPU_DUMP") ? std::atol(std::getenv("VC3_GPU_DUMP")) : -1;
    static long flips = 0;
    static std::FILE* dump = nullptr;
    if (dump_frame >= 0) {
        if (flips == dump_frame && !dump) dump = std::fopen("work/gpu_frame.txt", "w");
        if (dump && flips == dump_frame) std::fprintf(dump, "%d %02x %04x %08x\n", subch, s.cls, m, data);
        if (s.cls == 0x97 && m == 0x130 && ++flips > dump_frame && dump) { std::fclose(dump); dump = nullptr; }
    }
    if (m == 0x50) { g.ref = data; return; }  // SET_REFERENCE (any object)
    if (m == 0x100) tf("gpu nop", data, (u64(s.cls) << 32) | g.dma_get.load());
    if (s.cls == 0x97 && m == 0x100 && data) {
        // NO_OPERATION with a parameter is D3D's software method: trap it to the CPU
        // (PGRAPH error interrupt) and stall until the ISR acknowledges.
        if (det_pipe()) det_publish(true);  // (parks next, maybe)
        std::unique_lock lk(g.m);
        if (det_pipe()) {  // (the interrupt and its registers come with the drain that shows it; parked until the ISR answers)
            // A kickoff's last command (it ends at a PUT write): the guest may still patch it either way until it sees
            // that write done -- what it holds then decides (TailSlot, det_drain_to), not what this thread read.
            if (g.dma_get.load() + 8 == g_watch_val.load(std::memory_order_relaxed)) {
                tf("gpu tail-trap skipped", data, g.dma_get.load());
                return;
            }
            g.cv.wait(lk, [] { return !g_vtrap; });
            g_trap_get = g.dma_get.load();
            g_trap_regs[0] = (u32(subch) << 16) | m;
            g_trap_regs[1] = data;
            g_trap_pending = true;
            g_trap_shown = false;
            g_trap_idx = g_proc_idx.load() + 1;
            g_det_trap_parked = true;
            g_drain_cv.notify_all();
            const auto p0 = Clock::now();
            tf("gpu trap-park", g_trap_idx, g.dma_get.load());
            g.cv.wait(lk, [] { return !g_vtrap && g_trap_shown && !(g.pgraph_intr & (1u << 20)) && g.fifo_access; });
            tf("gpu trap-go");
            const u64 pw = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - p0).count());
            g_park_ns[1] += pw, ++g_park_n[1], g_gpu_wait_ns += pw;
            g_det_trap_parked = false;
            g_trap_pending = g_trap_shown = false;
            gpu_settle(lk);
            return;
        }
        g.regs[PGRAPH + 0x704] = (u32(subch) << 16) | m;  // TRAPPED_ADDR
        g.regs[PGRAPH + 0x708] = data;                     // TRAPPED_DATA_LOW
        g.regs[PGRAPH + 0x108] = 1;                        // NSOURCE: notification
        g.pgraph_intr |= 1u << 20;                         // INTR_ERROR
        update_irq();
        auto acked = [] { return !(g.pgraph_intr & (1u << 20)) && g.fifo_access; };
        if (det::g_on && !acked()) {  // (deterministic mode: parked until the ISR answers and a drain lets it go on)
            g_det_trap_parked = true;
            g_drain_cv.notify_all();
            g.cv.wait(lk, [&] { return acked() && (g_det_draining || det_pipe()); });
            g_det_trap_parked = false;
            return;
        }
        const auto w0 = Clock::now();
        g.cv.wait(lk, acked);
        g_gpu_wait_ns += u64(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - w0).count());
        return;
    }
    // Context DMA handles are resolved to instances when set (methods 0x180-0x1FC).
    if (m >= 0x180 && m < 0x200 && data) data = ramht_lookup(data);
    if (s.cls == 0x97) kelvin_method(m, data);
}

// ------------------------------------------------------------------ pusher
// Runs on the GPU thread without g.m held. A command is fully executed before
// DMA_GET moves past it, so the CPU never sees progress that hasn't happened.
void run_pusher(u32 base) {
    int guard = 0;
    u32 get = g.dma_get.load();
    u32 published = get;  // last value we stored into DMA_GET
    while (get != g.dma_put.load() && guard++ < 1 << 22) {
        if ((guard & 63) == 0 && det_pipe()) det_publish(false);  // (a held "done": out once the write-back landed)
        // The guest may write DMA_GET itself (D3D does when it resets the push
        // buffer). That write wins: continue from there rather than overwriting it.
        if (const u32 cur = g.dma_get.load(); cur != published) {
            get = published = cur;
            g.call_stack.clear();
            g.subroutine.store(0);
            continue;
        }
        const u32 cmd = ram32(base + get);
        get += 4;
        if ((cmd & 3) == 1) {  // jump
            get = cmd & ~3u;
        } else if ((cmd & 3) == 2) {  // call
            g.call_stack.push_back(get);
            g.subroutine.store(get | 1);
            get = cmd & ~3u;
        } else if (cmd == 0x00020000) {  // return
            if (!g.call_stack.empty()) { get = g.call_stack.back(); g.call_stack.pop_back(); }
            g.subroutine.store(g.call_stack.empty() ? 0 : (g.call_stack.back() | 1));
        } else if ((cmd & 0xE0000003) == 0x20000000) {  // old jump
            get = cmd & 0x1FFFFFFC;
        } else if ((cmd & 0xE0030003) == 0 || (cmd & 0xE0030003) == 0x40000000) {  // (non-)increasing methods
            const bool inc = (cmd & 0xE0030003) == 0;
            u32 m = cmd & 0x1FFC;
            const int subch = int((cmd >> 13) & 7);
            const u32 count = (cmd >> 18) & 0x7FF;
            g_meth_n.fetch_add(count, std::memory_order_relaxed);
            if (g_tf_on.load(std::memory_order_relaxed)) g_meth_hist[(subch << 16) | m] += count;
            // Vertex data (INLINE_ARRAY, ARRAY_ELEMENT16/32: the same method repeated) goes in bulk.
            if (!inc && count > 1 && (m == 0x1818 || m == 0x1800 || m == 0x1808) && g.sub[size_t(subch)].cls == 0x97 && !trace() &&
                !g_gpu_dump) {
                static thread_local std::vector<u32> buf;
                buf.resize(count);
                for (u32 i = 0; i < count; ++i) buf[i] = ram32(base + get + 4 * i);
                get += 4 * count;
                g.kelvin[m / 4] = buf.back();
                pgraph::vertex_data(m, buf.data(), count);
            } else {
                for (u32 i = 0; i < count; ++i) {
                    method(subch, m, ram32(base + get));
                    get += 4;
                    if (inc) m += 4;
                }
            }
        } else if (cmd == 0) {
            // nop
        } else {
            std::fprintf(stderr, "[nv2a] unknown push buffer command %08x at %08x\n", cmd, get - 4);
            get = g.dma_put.load();
        }
        // Publish progress unless the guest moved DMA_GET meanwhile (checked above next time).
        if (g.dma_get.compare_exchange_strong(published, get)) published = get;
        if (get == g_watch_val.load(std::memory_order_acquire) && det_pipe()) {
            tf("gpu tail", (u64(ram32(base + get - 8)) << 32) | ram32(base + get - 4), get);
            det_passed(base, get);
        }
    }
    // The guard only bounds one pass (the rest is processed next time); hitting it on a
    // big batch is normal, so it's reported only when tracing.
    if (guard >= 1 << 22 && trace()) {
        static int n = 0;
        if (n++ < 5) {
            std::fprintf(stderr, "[nv2a] pusher pass limit reached: get=%08x put=%08x base=%08x cmd@get=%08x", get, g.dma_put.load(), base, ram32(base + get));
            for (int i = -4; i < 4; ++i) std::fprintf(stderr, " %08x", ram32(base + get + 4 * i));
            std::fprintf(stderr, " subroutine=%08x callstack=%zu\n", g.subroutine.load(), g.call_stack.size());
        }
    }
}

std::atomic<u64> g_gpu_busy_ns{0};  // time the pusher spent processing (VC3_FPS)
std::atomic<u64> g_gpu_busy_total_ns{0};
// Of that, time spent waiting inside the command stream (FLIP_STALL: for the display to take a picture;
// a graphics interrupt the game must handle first): not work (the minute line splits it out).
std::atomic<u64> g_gpu_wait_ns{0};  // same, never reset (VC3_TRACE_HITCH)
std::atomic<u64> g_gpu_idle_ns{0};  // time the GPU thread waited for commands, never reset (det_gpu_load)
std::atomic<bool> g_pusher_busy{false};
u64 g_vb_missed_busy = 0, g_vb_missed_idle = 0;  // vblanks without a new frame, by GPU thread state


std::atomic<u32> g_dma_instance{0};  // CACHE1_DMA_INSTANCE, readable without g.m

void gpu_thread() {
    profiler::thread_start("gpu");
    for (;;) {
        u32 base;
        bool work = !det::g_on && g.dma_get.load() != g.dma_put.load();
        if (!work && !det::g_on) {
            // Caught up: in heavy scenes the guest adds commands every few dozen microseconds (it waits for
            // push-buffer space), so watch for them briefly before sleeping -- a sleep and wake-up through the
            // lock costs more than the gap.
            const auto s0 = Clock::now();
            for (int i = 0; !work; ++i) {
                _mm_pause();
                work = g.dma_get.load(std::memory_order_relaxed) != g.dma_put.load(std::memory_order_relaxed);
                if ((i & 63) == 63 && Clock::now() - s0 > std::chrono::microseconds(200)) break;
            }
            g_gpu_idle_ns += u64(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - s0).count());
        }
        if (work) {
            // Commands waiting: no need for the lock (the guest takes it on every register access, and
            // waiting for it here cost a tenth of the time in heavy scenes).
            base = dma_base((g_dma_instance.load(std::memory_order_acquire) & 0xFFFF) << 4);
        } else {
            std::unique_lock lk(g.m);
            const auto i0 = Clock::now();
            // Wake at least every millisecond to finish pending surface write-backs.
            while (!g.cv.wait_for(lk, std::chrono::milliseconds(1), [] { return g.dma_get.load() != g.dma_put.load() && (!det::g_on || g_det_draining || det_pipe()); })) {
                if (det::g_on) continue;  // (deterministic mode: write-backs finish inside a drain, below)
                lk.unlock();
                pgraph::glb::poll();
                lk.lock();
            }
            base = dma_base((g.regs[PFIFO + 0x122C] & 0xFFFF) << 4);  // CACHE1_DMA_INSTANCE
            g_gpu_idle_ns += u64(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - i0).count());
        }
        // VC3_TEST_GPU_STALL=T:D (testing): once, after T s of run time, the GPU thread stops for D ms -- like
        // the NVIDIA Windows driver compiling for seconds on the first draws after a new program file.
        if (static const char* st = std::getenv("VC3_TEST_GPU_STALL"); st && std::strchr(st, ':')) {
            static bool done = false;
            if (!done && log::uptime() >= std::atof(st)) {
                done = true;
                std::fprintf(stderr, "[test] GPU thread stalls for %s ms\n", std::strchr(st, ':') + 1);
                std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(std::strchr(st, ':') + 1)));
            }
        }
        const auto t0 = Clock::now();
        g_pusher_busy = true;
        tf("gpu run", g.dma_get.load(), g.dma_put.load());
        run_pusher(base);
        tf("gpu ran", g.dma_get.load(), pgraph::glb::draw_count());
        if (det::g_on) pgraph::glb::poll();  // (pending surface write-backs to guest memory: at a fixed point)
        if (det_pipe()) det_publish(true);   // (idle next: the held "done" goes out)
        g_pusher_busy = false;
        if (det::g_on) { std::lock_guard lk(g.m); g_drain_cv.notify_all(); }
        const u64 busy_ns = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count());
        g_gpu_busy_ns += busy_ns;
        g_gpu_busy_total_ns += busy_ns;
    }
}

// VC3_SHOT_EVERY=N: write the scan-out buffer to work/shots/frame_NNNNN.ppm every N frames.
// VC3_FLIPSHOT=N: save the displayed picture once the guest has flipped N+2 times
// (work/flipshot.ppm) -- the same game frame whatever the renderer's speed.
void maybe_flipshot() {
    static const long at = std::getenv("VC3_FLIPSHOT") ? std::atol(std::getenv("VC3_FLIPSHOT")) : -1;
    static bool done = false;
    if (at < 0 || done || long(g.flips.load()) < at + 2) return;
    done = true;
    const u32 start = g.pcrtc_start & (mem::kRamSize - 1);
    std::FILE* f = std::fopen("work/flipshot.ppm", "wb");
    if (!f) return;
    std::fprintf(f, "P6\n640 480\n255\n");
    for (u32 y = 0; y < 480; ++y)
        for (u32 x = 0; x < 640; ++x) {
            const u8* p = host_ptr(start + y * 2560 + x * 4);
            const u8 rgb[3] = {p[2], p[1], p[0]};
            std::fwrite(rgb, 1, 3, f);
        }
    std::fclose(f);
    std::fprintf(stderr, "[flipshot] wrote work/flipshot.ppm at flip %llu\n", (unsigned long long)g.flips.load());
}

void maybe_screenshot() {
    maybe_flipshot();
    static const long every = std::getenv("VC3_SHOT_EVERY") ? std::atol(std::getenv("VC3_SHOT_EVERY")) : 0;
    if (every <= 0 || g.frames % u64(every) != 0) return;
    // Optional capture window (vblank numbers), e.g. for recording a video.
    // (VC3_SHOT_FROM=stop: from VC3_FAST_STOP_FRAME's stop on)
    static const bool from_stop = std::getenv("VC3_SHOT_FROM") && !std::strcmp(std::getenv("VC3_SHOT_FROM"), "stop");
    static const u64 from = std::getenv("VC3_SHOT_FROM") && !from_stop ? std::strtoull(std::getenv("VC3_SHOT_FROM"), nullptr, 10) : 0;
    if (from_stop && !g_fast_stop.load(std::memory_order_relaxed)) return;
    // (VC3_SHOT_COUNT=N: N screenshots at most)
    static const long max_shots = std::getenv("VC3_SHOT_COUNT") ? std::atol(std::getenv("VC3_SHOT_COUNT")) : 0;
    static long shots = 0;
    static const u64 to = std::getenv("VC3_SHOT_TO") ? std::strtoull(std::getenv("VC3_SHOT_TO"), nullptr, 10) : ~0ull;
    if (g.frames < from || g.frames > to) return;
    if (max_shots > 0 && shots++ >= max_shots) return;
    const u32 start = g.pcrtc_start & (mem::kRamSize - 1);
    if (!start) return;
    std::filesystem::create_directories("work/shots");
    char name[64];
    static const bool with_stage = std::getenv("VC3_SHOT_STAGE") != nullptr;  // (testing: the stage frame in the name too)
    if (with_stage) std::snprintf(name, sizeof name, "work/shots/frame_%05llu_s%05d.ppm", (unsigned long long)g.frames, rd<int32_t>(0x003DDC60));
    else std::snprintf(name, sizeof name, "work/shots/frame_%05llu.ppm", (unsigned long long)g.frames);
    std::FILE* f = std::fopen(name, "wb");
    if (!f) return;
    std::fprintf(f, "P6\n640 480\n255\n");
    for (u32 y = 0; y < 480; ++y)
        for (u32 x = 0; x < 640; ++x) {
            const u8* p = host_ptr(start + y * 2560 + x * 4);
            const u8 rgb[3] = {p[2], p[1], p[0]};
            std::fwrite(rgb, 1, 3, f);
        }
    std::fclose(f);
}

// ------------------------------------------------------------------ display timing
// The guest's vblank comes from a steady 60 Hz host timer; nothing the display
// does can delay it (a compositor hiccup must never cost a game frame). When the
// window's display refreshes at a whole multiple of 60 Hz (60/120/180/240) and
// presents measurably keep pace with it, the timer is phase-locked to the display:
// every k-th refresh reports its time, and the timer's phase and period are nudged
// toward it, so each game frame lands on its own refresh without drift. The tick is
// steered to halfway between two refreshes: the present loop takes the newest picture
// right after each present returns, and a tick close to that moment (it used to be 1 ms
// after) races it -- jitter of a millisecond decided whether a picture was shown on this
// refresh or the next, so pictures were shown twice and skipped at random: judder that
// looks like ghosting with VSync on (issue #12). Missing
// reports just leave the timer free-running. VC3_VSYNC=0 / VC3_VSYNC_LOCK=0 turn
// this off.
std::atomic<bool> g_vs_locked{false};
std::atomic<s64> g_vs_report_ns{0};  // time of the latest locked refresh (steady clock, ns)
std::atomic<u64> g_vs_reports{0};
std::atomic<s64> g_tick_ns{0};  // when the latest guest vblank ticked (VC3_TRACE_SCREEN)
std::atomic<int> g_vs_per_vblank{1};    // display refreshes per guest vblank while lockable
// Like the CRTC, the picture shown during a refresh is latched at vblank: the
// window presents the buffer that was being scanned out at the last guest vblank.
std::atomic<u64> g_display_seq{0};
std::mutex g_tick_m;  // wait_tick: woken at every guest vblank
std::condition_variable g_tick_cv;
// Where between two display refreshes the locked tick falls (fraction of a refresh after one; VC3_VS_PHASE).
// Halfway by default; early (0.2) with the display's own vblanks as the clock (Windows, start_kmt).
std::atomic<double> g_vs_phase{[] {
    const char* e = std::getenv("VC3_VS_PHASE");
    const double v = e ? std::atof(e) : 0.5;
    return v > 0.0 && v < 1.0 ? v : 0.5;
}()};
u32 g_display_start = 0;             // under g.m

s64 to_ns(Clock::time_point t) { return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count(); }

// One guest vblank: the display latches its picture, the game's vblank interrupt, per-vblank work.
void vblank_tick() {
    g_tick_ns.store(to_ns(Clock::now()), std::memory_order_relaxed);
    std::lock_guard lk(g.m);
    ++g.frames;
    g_display_start = g.pcrtc_start;
    g_display_seq.fetch_add(1, std::memory_order_release);
    g_tick_cv.notify_all();
    {
        // VC3_TRACE_HITCH: the picture changed this vblank if the game switched
        // display buffers or a frame was written into one (copy-swap scenes).
        static u32 last_start = 0;
        static u64 last_writes = 0;
        const u64 w = pgraph::glb::ram_writes();
        if (g.pcrtc_start != last_start || w != last_writes) note_frame();
        last_start = g.pcrtc_start;
        last_writes = w;
    }
    {
        static u64 last_flips = 0;
        const u64 f = g.flips.load();
        if (f == last_flips) ++(g_pusher_busy ? g_vb_missed_busy : g_vb_missed_idle);
        // VC3_TRACE_GAMESTEP (testing): guest flips per vblank -- 0 then 2 is a picture shown twice, then one skipped.
        if (static const bool gs = std::getenv("VC3_TRACE_GAMESTEP") != nullptr; gs) {
            static unsigned long h[3] = {}, n = 0, pairs = 0;
            static u64 prev_d = 1;
            const u64 d = f - last_flips;
            ++h[std::min<u64>(d, 2)];
            if (prev_d == 0 && d >= 2) ++pairs;
            prev_d = d;
            if (++n % 300 == 0) {
                std::fprintf(stderr, "[gamestep] flips per vblank: 0 %lu, 1 %lu, 2+ %lu (0-then-2 %lu)\n", h[0], h[1], h[2], pairs);
                h[0] = h[1] = h[2] = pairs = 0;
            }
        }
        last_flips = f;
    }
    static const bool by_flip = std::getenv("VC3_SCRIPT_BY_FLIP") != nullptr;
    if (!by_flip) io::script_tick(g.frames);
    vc3::per_vblank();
    profiler::vblank(long(g.frames));
    maybe_screenshot();
    static const bool fps = std::getenv("VC3_FPS") != nullptr;
    if (fps && g.frames % 300 == 0) {
        static u64 last = 0;
        const u64 f = g.flips.load();
        std::fprintf(stderr, "[nv2a] %.1f fps, gpu thread busy %.0f%%, missed vblanks: gpu busy %llu / idle %llu (%s per 5 s) put=%08x get=%08x pmc=%08x/%08x pgraph=%08x/%08x pcrtc=%x/%x\n",
                     double(f - last) / 5.0, double(g_gpu_busy_ns.exchange(0)) / 5e7, (unsigned long long)g_vb_missed_busy,
                     (unsigned long long)g_vb_missed_idle, pgraph::profile_report().c_str(), g.dma_put.load(), g.dma_get.load(),
                     g.pmc_intr, g.pmc_intr_en, g.pgraph_intr, g.pgraph_intr_en, g.pcrtc_intr, g.pcrtc_intr_en);
        last = f;
        g_vb_missed_busy = g_vb_missed_idle = 0;
    }
    g.pcrtc_intr |= 1;
    update_irq();
    if (trace() && g.frames % 3000 == 0) {
        std::fprintf(stderr, "[nv2a] frame %llu: put=%08x get=%08x methods:", (unsigned long long)g.frames, g.dma_put.load(), g.dma_get.load());
        std::lock_guard clk(g.counts_m);
        for (const auto& [k, v] : g.method_counts)
            std::fprintf(stderr, " %02x:%04x=%llu", k.first, k.second, (unsigned long long)v);
        std::fprintf(stderr, "\n");
    }
}

// Deterministic mode: the GPU catches up with the guest's commands (see g_drain_cv).
std::atomic<u64> g_drain_n{0}, g_drain_wait_ns{0};  // (the netplay report)
// VC3_DET_TRACE_DRAIN (testing): drains and waits by cause (register offset, or 1 vblank, 2 timer, 3 idle, 4 post).
u32 g_drain_cause = 0;
u64 g_wait_kind[5] = {};  // (under g.m) waits at vblanks, idle, GET reads, other register reads, the rest (ns)
std::map<u32, std::pair<u64, u64>> g_drain_causes;
bool det_drain_old() {  // (unpipelined) true: it showed the guest something new
    std::unique_lock lk(g.m);
    auto stalled = [] {  // (waiting on the guest: the vblank handler's flip, or the ISR's answer to a trap)
        return (g_det_flip_parked && g.flip_read == g.flip_write) || (g_det_trap_parked && ((g.pgraph_intr & (1u << 20)) || !g.fifo_access));
    };
    ++g_drain_n;
    if (!(g.dma_get.load() == g.dma_put.load() && !g_pusher_busy) && !stalled()) {
        const auto t0 = Clock::now();
        g_det_draining = true;
        g.cv.notify_all();
        auto done = [&] { return (g.dma_get.load() == g.dma_put.load() && !g_pusher_busy) || stalled(); };
        while (!g_drain_cv.wait_for(lk, std::chrono::seconds(2), done))
            std::fprintf(stderr, "[det] GPU drain waiting: get %08x put %08x busy %d parked %d read %u write %u modulo %u\n", g.dma_get.load(),
                         g.dma_put.load(), int(g_pusher_busy.load()), int(g_det_flip_parked), g.flip_read, g.flip_write, g.flip_modulo);
        g_det_draining = false;
        const u64 w = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count());
        g_drain_wait_ns += w;
        if (static const bool tr = std::getenv("VC3_DET_TRACE_DRAIN"); tr) g_drain_causes[g_drain_cause].second += w;
        // (the 10 s report: waits by kind)
        const u32 c = g_drain_cause;
        g_wait_kind[c == 1 ? 0 : c == 3 ? 1 : c == 0x800044 ? 2 : c == 2 ? 4 : (c & 0x1000000) ? 4 : 3] += w;
    }
    if (static const bool tr = std::getenv("VC3_DET_TRACE_DRAIN"); tr) ++g_drain_causes[g_drain_cause].first;
    g_drain_cause = 0;
    if (g_det_writes.empty() && !g_det_irq) return false;
    for (const DetWrite& w : g_det_writes) {
        if (w.report) {
            wr<u64>(w.addr, u64(det::now_ns()));
            wr<u32>(w.addr + 8, w.value);
            wr<u32>(w.addr + 12, 0);
        } else {
            wr<u32>(w.addr, w.value);
        }
    }
    g_det_writes.clear();
    if (g_det_irq) g_det_irq = false, update_irq();
    return true;
}
// (pipelined) Drain to PUT write T (clamped to what the guest sees already .. the latest): true if it showed the
// guest something new.
bool det_drain_to(u64 target) {
    std::unique_lock lk(g.m);
    if (g_vtrap && g_trap_shown && !(g.pgraph_intr & (1u << 20)) && g.fifo_access) {  // (the ISR answered it)
        g_vtrap = false;
        g_trap_pending = g_trap_shown = false;
        if (g_saved_trap.pending) {  // (the GPU thread's own, later trap: shown in its turn)
            g_trap_pending = true;
            g_trap_regs[0] = g_saved_trap.regs[0], g_trap_regs[1] = g_saved_trap.regs[1];
            g_trap_idx = g_saved_trap.idx;
            g_saved_trap.pending = false;
        }
        tf("guest vtrap-go");
        g.cv.notify_all();
    }
    if (g_vtrap) return false;  // (stopped at it, like a GPU parked at a trap)
    u64 T = std::clamp(target, g_vis_idx, g_put_idx);
    auto stalled = [] {
        return (g_det_flip_parked && g.flip_read == g.flip_write) ||
               (g_det_trap_parked && (!g_trap_shown || (g.pgraph_intr & (1u << 20)) || !g.fifo_access));
    };
    auto reached = [&] { return g_done_idx.load(std::memory_order_acquire) >= T; };
    ++g_drain_n;
    if (!reached() && !stalled()) {
        const auto t0 = Clock::now();
        g_guest_waits_gpu = true;
        tf("guest wait cause/T", g_drain_cause, (T << 20) | g_done_idx.load());
        g.cv.notify_all();
        while (!g_drain_cv.wait_for(lk, std::chrono::seconds(2), [&] { return reached() || stalled(); }))
            std::fprintf(stderr, "[det] GPU drain waiting: get %08x put %08x done %llu of %llu (target %llu) parked %d/%d\n", g.dma_get.load(),
                         g.dma_put.load(), (unsigned long long)g_done_idx.load(), (unsigned long long)g_put_idx, (unsigned long long)T,
                         int(g_det_flip_parked), int(g_det_trap_parked));
        g_guest_waits_gpu = false;
        tf("guest waited us/stalled", u64(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count()), stalled());
        const u64 w = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count());
        g_drain_wait_ns += w;
        if (static const bool tr = std::getenv("VC3_DET_TRACE_DRAIN"); tr) g_drain_causes[g_drain_cause].second += w;
        const u32 c = g_drain_cause;
        g_wait_kind[c == 1 ? 0 : c == 3 ? 1 : (c == USER + 0x44 || c == PFIFO + 0x1244) ? 2 : c == 5 ? 4 : (c & 0x1000000) ? 4 : 3] += w;
    }
    if (static const bool tr = std::getenv("VC3_DET_TRACE_DRAIN"); tr) ++g_drain_causes[g_drain_cause].first;
    g_drain_cause = 0;
    // Where the guest's view stops: at T, or (stopped short, parked) where the GPU waits -- everything so far.
    bool at_stall = !reached();
    u64 upto = at_stall ? ~0ull : T;
    bool vtrap_now = false;
    // Kickoff slots patched into a trap after the GPU thread read them (TailSlot above): the trap shows here.
    while (!g_tails.empty() && g_tails.front().idx <= upto) {
        const TailSlot t = g_tails.front();
        g_tails.pop_front();
        if (t.trapped || t.idx <= g_vis_idx) continue;
        const u32 cmd = rd<u32>(t.addr), data = rd<u32>(t.addr + 4);
        if (cmd != 0x00040100 || !data) continue;  // (NO_OPERATION with a parameter, subchannel 0)
        tf("guest vtrap", t.idx, data);
        g_saved_trap.pending = g_trap_pending;  // (not shown: it lies further on)
        if (g_trap_pending) g_saved_trap.regs[0] = g_trap_regs[0], g_saved_trap.regs[1] = g_trap_regs[1], g_saved_trap.idx = g_trap_idx;
        g_vtrap = true;
        g_trap_regs[0] = 0x100;
        g_trap_regs[1] = data;
        g_trap_pending = true;
        g_trap_shown = false;
        g_trap_idx = t.idx;
        T = upto = t.idx;
        at_stall = false;
        vtrap_now = true;
        break;
    }
    bool shown = false;
    while (!g_det_writes.empty() && g_det_writes.front().idx <= upto) {
        const DetWrite& w = g_det_writes.front();
        if (w.report) {
            wr<u64>(w.addr, u64(det::now_ns()));
            wr<u32>(w.addr + 8, w.value);
            wr<u32>(w.addr + 12, 0);
        } else {
            wr<u32>(w.addr, w.value);
        }
        g_det_writes.pop_front();
        shown = true;
    }
    if (g_trap_pending && !g_trap_shown && g_trap_idx <= upto) {
        g_trap_shown = true;
        tf("guest trap-shown cause", g_drain_cause, at_stall);
        g.regs[PGRAPH + 0x704] = g_trap_regs[0];  // TRAPPED_ADDR
        g.regs[PGRAPH + 0x708] = g_trap_regs[1];  // TRAPPED_DATA_LOW
        g.regs[PGRAPH + 0x108] = 1;               // NSOURCE: notification
        g.pgraph_intr |= 1u << 20;  // INTR_ERROR
        update_irq();
        g.cv.notify_all();
        shown = true;
    }
    while (!g_det_marks.empty() && g_det_marks.front().idx <= upto) {
        det::mark_gpu_now(g_det_marks.front().addr, g_det_marks.front().bytes);
        g_det_marks.pop_front();
    }
    if (vtrap_now) {  // (what a GPU parked at the slot shows: the write before done, GET at the slot)
        for (const PutRec& r : g_puts)
            if (r.idx == T) { g_vis_get = r.val - 8; break; }
        g_vis_idx = std::max(g_vis_idx, T - 1);
        shown = true;
    } else if (at_stall) {
        g_vis_idx = std::max(g_vis_idx, g_done_idx.load());
        g_vis_get = g.dma_get.load();  // (parked: a fixed point)
    } else if (T > g_vis_idx) {
        for (const PutRec& r : g_puts)
            if (r.idx == T) { g_vis_get = r.val; break; }
        g_vis_idx = T;
        shown = true;
    }
    while (!g_puts.empty() && g_puts.front().idx <= g_vis_idx) g_puts.pop_front();
    return shown;
}
// (pipelined) The PUT write the lag reaches now: the last one written at least the lag ago.
u64 det_lag_target() {
    std::lock_guard lk(g.m);
    const s64 now = det::now_ns();
    u64 t = g_vis_idx;
    for (const PutRec& r : g_puts) {
        if (r.t > now) break;
        t = r.idx;
    }
    return t;
}
bool det_drain() { return det_pipe() ? det_drain_to(~0ull) : det_drain_old(); }  // (all of it)
bool det_drain_lagged() { return det_pipe() ? det_drain_to(det_lag_target()) : det_drain_old(); }
// (pipelined) A GET read: lagged, or -- polled again without new commands -- one PUT write further.
void det_drain_get() {
    u64 target;
    {
        std::lock_guard lk(g.m);
        const bool polling = g_put_idx == g_get_seen_put && g_vis_idx == g_get_seen_vis;
        target = polling ? g_vis_idx + 1 : ~0ull;
    }
    det_drain_to(target == ~0ull ? det_lag_target() : target);
    std::lock_guard lk(g.m);
    tf("guest get vis/get", (g_vis_idx << 20) | g_put_idx, g_vis_get);
    g_get_seen_put = g_put_idx;
    g_get_seen_vis = g_vis_idx;
}
void det_drain_hook() { det_drain(); }
bool det_idle_hook() {  // (nothing to run: what the lag shows; later commands show at their own lag events)
    g_drain_cause = 3;
    return det_drain_lagged();
}
void det_lag_event() {
    g_drain_cause = 5;
    det_drain_lagged();
}
void det_drain_timer(s64 at, s64 every) {
    det::schedule(at, [at, every] {
        g_drain_cause = 2;
        det_drain();
        det_drain_timer(at + every, every);
    });
}
// Deterministic mode: the vblank at its wall clock time, steered like vblank_thread's (halfway between two display
// refreshes, so each game frame gets its own refresh). The virtual clock only runs to within 2 ms of the wall clock
// (det::pace), and on its own it drifts against the display: a picture shown twice now and then, another skipped
// -- the judder of issue #12. Only when the game runs ahead of the wall clock (a late frame shows at once).
unsigned g_det_late[4] = {};  // vblanks on time (1 ms), late 1-5 ms, 5-10 ms, more
void det_vblank_time(s64 v) {
    static const bool off = std::getenv("VC3_DET_VSYNC_LOCK") && !std::strcmp(std::getenv("VC3_DET_VSYNC_LOCK"), "0");  // (testing)
    if (off) return;
    static u64 seen_reports = 0;
    if (g_vs_locked.load(std::memory_order_relaxed)) {
        if (const u64 r = g_vs_reports.load(std::memory_order_acquire); r != seen_reports) {
            seen_reports = r;
            const double period = 1e9 / 60.0;
            const double target = double(g_vs_report_ns.load(std::memory_order_relaxed)) +
                                  period / double(g_vs_per_vblank.load(std::memory_order_relaxed)) * g_vs_phase.load(std::memory_order_relaxed);
            double err = std::fmod(target - double(to_ns(det::wall_time(v))), period);
            if (err > period / 2) err -= period;
            if (err < -period / 2) err += period;
            det::shift_wall(s64(err * 0.1));
        }
    }
    auto due = det::wall_time(v);
    const auto now = Clock::now();
    // Late by half a frame or more: the clock moves on by whole frames (the picture stays up a refresh longer, the
    // phase stays). Caught up instead, the following vblanks came at once -- two game frames in one refresh, one
    // never shown.
    if (const s64 late = std::chrono::duration_cast<std::chrono::nanoseconds>(now - due).count(); late > 8'333'333) {
        constexpr double kPeriod = 1e9 / 60.0;
        det::hold_back(s64(std::floor(double(late) / kPeriod + 0.5) * kPeriod));
        due = det::wall_time(v);
    }
    {  // (the 10 s report) how late the vblanks come
        const double late = std::chrono::duration<double, std::milli>(now - due).count();
        ++g_det_late[late <= 1 ? 0 : late < 5 ? 1 : late < 10 ? 2 : 3];
        if (late > 1) tf("vblank-late-us", u64(late * 1000));
    }
    if (now < due) platform::sleep_until(due);
}

void det_vblank(u64 n) {  // vblank n at n/60 s of virtual time
    det::schedule(s64(n * 1'000'000'000ull / 60), [n] {
        if (static const char* e = std::getenv("VC3_DET_TRACE_FRAME"); e && std::strchr(e, ':'))
            g_tf_on = n >= std::strtoull(e, nullptr, 10) && n <= std::strtoull(std::strchr(e, ':') + 1, nullptr, 10);
        tf("guest vblank", n);
        g_drain_cause = 1;
        det_drain_lagged();
        if (n % 600 == 0) {  // (every 10 s of game time: how much the guest waited for the GPU thread)
            int64_t slept = 0, behind = 0;
            det::take_timing(slept, behind);
            std::fprintf(stderr, "[det] last 10 s: %llu GPU drains, the game waited %.0f ms for the GPU thread%s; vblanks on time %u, "
                         "late 1-5 ms %u, 5-10 ms %u, more %u; fell behind the clock by %.0f ms; waits: vblank %.0f, idle %.0f, GET %.0f, "
                         "registers %.0f, lag events and writes %.0f ms; GPU parked at %llu flips %.0f ms, %llu traps %.0f ms\n",
                         (unsigned long long)g_drain_n.exchange(0), double(g_drain_wait_ns.exchange(0)) / 1e6, det_pipe() ? "" : " (not pipelined)",
                         g_det_late[0], g_det_late[1], g_det_late[2], g_det_late[3], double(behind) / 1e6, double(g_wait_kind[0]) / 1e6,
                         double(g_wait_kind[1]) / 1e6, double(g_wait_kind[2]) / 1e6, double(g_wait_kind[3]) / 1e6, double(g_wait_kind[4]) / 1e6,
                         (unsigned long long)g_park_n[0].exchange(0), double(g_park_ns[0].exchange(0)) / 1e6,
                         (unsigned long long)g_park_n[1].exchange(0), double(g_park_ns[1].exchange(0)) / 1e6);
            {
                std::lock_guard lk(g.m);
                for (u64& x : g_wait_kind) x = 0;
            }
            for (unsigned& x : g_det_late) x = 0;
            if (static const bool tr = std::getenv("VC3_DET_TRACE_DRAIN"); tr) {
                std::lock_guard lk(g.m);
                for (const auto& [c, v] : g_drain_causes) std::fprintf(stderr, "[det]   cause %06x: %llu drains, %.0f ms\n", c, (unsigned long long)v.first, double(v.second) / 1e6);
                g_drain_causes.clear();
            }
        }
        io::det_latch(n);  // the controls the game sees this frame (netplay: both players', may wait)
        det_vblank_time(s64(n * 1'000'000'000ull / 60));
        vblank_tick();
        // VC3_DET_HASH=N (testing): every N vblanks, a hash of guest RAM without the GPU's pages (two runs
        // with the same inputs must print the same).
        if (static const u64 every = std::getenv("VC3_DET_HASH") ? std::strtoull(std::getenv("VC3_DET_HASH"), nullptr, 10) : 0; every && n % every == 0) {
            u64 h = 1469598103934665603ull;
            for (u32 pg = 0; pg < (mem::kRamSize >> 12); ++pg) {
                if (det::gpu_page(pg)) continue;
                const u64* q = reinterpret_cast<const u64*>(host_ptr(pg << 12));
                for (int i = 0; i < 512; ++i) h = (h ^ q[i]) * 1099511628211ull;
            }
            std::fprintf(stderr, "[det] vblank %llu ticks %llu hash %016llx\n", (unsigned long long)n, (unsigned long long)det::g_ticks, (unsigned long long)h);
        }
        det_vblank(n + 1);
    });
}

void vblank_thread() {
    platform::set_thread_priority(platform::Priority::kTimeCritical);  // a late tick is a late game frame
    constexpr double kPeriod = 1e9 / 60.0;
    double period = kPeriod;
    auto next = Clock::now();
    u64 seen_reports = 0;
    for (;;) {
        if (pause::active()) {  // the pause menu: no vblanks (the game stands still)
            platform::sleep_for(std::chrono::milliseconds(5));
            next = Clock::now();
            continue;
        }
        // VC3_FAST_UNTIL=S (testing): run the game's frame clock VC3_FAST_FACTOR times
        // faster (default 4) for its first S seconds of run time -- to reach a late scene in a
        // scripted run quickly, then play it at normal speed.
        static const double fast_until = std::getenv("VC3_FAST_UNTIL") ? std::atof(std::getenv("VC3_FAST_UNTIL")) : 0;
        static const double fast_factor = std::getenv("VC3_FAST_FACTOR") ? std::max(1.0, std::atof(std::getenv("VC3_FAST_FACTOR"))) : 4.0;
        // VC3_FAST_STOP_VBLANK=N (testing): normal speed from display vblank N (the VC3_WINDOW_SHOT numbers).
        static const u64 fast_stop_vb = std::getenv("VC3_FAST_STOP_VBLANK") ? std::strtoull(std::getenv("VC3_FAST_STOP_VBLANK"), nullptr, 10) : 0;
        const int sfast = g_script_fast.load(std::memory_order_relaxed);  // an input script's "fast N"
        const bool fast = sfast > 1 || (fast_until > 0 && log::uptime() < fast_until && !g_fast_stop.load(std::memory_order_relaxed) &&
                          (!fast_stop_vb || g_display_seq.load(std::memory_order_relaxed) < fast_stop_vb));
        // The fast-forward cheat: VC3_CHEAT_FAST_FORWARD times as fast while its key is held.
        static const double hold_factor = std::getenv("VC3_CHEAT_FAST_FORWARD") ? std::atof(std::getenv("VC3_CHEAT_FAST_FORWARD")) : 0;
        const int scene = g_scene_fast.load(std::memory_order_relaxed);
        const bool hold = (hold_factor > 1 && g_fast_hold.load(std::memory_order_relaxed)) || scene > 1;
        {  // (for the log) the speed a fast-forward reached, when it ends
            static bool was = false;
            static u64 f0 = 0;
            static Clock::time_point t0;
            if (hold && !was) f0 = g.frames, t0 = Clock::now();
            if (!hold && was) {
                const double s = std::chrono::duration<double>(Clock::now() - t0).count();
                if (s > 0.5)
                    std::fprintf(stderr, "[nv2a] fast-forward: %.1f s at %.2fx (asked %.0fx), tick period %.4f ms\n", s, double(g.frames - f0) / (s * 60.0),
                                 hold_factor, period / 1e6);
            }
            was = hold;
        }
        // VC3_SLOW_AFTER=V:F (testing): from guest vblank V on, the frame clock F times slower (every frame
        // of a scene captured by a slow renderer, e.g. VC3_WINDOW_SHOT without dropped frames).
        static const double slow_after = std::getenv("VC3_SLOW_AFTER") ? std::atof(std::getenv("VC3_SLOW_AFTER")) : 0;
        static const double slow_factor = [] {
            const char* e = std::getenv("VC3_SLOW_AFTER");
            const char* c = e ? std::strchr(e, ':') : nullptr;
            return c ? std::max(1.0, std::atof(c + 1)) : 4.0;
        }();
        // VC3_CAM_SLOW=F (dev, with VC3_CAM_NEAR): F times slower while the camera is near the spot (every frame shot).
        static const double cam_slow = std::getenv("VC3_CAM_SLOW") ? std::max(1.0, std::atof(std::getenv("VC3_CAM_SLOW"))) : 1.0;
        const double slow = slow_after > 0 && double(g.frames) >= slow_after ? slow_factor
                            : cam_slow > 1 && pgraph::glb::g_cam_near.load(std::memory_order_relaxed) ? cam_slow : 1.0;
        // Phase-locked loop: steer the tick to fall halfway between two display refreshes. Not while fast-forwarding
        // (the ticks don't follow the display then; steering them pulled the period to its 1% limit, so the game ran
        // 1% off after a fast-forward until the lock pulled it back, and held the fast-forward to ~7.6x of 8x): the period stays as it was and the lock picks up again.
        if (hold || fast) {
            seen_reports = g_vs_reports.load(std::memory_order_acquire);
        } else if (g_vs_locked.load(std::memory_order_relaxed)) {
            const u64 r = g_vs_reports.load(std::memory_order_acquire);
            if (r != seen_reports) {
                seen_reports = r;
                // Where between two refreshes the tick falls (g_vs_phase).
                const double phase = g_vs_phase.load(std::memory_order_relaxed);
                const double target = double(g_vs_report_ns.load(std::memory_order_relaxed)) +
                                      period / double(g_vs_per_vblank.load(std::memory_order_relaxed)) * phase;
                double err = std::fmod(target - double(to_ns(next)), period);  // where the next tick should move
                if (err > period / 2) err -= period;
                if (err < -period / 2) err += period;
                next += std::chrono::nanoseconds(s64(err * 0.1));
                period = std::clamp(period + err * 0.005, kPeriod * 0.99, kPeriod * 1.01);
            }
        } else {
            period += (kPeriod - period) * 0.01;  // relax back to the nominal rate
        }
        next += std::chrono::nanoseconds(s64(hold ? period / std::min(scene > 1 ? double(scene) : hold_factor, 16.0) : fast ? period / (sfast > 1 ? std::min(double(sfast), 16.0) : fast_factor) : period * slow));
        const auto now = Clock::now();
        if (now > next + std::chrono::milliseconds(50)) next = now;  // fell far behind: resync
        platform::sleep_until(next);
        vblank_tick();
    }
}

// ------------------------------------------------------------------ registers
u32 scanline() {
    const auto us = gpu_clock_ns() / 1000;
    return u32((us % 16667) * 525 / 16667);  // 525 lines per frame, vblank after line 480
}

// Registers the GPU thread changes or works from (pipelined deterministic mode: a guest access drains first): the
// command FIFO, the graphics engine, the user area (PUT / GET / REF). Not the rest (the memory controller's flush
// status is polled a lot; interrupt status changes only at drains and vblanks).
bool gpu_side(u32 r) { return (r >= PFIFO && r < PFIFO + 0x2000) || (r >= PGRAPH && r < PGRAPH + 0x2000) || r >= USER; }

u32 reg_read(void*, u32 addr, unsigned size) {
    if (det_pipe() && gpu_side((addr - kBase) & ~3u)) {  // (the GPU at a fixed point)
        const u32 r = (addr - kBase) & ~3u;
        g_drain_cause = r;
        if (r == USER + 0x44 || r == PFIFO + 0x1244) {
            det_drain_get();
            std::lock_guard lk(g.m);
            return g_vis_get;
        }
        if (r == PGRAPH + 0x100 || r == PGRAPH + 0x108 || r == PGRAPH + 0x704 || r == PGRAPH + 0x708 || r == PGRAPH + 0x71C ||
            r == PGRAPH + 0x720)
            det_drain_lagged();  // (the ISR's registers)
        else
            det_drain();
    }
    std::lock_guard lk(g.m);
    const u32 off = addr - kBase;
    const u32 r = off & ~3u;
    u32 v = 0;
    switch (r) {
        case PMC + 0x000: v = 0x02A000A2; break;  // BOOT_0: NV2A A2
        case PMC + 0x100: v = g.pmc_intr; break;
        case PMC + 0x140: v = g.pmc_intr_en; break;
        case PFIFO + 0x400: v = 0x10; break;   // RUNOUT_STATUS: empty
        case PFIFO + 0x1214: v = 0x10; break;  // CACHE1_STATUS: empty
        case PFIFO + 0x1240: v = g.dma_put; break;
        case PFIFO + 0x1244: v = g.dma_get; break;
        case PFIFO + 0x124C: v = g.subroutine.load(); break;  // CACHE1_DMA_SUBROUTINE
        case PTIMER + 0x400: case PTIMER + 0x410: {
            const u64 ns = u64(gpu_clock_ns());  // (deterministic mode: the virtual clock -- D3D times its GPU waits with it)
            static const bool tr = std::getenv("VC3_TRACE_PTIMER") != nullptr;
            if (tr) std::fprintf(stderr, "[ptimer] read at t %lld\n", (long long)det::now_ns());
            v = r == PTIMER + 0x400 ? u32(ns) & ~0x1Fu : u32(ns >> 32) & 0x1FFFFFFF;
            break;
        }
        case PFB + 0x200: v = 3; break;               // CFG0
        case PFB + 0x20C: v = mem::kRamSize; break;  // CSTATUS: memory size
        case PGRAPH + 0x100: v = g.pgraph_intr; break;
        case PGRAPH + 0x140: v = g.pgraph_intr_en; break;
        case PGRAPH + 0x700: v = 0; break;  // STATUS: idle
        case PGRAPH + 0x710:  // SURFACE: flip queue
            v = (g.regs[r] & 0x888FFFFFu) | (g.flip_write & 7) << 20 | (g.flip_read & 7) << 24 | (g.flip_modulo & 7) << 28;
            break;
        case PCRTC + 0x100: v = g.pcrtc_intr; break;
        case PCRTC + 0x140: v = g.pcrtc_intr_en; break;
        case PCRTC + 0x800: v = g.pcrtc_start; break;
        case PCRTC + 0x808: {  // RASTER: line + vblank flag
            const u32 line = scanline();
            v = line | (line >= 480 ? 0x10000 : 0);
            break;
        }
        case USER + 0x40: v = g.dma_put; break;
        case USER + 0x44: v = g.dma_get; break;
        case USER + 0x48: v = g.ref.load(); break;
        default:
            if (r == PRMCIO + 0x3D8) {  // VGA input status 1 (0x3DA): bit 3 vblank, bit 0 display disabled
                const u32 line = scanline();
                v = (line >= 480 ? 0x08080808u : 0) | 0x01010101u;
            } else {
                v = g.regs[r];
            }
    }
    if (trace()) std::fprintf(stderr, "[nv2a] r %06x -> %08x\n", off, v);
    if (size < 4) v = (v >> (8 * (off & 3))) & ((1u << (8 * size)) - 1);
    return v;
}

bool g_det_put = false;  // (under g.m) the guest moved PUT: drain once the register write is done
void reg_write_locked(void*, u32 addr, u32 v, unsigned size);
void reg_write(void* p, u32 addr, u32 v, unsigned size) {
    // (Pipelined: any register but PUT -- the GPU stopped at a fixed point first. PUT: it runs on by itself.)
    if (det_pipe()) {
        const u32 r = (addr - kBase) & ~3u;
        // (Not for PUT, the interrupt acknowledge, the FIFO access and the flip increment: they only let the GPU on.)
        if (r != PFIFO + 0x1240 && r != USER + 0x40 && r != PGRAPH + 0x100 && r != PGRAPH + 0x720 && r != PGRAPH + 0x71C && gpu_side(r))
            g_drain_cause = 0x1000000 | r, det_drain();
        if (r == PMC + 0x200) g_drain_cause = 0x1000000 | r, det_drain();  // (may reset GET)
    }
    reg_write_locked(p, addr, v, size);
    if (det::g_on) {
        bool put;
        {
            std::lock_guard lk(g.m);
            put = g_det_put;
            g_det_put = false;
        }
        if (put && !det_pipe()) det_drain();
    }
}
void reg_write_locked(void*, u32 addr, u32 v, unsigned size) {
    std::lock_guard lk(g.m);
    const u32 off = addr - kBase;
    const u32 r = off & ~3u;
    if (size < 4) {  // merge partial writes into the register file
        const u32 shift = 8 * (off & 3), mask = ((1u << (8 * size)) - 1) << shift;
        v = (g.regs[r] & ~mask) | ((v << shift) & mask);
    }
    if (trace()) std::fprintf(stderr, "[nv2a] w %06x = %08x\n", off, v);
    g.regs[r] = v;
    if (r == PFIFO + 0x122C) g_dma_instance.store(v, std::memory_order_release);
    switch (r) {
        case PMC + 0x100: g.pmc_intr &= ~v; update_irq(); break;
        case PMC + 0x140: g.pmc_intr_en = v; update_irq(); break;
        case PMC + 0x200:  // ENABLE: resetting PFIFO/PGRAPH clears the get pointer
            if (v & 0x1100) {
                g.dma_get = 0;
                if (det_pipe()) det_get_reset_locked();
            }
            break;
        case PFIFO + 0x1240:
            if (det_pipe()) det_put_locked(v);
            g.dma_put = v; g.cv.notify_all(); if (det::g_on) g_det_put = true; break;
        case PFIFO + 0x1244: g.dma_get = v; if (det_pipe()) det_get_reset_locked(); break;
        case PGRAPH + 0x100: g.pgraph_intr &= ~v; update_irq(); g.cv.notify_all(); tf("guest intr-ack", v); break;
        case PGRAPH + 0x140: g.pgraph_intr_en = v; update_irq(); break;
        case PGRAPH + 0x720: g.fifo_access = v & 1; if (det::g_on) g_release_vt = det::now_ns(); g.cv.notify_all(); tf("guest fifo-access", v); break;
        case PGRAPH + 0x710:  // SURFACE
            g.flip_write = (v >> 20) & 7;
            g.flip_read = (v >> 24) & 7;
            g.flip_modulo = (v >> 28) & 7;
            g.cv.notify_all();
            break;
        case PGRAPH + 0x71C:  // INCREMENT: bit 1 advances READ_3D (D3D's vblank handler, after a flip)
            tf("guest increment", v);
            if ((v & 2) && g.flip_modulo) g.flip_read = (g.flip_read + 1) % g.flip_modulo;
            if (det::g_on) g_release_vt = det::now_ns();
            g.cv.notify_all();
            break;
        case PCRTC + 0x100: g.pcrtc_intr &= ~v; update_irq(); break;
        case PCRTC + 0x140: g.pcrtc_intr_en = v; update_irq(); break;
        case PCRTC + 0x800: g.pcrtc_start = v; pgraph::glb::note_scanout(v); break;
        case PFB + 0x410: g.regs[r] = v & ~0x10000u; break;  // WBC: write-back cache flush completes at once
        case USER + 0x40:
            tf("put-reg", v, g.dma_get.load());
            if (g_tf_on.load(std::memory_order_relaxed)) {
                const u32 b = dma_base((g.regs[PFIFO + 0x122C] & 0xFFFF) << 4);
                tf("guest tail", (u64(ram32(b + v - 8)) << 32) | ram32(b + v - 4), v);
            }
            if (det_pipe()) det_put_locked(v);
            g.dma_put = v; g.cv.notify_all(); break;
        case USER + 0x44: g.dma_get = v; if (det_pipe()) det_get_reset_locked(); break;
        default: break;
    }
}

// ------------------------------------------------------------------ display
// The window draws with its own GL context, which shares textures with the GPU
// thread's: rendered frames go from GPU memory to the window without a round trip
// through guest RAM (CPU-drawn frames are uploaded from RAM).
SDL_GLContext g_glctx = nullptr;
bool g_vulkan = false;  // the window presents through Vulkan (vk_present.cpp)
GLuint g_ram_tex = 0, g_cur_tex = 0, g_read_fbo = 0;
int g_cur_w = 0, g_cur_h = 0;
GLuint g_src_tex = 0;  // picture shown by the next present
int g_src_w = 640, g_src_h = 480;
bool g_src_from_ram = true;
// The current picture as RGBA bytes, g_src_w x g_src_h (screenshots).
void read_picture(std::vector<u8>& rgba) {
#ifdef VC3_HAVE_VULKAN
    if (g_vulkan) {
        int w = 0, h = 0;
        if (!vkp::read_picture(rgba, w, h)) rgba.assign(size_t(g_src_w) * size_t(g_src_h) * 4, 0);
        for (size_t i = 0; i + 3 < rgba.size(); i += 4) std::swap(rgba[i], rgba[i + 2]);  // BGRA -> RGBA
        return;
    }
#endif
    rgba.resize(size_t(g_src_w) * size_t(g_src_h) * 4);
    glGetTextureImage(g_src_tex, 0, GL_RGBA, GL_UNSIGNED_BYTE, GLsizei(rgba.size()), rgba.data());
}

}  // namespace
namespace pgraph::glb { u64 gpu_guest_flips() { return g.flips.load(std::memory_order_relaxed); } }
// (netplay, each frame) This PC's GPU thread against the model, over the last second: its real work (time not
// parked or waiting) per KB of commands. 1: slower than the model (the game would wait for it: the model should
// slow down), -1: clearly faster (the model may speed up, showing pictures sooner), 0 in between. (Measured, not
// from the game's waits: waits that a slower model doesn't cure ran the model away to few pictures a second.)
int det_gpu_load() {
    static int frames = 0, state = 0;
    static auto t0 = Clock::now();
    static u64 idle0 = g_gpu_idle_ns.load() + g_gpu_wait_ns.load(), bytes0 = 0;
    if (++frames < 60) return state;
    frames = 0;
    const auto t = Clock::now();
    const u64 idle = g_gpu_idle_ns.load() + g_gpu_wait_ns.load(), span = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(t - t0).count());
    u64 bytes;
    { std::lock_guard lk(g.m); bytes = g_model_bytes; }
    const u64 db = bytes - bytes0, dw = span > idle - idle0 ? span - (idle - idle0) : 0;
    t0 = t, idle0 = idle, bytes0 = bytes;
    if (db < 256 * 1024 || g_cost_ns_kb <= 0) return state = 0;  // (loading: too little to judge)
    const s64 need = s64(dw * 1024 / db) * 115 / 100;  // (+15%: the frames vary)
    state = need > g_cost_ns_kb ? 1 : need < g_cost_ns_kb * 85 / 100 ? -1 : 0;
    if (static const bool tr = std::getenv("VC3_TRACE_COST"); tr)
        std::fprintf(stderr, "[det] GPU thread %llu ns/KB (+15%%: %lld) over %llu KB, model %lld\n", (unsigned long long)(dw * 1024 / db),
                     (long long)need, (unsigned long long)(db / 1024), (long long)g_cost_ns_kb);
    return state;
}
// (netplay, at fixed frames, the same on both PCs) slower / faster modelled GPU.
void det_cost_adapt(int dir, u32 frame) {
    if (!dir || g_cost_ns_kb <= 0) return;
    const s64 k = std::clamp<s64>(g_cost_ns_kb + (dir > 0 ? 2000 : -1000), 12000, 24000);  // (more: pictures skipped)
    if (k == g_cost_ns_kb) return;
    g_cost_ns_kb = k;
    static u32 last_log = 0;
    if (frame - last_log >= 600 || dir > 0) {
        last_log = frame;
        std::fprintf(stderr, "[det] frame %u: modelled GPU %lld ns/KB (%s)\n", frame, (long long)k, dir > 0 ? "a PC waited for its GPU" : "both kept up");
    }
}


void init_hardware() {
    if (!mem::map_ram_alias(kBase + PRAMIN, kRaminRamOffset, kRaminSize))
        std::fprintf(stderr, "[nv2a] failed to map PRAMIN\n");
    // Everything except PRAMIN goes through the trap handler.
    mmio::register_range(kBase, PRAMIN, "nv2a", reg_read, reg_write);
    mmio::register_range(kBase + USER, 0x01000000 - USER, "nv2a-user", reg_read, reg_write);
    pgraph::init(pgraph::Host{g.kelvin.data(), [](u32 inst) { return dma_base(inst); },
                              [](u32 inst) { return inst ? ramin32(inst + 4) + 1 : 0u; }});
    std::thread(gpu_thread).detach();
    if (det::g_on) {
        det_vblank(1);
        if (det_pipe()) {
            det::set_idle_hook(det_idle_hook);
            det::set_mark_hook(det_mark_hook);
            const char* us = std::getenv("VC3_DET_DRAIN_US");
            if (const s64 every = s64(us ? std::atoll(us) : 0) * 1000; every > 0) det_drain_timer(every, every);
        } else {
            det::set_post_hook(det_drain_hook);
        }
    }
    else std::thread(vblank_thread).detach();
}

void set_scanout(u32 addr) {
    std::lock_guard lk(g.m);
    g.pcrtc_start = addr;
    pgraph::glb::note_scanout(addr);
}

namespace {
// Display refresh state, updated about once a second from the window's display.
SDL_Window* g_window = nullptr;
bool g_vsync = true;
// VC3_CROSSHAIR=on|off and VC3_CROSSHAIR_SIZE (1 = 100%) at start; set_crosshair while playing.
std::atomic<int> g_crosshair_on{-1};  // which players get one: bit 0 player 1, bit 1 player 2 (-1: from the environment)
std::atomic<float> g_crosshair_size{-1.0f};
// Crosshair colors (0xRRGGBB) per player: VC3_CROSSHAIR_COLOR_P1/_P2 at start, set_crosshair_color while playing.
std::atomic<uint32_t> g_crosshair_rgb[2] = {0xFF2828u, 0x288CFFu};
double g_refresh = 0;  // Hz
int g_vs_k = 0;        // refreshes per guest vblank if lockable, else 0
bool g_present_blocks = false;  // presents wait for vsync
// Windows presentation (choose_pacing): 0 a vsync'd present every refresh, locked on the presents' own
// timing; 1 OpenGL in a window: presents don't wait; 2 fullscreen: each new picture once, vsync'd.
// 1 and 2 lock the game's timer on the desktop compositor's refresh times. -1: to be chosen again.
int g_pacing = -1;
bool g_dwm_mode = false;        // presents don't wait (mode 1)
bool g_fresh_only = false;      // only new pictures are presented (modes 1, 2)
bool g_dwm_lock = false;        // the lock follows the compositor's timing (modes 1, 2)
bool g_dwm_failed = false;      // no compositor timing: mode 0 for good
bool g_lock_off = false;        // auto_lock_check: the compositor lock turned off (trial or for good)
u64 g_skipped_total = 0;        // pictures never presented (a newer one came first), since start

void update_display_mode() {
    const SDL_DisplayMode* m = g_window ? SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(g_window)) : nullptr;
    const double r = m ? double(m->refresh_rate) : 0;
    if (r == g_refresh) return;
    g_refresh = r;
    const long k = std::lround(r / 60.0);
    // A multiple of 60 Hz (+-1 Hz): one guest vblank every k refreshes (the game runs at
    // the display's rate, e.g. 59.94). Any faster display: guest vblanks fall on
    // refreshes picked by an accumulator, averaging exactly 60 Hz (e.g. 144 Hz: 2,3,2,3,2...),
    // so the cadence is fixed instead of depending on how two free clocks line up.
    static const bool no_lock = std::getenv("VC3_VSYNC_LOCK") && !std::strcmp(std::getenv("VC3_VSYNC_LOCK"), "0");
    g_vs_k = g_vsync && !no_lock && k >= 1 && k <= 4 && std::fabs(r / double(k) - 60.0) < 1.0 ? int(k) : 0;
    g_vs_per_vblank = std::max(1, g_vs_k);
    // Presents wait for vsync only where that is needed: to measure the refresh for
    // the lock, or on platforms whose windows could tear. A Wayland compositor never
    // shows a torn window, so there a non-blocking present simply hands it the newest
    // picture, and a busy compositor can't hold the present loop up.
    const bool wayland = !std::strcmp(SDL_GetCurrentVideoDriver(), "wayland");
    const bool block = g_vsync && (g_vs_k || !wayland);
    g_present_blocks = block;
#ifdef VC3_HAVE_VULKAN
    if (g_vulkan) vkp::set_vsync(block);
    else
#endif
        SDL_GL_SetSwapInterval(block ? 1 : 0);
    g_pacing = -1;
    std::fprintf(stderr, "[present] display %dx%d @ %.2f Hz: %s, %s presents\n", m ? m->w : 0, m ? m->h : 0, r,
                 g_vs_k ? "game timer phase-locked to vsync when presents keep pace" : "game on its own 60 Hz timer",
                 block ? "vsync-paced" : "non-blocking");
#ifdef _WIN32
    if (const std::string dm = platform::display_mode_text(); !dm.empty()) std::fprintf(stderr, "[present] Windows display mode: %s\n", dm.c_str());
#endif
    if (!g_vs_k) g_vs_locked = false;
}

// Called after each present while lockable: measure the real refresh interval and
// lock the guest vblank to it only while presents keep pace with the display.
// Linux, Vulkan with present-wait, presents every refresh: the lock follows when pictures actually reach the
// screen (vkp::shown_clock), not when presents return -- on GNOME (Mutter, Wayland) presents came back every
// 16.71 ms on a 16.68 ms display (the compositor's frame scheduling), the timer locked to that slower clock and
// ~70 pictures a minute were shown twice: judder everywhere. Same median and steering as the Windows display
// clock. VC3_SHOWN_CLOCK=0: present returns as before.
bool report_shown_clock() {
#ifdef VC3_HAVE_VULKAN
    static const bool off = std::getenv("VC3_SHOWN_CLOCK") && !std::strcmp(std::getenv("VC3_SHOWN_CLOCK"), "0");
    long long vb = 0;
    unsigned long long cnt = 0;
    if (off || !g_vulkan || !vkp::shown_clock(vb, cnt)) return false;
    static bool announced = false;
    if (!announced) {
        announced = true;
        std::fprintf(stderr, "[present] timer clock: when pictures reach the screen (present-wait)\n");
    }
    static unsigned long long last_cnt = 0;
    static long long last_vb = 0;
    if (cnt == last_cnt) return true;
    const unsigned long long jump = cnt - last_cnt;
    last_cnt = cnt;
    static std::deque<double> steps;
    if (last_vb && jump >= 1 && jump <= 8 && vb > last_vb) steps.push_back(double(vb - last_vb) / double(jump));
    last_vb = vb;
    while (steps.size() > 120) steps.pop_front();
    if (steps.size() < 30 || g_refresh <= 0) return true;
    static std::vector<double> sorted;
    sorted.assign(steps.begin(), steps.end());
    std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
    const double per_ms = sorted[sorted.size() / 2] / 1e6, expected = 1000.0 / g_refresh;
    const bool ok = std::fabs(per_ms - expected) < (g_vs_locked ? 0.01 : 0.005) * expected;
    if (ok && !g_vs_locked) {
        g_vs_locked = true;
        std::fprintf(stderr, "[present] phase-locked to the screen (%.3f ms refresh)\n", per_ms);
    } else if (!ok && g_vs_locked) {
        g_vs_locked = false;
        std::fprintf(stderr, "[present] screen lock released (%.3f ms refresh)\n", per_ms);
    }
    if (ok && cnt % u64(std::max(1, g_vs_k)) == 0) {
        g_vs_report_ns.store(vb, std::memory_order_relaxed);
        g_vs_reports.fetch_add(1, std::memory_order_release);
    }
    return true;
#else
    return false;
#endif
}
void on_refresh(Clock::time_point now) {
    static Clock::time_point last{};
    static double ema = 0;
    static int good = 0, bad = 0;
    static u64 count = 0;
    const double expected = 1000.0 / g_refresh;
    const double dt = std::chrono::duration<double, std::milli>(now - last).count();
    last = now;
    if (dt > 100.0) { ema = expected; good = bad = 0; return; }
    ema = ema * 0.95 + dt * 0.05;
    // Presents must keep the display's own rate closely (0.5%): on Windows, OpenGL presents in a window
    // came back every 17.0-17.3 ms on a 16.68 ms display (missing compositor frames); the lock then
    // followed that slipping clock and the game's speed wobbled ("super jumpy"). Off the mark, the
    // game keeps its steady 60 Hz timer instead. Once locked, it holds within 1% (the timer's own
    // range): a display a little off its nominal rate (a CRT modeline at 59.7 Hz) doesn't flap.
    const bool ok = std::fabs(ema - expected) < (g_vs_locked ? 0.01 : 0.005) * expected;
    good = ok ? good + 1 : 0;
    bad = ok ? 0 : bad + 1;
    if (!g_vs_locked && good > 30) {  // ~0.5 s of presents on time (after a fullscreen switch: re-lock soon)
        g_vs_locked = true;
        std::fprintf(stderr, "[present] phase-locked to vsync (%.3f ms refresh)\n", ema);
    } else if (g_vs_locked && bad > 60) {
        g_vs_locked = false;
        std::fprintf(stderr, "[present] vsync lock released (%.3f ms refresh)\n", ema);
    }
    // Only refreshes that came on time are reported (a late one has no useful phase).
    if (g_vs_locked && ++count % u64(g_vs_k) == 0 && dt < 1.5 * expected) {
        g_vs_report_ns.store(to_ns(now), std::memory_order_relaxed);
        g_vs_reports.fetch_add(1, std::memory_order_release);
    }
}

}  // namespace

bool wants_vulkan_window() {
#ifdef VC3_HAVE_VULKAN
    const char* r = std::getenv("VC3_RENDERER");
    return r && !std::strcmp(r, "vulkan");
#else
    return false;
#endif
}

bool init(SDL_Window* window) {
    g_window = window;
#ifdef VC3_HAVE_VULKAN
    if (wants_vulkan_window()) {
        const char* vs = std::getenv("VC3_VSYNC");
        g_vsync = !(vs && !std::strcmp(vs, "0"));
        if (!vkp::init(window)) {
            std::fprintf(stderr, "[present] Vulkan presentation unavailable\n");
            return false;
        }
        g_vulkan = true;
        update_display_mode();
        return true;
    }
#endif
    g_glctx = SDL_GL_CreateContext(window);
    if (!g_glctx) return false;
    SDL_GL_MakeCurrent(window, g_glctx);
    const char* vs = std::getenv("VC3_VSYNC");
    g_vsync = !(vs && !std::strcmp(vs, "0"));
    glCreateTextures(GL_TEXTURE_2D, 1, &g_ram_tex);
    glTextureStorage2D(g_ram_tex, 1, GL_RGBA8, 640, 480);
    glCreateFramebuffers(1, &g_read_fbo);
    g_src_tex = g_ram_tex;
    std::fprintf(stderr, "[present] OpenGL %s on %s, vsync %s\n", reinterpret_cast<const char*>(glGetString(GL_RENDERER)),
                 SDL_GetCurrentVideoDriver(), g_vsync ? "on" : "off");
    // Let the GPU thread share this context's objects (it creates its context later).
#ifdef _WIN32
    // WGL: the GPU thread's context is made here, sharing with this one, on a small hidden window
    // of its own (a WGL context needs a window to be current on); the GPU thread takes it over.
    {
        SDL_GL_SetAttribute(SDL_GL_SHARE_WITH_CURRENT_CONTEXT, 1);
        SDL_Window* hidden = SDL_CreateWindow("vc3 renderer", 16, 16, SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
        SDL_GLContext gpu = hidden ? SDL_GL_CreateContext(hidden) : nullptr;
        SDL_GL_SetAttribute(SDL_GL_SHARE_WITH_CURRENT_CONTEXT, 0);
        if (gpu) SDL_GL_MakeCurrent(hidden, nullptr);
        SDL_GL_MakeCurrent(window, g_glctx);
        if (gpu) pgraph::glb::set_share(hidden, nullptr, gpu);
        else std::fprintf(stderr, "[gl] renderer context: %s\n", SDL_GetError());
    }
#else
    if (std::getenv("VC3_NO_SHARE") == nullptr)
        pgraph::glb::set_share(SDL_EGL_GetCurrentDisplay(), SDL_EGL_GetCurrentConfig(), g_glctx);
#endif
    update_display_mode();
    return true;
}

namespace {
// The picture's rectangle in the window (its own aspect ratio, letterboxed).
void picture_rect(float w, float h, float& x, float& y, float& pw, float& ph) {
    const float aspect = float(g_src_w) / float(std::max(1, g_src_h));
    const float sc = std::min(w / aspect, h);
    pw = aspect * sc;
    ph = sc;
    x = (w - pw) / 2;
    y = (h - ph) / 2;
}
// What to draw over the game: the pause menu while it's open, otherwise a translated subtitle (if one is up).
std::shared_ptr<const dev::UiDraw> overlay_ui() {
    if (auto ui = pause_menu::ui()) return ui;
    return subtitles::ui();
}
}  // namespace

void to_screen_coords(SDL_Event& e) {
    if (!g_window) return;
    int w = 0, h = 0;
    SDL_GetWindowSize(g_window, &w, &h);
    float x0, y0, pw, ph;
    picture_rect(float(w), float(h), x0, y0, pw, ph);
    // The game's 640x480 screen is the middle 4:3 part of a widescreen picture.
    const float gw = std::min(pw, ph * 4.0f / 3.0f), gx = x0 + (pw - gw) / 2;
    auto map = [&](float& x, float& y) {
        x = (x - gx) * 640.0f / gw;
        y = (y - y0) * 480.0f / ph;
    };
    if (e.type == SDL_EVENT_MOUSE_MOTION) {
        map(e.motion.x, e.motion.y);
        e.motion.xrel *= 640.0f / gw;  // (movement too: relative mouse aim)
        e.motion.yrel *= 480.0f / ph;
    }
    else if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN || e.type == SDL_EVENT_MOUSE_BUTTON_UP) map(e.button.x, e.button.y);
}

void window_to_game(float nx, float ny, float& gx, float& gy) {
    int w = 640, h = 480;
    if (g_window) SDL_GetWindowSize(g_window, &w, &h);
    float x0, y0, pw, ph;
    picture_rect(float(w), float(h), x0, y0, pw, ph);
    const float gw = std::min(pw, ph * 4.0f / 3.0f), gx0 = x0 + (pw - gw) / 2;
    gx = (nx * float(w) - gx0) * 640.0f / gw;
    gy = (ny * float(h) - y0) * 480.0f / ph;
}

void game_rect_px(float& x, float& y, float& w, float& h) {
    int ww = 640, wh = 480;
    if (g_window) SDL_GetWindowSizeInPixels(g_window, &ww, &wh);
    float x0, y0, pw, ph;
    picture_rect(float(ww), float(wh), x0, y0, pw, ph);
    w = std::min(pw, ph * 4.0f / 3.0f);
    x = x0 + (pw - w) / 2;
    y = y0;
    h = ph;
}

Clock::time_point g_surface_reset_at{};  // Vulkan: recreate the surface then (after a fullscreen switch)
// Windows (elsewhere with VC3_VK_RESET_SURFACE=1, for testing).
bool surface_resets() {
#ifdef _WIN32
    return true;
#else
    static const bool on = std::getenv("VC3_VK_RESET_SURFACE") != nullptr;
    return on;
#endif
}

bool g_borderless_fs = false;  // the borderless "fullscreen" window is up (Windows)
bool g_kmt = false;  // the lock is on the display's real vblanks (report_kmt_timing; Windows)
// Windows: the game's timer can lock to the display's real vblanks from the graphics kernel (a thread waiting on
// D3DKMTWaitForVerticalBlankEvent) instead of the desktop compositor's clock. Used where the compositor's clock is
// unreliable (switch_to_kmt): then the borderless window exactly screen-sized, presents vsync'd into 3 images, the
// tick early in each refresh (0.2). On a Steam Deck to a TV this took camera moves from constant judder to smooth;
// on a desktop (NVIDIA, 59.95 Hz) the compositor path stays smoother, so it isn't used everywhere.
// VC3_KMT_VBLANK=1: from the start; =0: never. VC3_BORDERLESS_EXACT=0/1, VC3_VK_IMAGES, VC3_VS_PHASE override parts.
void start_kmt() {
#ifdef _WIN32
    static bool tried = false;
    if (tried || !g_window) return;
    tried = true;
    const char* off = std::getenv("VC3_KMT_VBLANK");
    if (off && !std::strcmp(off, "0")) return;
    void* hwnd = SDL_GetPointerProperty(SDL_GetWindowProperties(g_window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr);
    g_kmt = platform::kmt_vblank_start(hwnd);
    std::fprintf(stderr, "[present] display vblank clock (graphics kernel): %s\n", g_kmt ? "on" : "not available");
    if (!g_kmt) return;
    if (!std::getenv("VC3_VK_IMAGES")) platform::set_env("VC3_VK_IMAGES", "3");
    if (!std::getenv("VC3_VS_PHASE")) g_vs_phase.store(0.2);
    g_pacing = -1;  // (choose again: vsync'd presents)
#endif
}
// Once: the display's own vblanks as the clock from here on (start_kmt), the borderless window made exactly
// screen-sized. Called when the compositor's clock proves unreliable (report_dwm_timing): its refresh count running
// at another rate than its reported period (a Steam Deck to a TV: two counts per refresh). (Not when its clock just
// stops for a while: that happened at startup on a desktop too, where the compositor path is the smoother one.)
void switch_to_kmt(const char* why) {
#ifdef _WIN32
    static bool done = false;
    if (done) return;
    done = true;
    const char* e = std::getenv("VC3_KMT_VBLANK");
    if (e && !std::strcmp(e, "0")) return;
    std::fprintf(stderr, "[present] %s: switching to the display's own vblanks\n", why);
    start_kmt();
    const char* ex = std::getenv("VC3_BORDERLESS_EXACT");
    SDL_Rect b{};
    if (g_kmt && g_borderless_fs && !(ex && !std::strcmp(ex, "0")) &&
        SDL_GetDisplayBounds(SDL_GetDisplayForWindow(g_window), &b))
        SDL_SetWindowSize(g_window, b.w, b.h);
#else
    (void)why;
#endif
}

void toggle_fullscreen() {
    if (!g_window) return;
    // Vulkan, real fullscreen: start afresh once the window has its new size (see vkp::reset_surface).
    auto reset_surface_soon = [] {
#ifdef VC3_HAVE_VULKAN
        if (g_vulkan && surface_resets()) g_surface_reset_at = Clock::now() + std::chrono::milliseconds(150);
#endif
    };
#ifdef _WIN32
    // Windows: "fullscreen" is a borderless window over the whole screen, one pixel taller than it
    // (the extra row is off the bottom edge). In real fullscreen, NVIDIA's OpenGL frames looked jumpy
    // whatever the pacing, and Vulkan became jumpy after an F11 switch until a restart (even with a
    // fresh surface: the window itself kept the state) -- while both renderers were smooth in a
    // window, shown by the desktop compositor, which never tears. Not exactly screen-sized, it stays
    // a window to the drivers and to Windows, and F11 just resizes it (issue #12).
    // VC3_FULLSCREEN_MODE=exclusive (or VC3_GL_FULLSCREEN=exclusive): real fullscreen. (Only where the
    // desktop's refresh suits 60 fps; else real fullscreen at a mode that does, as below.)
    static bool borderless = false, was_maximized = false;
    static SDL_Rect saved{};
    if (borderless) {
        borderless = false;
        g_borderless_fs = false;
        SDL_SetWindowBordered(g_window, true);
        SDL_SetWindowPosition(g_window, saved.x, saved.y);
        SDL_SetWindowSize(g_window, saved.w, saved.h);
        if (was_maximized) SDL_MaximizeWindow(g_window);
        return;
    }
#endif
    if (SDL_GetWindowFlags(g_window) & SDL_WINDOW_FULLSCREEN) {
        SDL_SetWindowFullscreen(g_window, false);
        reset_surface_soon();
        return;
    }
    // Borderless at the desktop mode if its refresh suits the game (a multiple of
    // 60 Hz); otherwise try an exclusive mode at the same resolution that does,
    // preferring the highest such rate. (Wayland compositors don't let programs
    // change the refresh rate; there, adaptive sync is what smooths 60 fps.)
    const SDL_DisplayID d = SDL_GetDisplayForWindow(g_window);
    const SDL_DisplayMode* desk = SDL_GetDesktopDisplayMode(d);
    auto lockable = [](float r) {
        const long k = std::lround(r / 60.0);
        return k >= 1 && k <= 4 && std::fabs(double(r) / double(k) - 60.0) < 1.0;
    };
#ifdef _WIN32
    static const bool exclusive = [] {
        const char* a = std::getenv("VC3_FULLSCREEN_MODE");
        const char* b = std::getenv("VC3_GL_FULLSCREEN");
        return (a && !std::strcmp(a, "exclusive")) || (b && !std::strcmp(b, "exclusive"));
    }();
    SDL_Rect b{};
    static const bool force_bl = std::getenv("VC3_TEST_BORDERLESS") != nullptr;  // (testing) whatever the refresh rate
    if (!exclusive && desk && (lockable(desk->refresh_rate) || force_bl) && SDL_GetDisplayBounds(d, &b)) {
        // A maximized window keeps the work area's size whatever it's given (the taskbar stayed in view: seen in Ghost
        // Squad on a ROG Ally, whose Windows full screen experience maximizes windows): restored first, maximized again after.
        if (std::getenv("VC3_TEST_MAXIMIZED")) {  // (testing) a window the system has maximized, as on the Ally
            SDL_MaximizeWindow(g_window);
            SDL_SyncWindow(g_window);
        }
        was_maximized = SDL_GetWindowFlags(g_window) & SDL_WINDOW_MAXIMIZED;
        if (std::getenv("VC3_TEST_NO_RESTORE")) was_maximized = false;  // (testing) the old way
        if (was_maximized) {
            SDL_RestoreWindow(g_window);
            SDL_SyncWindow(g_window);
        }
        SDL_GetWindowPosition(g_window, &saved.x, &saved.y);
        SDL_GetWindowSize(g_window, &saved.w, &saved.h);
        borderless = true;
        g_borderless_fs = true;
        SDL_SetWindowBordered(g_window, false);
        SDL_SetWindowPosition(g_window, b.x, b.y);
        // Exactly the screen's size with the display's own vblanks as the clock (switch_to_kmt); else one row taller
        // (the compositor keeps showing it, and its clock keeps running). VC3_BORDERLESS_EXACT=0/1 overrides.
        const char* ex = std::getenv("VC3_BORDERLESS_EXACT");
        const bool exact = ex ? std::strcmp(ex, "0") != 0 : g_kmt;
        SDL_SetWindowSize(g_window, b.w, b.h + (exact ? 0 : 1));
        SDL_SyncWindow(g_window);
        int gw = 0, gh = 0;
        SDL_GetWindowSize(g_window, &gw, &gh);
        if (gw >= b.w && gh >= b.h) {
            std::fprintf(stderr, "[present] fullscreen: borderless window %dx%d (%s; shown by the desktop compositor)\n", b.w, b.h,
                         g_vulkan ? "Vulkan" : "OpenGL");
            return;
        }
        // Still short of the screen (the system holds the window to the work area): real fullscreen at the desktop mode,
        // which covers the taskbar too.
        std::fprintf(stderr, "[present] fullscreen: the window stayed %dx%d of %dx%d: fullscreen at the desktop mode instead\n", gw, gh,
                     b.w, b.h);
        borderless = false;
        g_borderless_fs = false;
        SDL_SetWindowBordered(g_window, true);
        SDL_SetWindowPosition(g_window, saved.x, saved.y);
        SDL_SetWindowSize(g_window, saved.w, saved.h);
        SDL_SetWindowFullscreenMode(g_window, nullptr);
        SDL_SetWindowFullscreen(g_window, true);
        reset_surface_soon();
        return;
    }
#endif
    const SDL_DisplayMode* best = nullptr;
    int n = 0;
    SDL_DisplayMode** modes = nullptr;
    if (desk && !lockable(desk->refresh_rate)) {
        modes = SDL_GetFullscreenDisplayModes(d, &n);
        for (int i = 0; i < n; ++i)
            if (modes[i]->w == desk->w && modes[i]->h == desk->h && lockable(modes[i]->refresh_rate) &&
                (!best || modes[i]->refresh_rate > best->refresh_rate))
                best = modes[i];
    }
    SDL_SetWindowFullscreenMode(g_window, best);
    SDL_SetWindowFullscreen(g_window, true);
    reset_surface_soon();
    if (best) std::fprintf(stderr, "[present] fullscreen mode %dx%d @ %.2f Hz\n", best->w, best->h, double(best->refresh_rate));
    SDL_free(modes);
}

bool fullscreen_on() { return g_window && (g_borderless_fs || (SDL_GetWindowFlags(g_window) & SDL_WINDOW_FULLSCREEN)); }
void set_vsync(bool on) {
    g_vsync = on;
    g_refresh = -1;  // re-decide everything that depends on it (update_display_mode)
    update_display_mode();
}
void set_script_fast(int factor) { g_script_fast = std::max(1, factor); }
int script_fast() { return g_script_fast.load(std::memory_order_relaxed); }
namespace {
u64 g_mark_frames = 0, g_mark_over20 = 0, g_mark_over33 = 0, g_mark_sum_us = 0, g_mark_skipped = 0;
}
void perf_mark() {
    g_mark_frames = g_perf_frames.load(), g_mark_over20 = g_perf_over20.load(), g_mark_over33 = g_perf_over33.load();
    g_mark_sum_us = g_perf_sum_us.load(), g_mark_skipped = g_skipped_total;
    g_perf_worst_us = 0;
}
std::string perf_since_mark() {
    const u64 n = g_perf_frames.load() - g_mark_frames;
    char b[256];
    std::snprintf(b, sizeof b, "%llu frames, avg %.2f ms, worst %.1f ms, over 20 ms: %llu, over 33 ms: %llu, pictures skipped: %llu",
                  (unsigned long long)n, n ? double(g_perf_sum_us.load() - g_mark_sum_us) / 1000.0 / double(n) : 0.0,
                  double(g_perf_worst_us.load()) / 1000.0, (unsigned long long)(g_perf_over20.load() - g_mark_over20),
                  (unsigned long long)(g_perf_over33.load() - g_mark_over33), (unsigned long long)(g_skipped_total - g_mark_skipped));
    return b;
}
void set_fast_forward(bool on) {
    static const bool cheat = std::getenv("VC3_CHEAT_FAST_FORWARD") && std::atof(std::getenv("VC3_CHEAT_FAST_FORWARD")) > 1;
    if (!cheat || g_fast_hold.exchange(on) == on) return;
    static int logged = 0;
    if (logged < 20 && ++logged) std::fprintf(stderr, "[main] %.1f s: fast-forward %s\n", log::uptime(), on ? "on" : "off");
}
void wait_tick(int max_ms) {
    const u64 s = g_display_seq.load(std::memory_order_acquire);
    std::unique_lock lk(g_tick_m);
    g_tick_cv.wait_for(lk, std::chrono::milliseconds(max_ms), [s] { return g_display_seq.load(std::memory_order_acquire) != s; });
}
double ms_since_tick() {
    const s64 t = g_tick_ns.load(std::memory_order_relaxed);
    return t ? double(to_ns(Clock::now()) - t) / 1e6 : 1e9;
}
void set_crosshair_color(int player, const std::string& rrggbb) {
    if (player < 0 || player > 1 || rrggbb.size() != 6) return;
    char* end = nullptr;
    const unsigned long v = std::strtoul(rrggbb.c_str(), &end, 16);
    if (end && !*end) g_crosshair_rgb[player] = uint32_t(v);
}
// "on" (both players), "p1", "p2" (that player only), "off"
int crosshair_mask(const char* v) {
    return !v || !std::strcmp(v, "on") ? 3 : !std::strcmp(v, "p1") ? 1 : !std::strcmp(v, "p2") ? 2 : 0;
}
void set_crosshair(const char* which, float size) {
    g_crosshair_on = crosshair_mask(which);
    g_crosshair_size = std::clamp(size > 0 ? size : 1.0f, 0.25f, 4.0f);
}

namespace {
// Pick the picture for scan-out address `start`: the GPU's published frame if there
// is one and the CPU hasn't overwritten that memory since; else guest RAM.
u64 g_pics_gpu = 0, g_pics_ram = 0, g_pics_cpu_wrote = 0, g_pics_none = 0;
u64 g_pics_stale = 0;  // flips to a buffer whose frame was not published yet: the current picture kept (stale_frame)
u32 g_last_pic_start = 0;  // the buffer and frame (DisplayFrame::seq) of the picture shown
u64 g_last_pic_seq = 0;
// VC3_TRACE_GAMESTEP (testing): how far the rendered frame moved between new pictures (1 = even; 0 = the same
// frame again; 2+ = one skipped) -- whether the window shows the frame the guest flipped to.
void trace_picture_step(const pgraph::glb::DisplayFrame* f) {
    static const bool on = std::getenv("VC3_TRACE_GAMESTEP") != nullptr;
    if (!on) return;
    static u64 last = 0, last_flip = 0;
    static unsigned long h[4] = {}, fh[3] = {}, age[4] = {}, n = 0;
    if (!f) ++h[3];
    else {
        const u64 d = last ? f->seq - last : 1;
        ++h[std::min<u64>(d, 2)];
        last = f->seq;
        const u64 fd = last_flip ? f->flip - last_flip : 1;
        ++fh[std::min<u64>(fd, 2)];
        last_flip = f->flip;
        ++age[std::min<u64>(g.flips.load() - f->flip, 3)];
        static std::FILE* csv = [] {
            std::FILE* c = std::fopen("vc3.pictures.csv", "w");
            if (c) std::fprintf(c, "frames,flips,start,seq,flip,w\n");
            return c;
        }();
        if (csv) std::fprintf(csv, "%llu,%llu,%x,%llu,%llu,%d\n", (unsigned long long)g.frames, (unsigned long long)g.flips.load(),
                              g_display_start, (unsigned long long)f->seq, (unsigned long long)f->flip, f->w);
    }
    if (++n % 300 == 0) {
        std::fprintf(stderr, "[gamestep] per new picture: publish step 0 %lu, 1 %lu, 2+ %lu, none %lu | flip step 0 %lu, 1 %lu, 2+ %lu"
                             " | flips behind 0 %lu, 1 %lu, 2 %lu, 3+ %lu\n",
                     h[0], h[1], h[2], h[3], fh[0], fh[1], fh[2], age[0], age[1], age[2], age[3]);
        h[0] = h[1] = h[2] = h[3] = fh[0] = fh[1] = fh[2] = age[0] = age[1] = age[2] = age[3] = 0;
    }
}
// A flip to a buffer whose newest published frame is older than the picture already shown: the guest switched
// to it while the GPU thread was still finishing its frame (the publish waits for the previous frame's
// write-back), and taking it would show a picture three frames old -- the camera jumped back and forth at the
// start of missions (Linux 60 Hz: judder on camera moves). Linux waits up to half a 60 Hz frame for it (it came
// 2.5-7 ms after the tick at mission starts); Windows doesn't wait (presents there block on the compositor, and
// presents up to 8 ms after the tick doubled the skipped pictures on an NVIDIA desktop). Still not there: keep
// the current picture. VC3_STALE_WAIT_US: how long to wait (default Linux 8000, Windows 0; -1: off).
bool stale_frame(u32 start) {
#ifdef _WIN32
    constexpr int kDefaultWait = 0;
#else
    constexpr int kDefaultWait = 8000;
#endif
    static const int wait_us = std::getenv("VC3_STALE_WAIT_US") ? std::atoi(std::getenv("VC3_STALE_WAIT_US")) : kDefaultWait;
    if (wait_us < 0 || !g_last_pic_seq || start == g_last_pic_start) return false;
    const auto w0 = Clock::now();
    const u64 s = pgraph::glb::wait_published(start, g_last_pic_seq, wait_us);
    if (static const bool tr = std::getenv("VC3_TRACE_GAMESTEP") != nullptr; tr) {
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - w0).count();
        if (ms > 0.05) std::fprintf(stderr, "[gamestep] flip %llu: waited %.2f ms for the frame (%s); tick %.2f ms ago, last flip-write %.2f ms ago\n",
                                    (unsigned long long)g.flips.load(), ms, s > g_last_pic_seq ? "arrived" : "not ready",
                                    (to_ns(Clock::now()) - g_tick_ns.load()) / 1e6, (to_ns(Clock::now()) - g_flip_write_ns.load()) / 1e6);
    }
    if (!s || s > g_last_pic_seq) return false;
    ++g_pics_stale;
    return true;
}
void select_picture(u32 start) {
    if (stale_frame(start)) return;
    g_last_pic_start = start;
    pgraph::glb::DisplayFrame f;
#ifdef VC3_HAVE_VULKAN
    if (g_vulkan) {
        if (pgraph::glb::display_frame(start, f)) {
            trace_picture_step(&f);
            g_last_pic_seq = std::max(g_last_pic_seq, f.seq);
            const bool cpu_wrote = f.ram_sparse && pgraph::glb::sparse_ram_hash(start, f.bytes) != f.ram_sparse;
            if (!cpu_wrote) {
                pgraph::glb::display_done(f.slot, vkp::take_texture(f.tex, f.w, f.h, f.fence));
                g_src_w = f.w;
                g_src_h = f.h;
                g_src_from_ram = false;
                ++g_pics_gpu;
                return;
            }
            pgraph::glb::display_done(f.slot, 0);
            ++g_pics_cpu_wrote;
        } else {
            ++g_pics_none;
        }
        if (start && start + 640 * 480 * 4 <= mem::kRamSize) {
            std::lock_guard lk(pgraph::glb::ram_write_mutex());
            vkp::take_ram(host_ptr(start), 640, 480);
        }
        ++g_pics_ram;
        g_src_w = 640;
        g_src_h = 480;
        g_src_from_ram = true;
        return;
    }
#endif
    if (pgraph::glb::display_frame(start, f)) {
        trace_picture_step(&f);
        g_last_pic_seq = std::max(g_last_pic_seq, f.seq);
        if (f.fence) {  // the GL device's syncs are GLsync objects
            GLsync fence = reinterpret_cast<GLsync>(uintptr_t(f.fence));
            glWaitSync(fence, 0, GL_TIMEOUT_IGNORED);
            glDeleteSync(fence);
        }
        const bool cpu_wrote = f.ram_sparse && pgraph::glb::sparse_ram_hash(start, f.bytes) != f.ram_sparse;
        if (!cpu_wrote) {
            if (g_cur_w != f.w || g_cur_h != f.h) {
                if (g_cur_tex) glDeleteTextures(1, &g_cur_tex);
                glCreateTextures(GL_TEXTURE_2D, 1, &g_cur_tex);
                glTextureStorage2D(g_cur_tex, 1, GL_RGBA8, f.w, f.h);
                g_cur_w = f.w;
                g_cur_h = f.h;
            }
            glCopyImageSubData(f.tex.id, GL_TEXTURE_2D, 0, 0, 0, 0, g_cur_tex, GL_TEXTURE_2D, 0, 0, 0, 0, f.w, f.h, 1);
            GLsync done = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
            glFlush();
            pgraph::glb::display_done(f.slot, dev::Sync(reinterpret_cast<uintptr_t>(done)));
            g_src_tex = g_cur_tex;
            g_src_w = f.w;
            g_src_h = f.h;
            g_src_from_ram = false;
            ++g_pics_gpu;
            return;
        }
        pgraph::glb::display_done(f.slot, 0);
        ++g_pics_cpu_wrote;
    } else {
        ++g_pics_none;
    }
    if (start && start + 640 * 480 * 4 <= mem::kRamSize) {
        std::lock_guard lk(pgraph::glb::ram_write_mutex());
        dev::gl::tex_sub_image_bgra(g_ram_tex, 0, 0, 0, 0, 640, 480, 0, host_ptr(start));
    }
    ++g_pics_ram;
    g_src_tex = g_ram_tex;
    g_src_w = 640;
    g_src_h = 480;
    g_src_from_ram = true;
}

// Crosshairs over the picture (VC3_CROSSHAIR=on|p1|p2|off), for players in a game only: rectangles in window pixels,
// top-left origin, drawn after the picture (outline first).
using dev::OverlayRect;
using dev::OverlayImage;
std::vector<OverlayRect> crosshair_rects(int wh, float x, float y, float pw, float ph, std::vector<OverlayImage>& images) {
    std::vector<OverlayRect> out;
    if (g_crosshair_on < 0) {
        const char* m = std::getenv("VC3_CROSSHAIR");
        g_crosshair_on = crosshair_mask(m);
        const char* e = std::getenv("VC3_CROSSHAIR_SIZE");
        const float v = e ? float(std::atof(e)) : 1.0f;
        g_crosshair_size = std::clamp(v > 0 ? v : 1.0f, 0.25f, 4.0f);
        for (int p = 0; p < 2; ++p)
            if (const char* c = std::getenv(p == 0 ? "VC3_CROSSHAIR_COLOR_P1" : "VC3_CROSSHAIR_COLOR_P2")) set_crosshair_color(p, c);
    }
    if (!g_crosshair_on || pause::active()) return out;  // (none over the pause menu)
    const float gw = std::min(pw, ph * 4.0f / 3.0f), gx0 = x + (pw - gw) / 2;
    const float size = g_crosshair_size.load();
    // 100%: 5% of the window height across (the screen's height when fullscreen).
    const float s = float(wh) * size;
    const int arm = std::max(3, int(s * 0.0183f + 0.5f)), th = std::max(2, int(s * 0.0045f + 0.5f)),
              gap = std::max(2, int(s * 0.0067f + 0.5f));
    for (int p = 0; p < 2; ++p) {
        float ax, ay;
        if (!(g_crosshair_on & (1 << p)) || !io::input::crosshair(p, ax, ay) || !vc3::player_in_game(p)) continue;
        const int cx = int(gx0 + ax * gw / 640.0f), cy = int(y + ay * ph / 480.0f);
        // A custom image (VC3_CROSSHAIR_IMAGE_P1/_P2), centred on the aim, fitted into the built-in
        // crosshair's size (5% of the window height at 100%).
        if (const auto* img = crosshair::get(p, std::max(8, int(s * 0.05f + 0.5f)))) {
            images.push_back({cx - img->w / 2, cy - img->h / 2, img->w, img->h, img->px.data(), p, img->version});
            continue;
        }
        const uint32_t rgb = g_crosshair_rgb[p].load();  // default P1 red, P2 blue
        const uint8_t r = uint8_t(rgb >> 16), g = uint8_t(rgb >> 8), b = uint8_t(rgb);
        const int arms[4][4] = {{cx - gap - arm, cy - th / 2, arm, th}, {cx + gap, cy - th / 2, arm, th},
                                {cx - th / 2, cy - gap - arm, th, arm}, {cx - th / 2, cy + gap, th, arm}};
        for (const auto& a : arms) out.push_back({a[0] - 1, a[1] - 1, a[2] + 2, a[3] + 2, 0, 0, 0});  // outline
        for (const auto& a : arms) out.push_back({a[0], a[1], a[2], a[3], r, g, b});
        const int d = std::max(2, th);
        out.push_back({cx - d / 2, cy - d / 2, d, d, r, g, b});  // centre dot
    }
    return out;
}

// Everything drawn over the picture in a w x h window: crosshairs, then the Sinden lightgun
// border (VC3_SINDEN_BORDER=percent, 0 off): a white frame at the window's edges, that
// percent of the window height thick. The gun's camera finds the screen by it; the gun then
// moves the system mouse over the whole screen, which maps to the game like any mouse.
std::vector<OverlayRect> overlay_rects(int w, int h, float x, float y, float pw, float ph, std::vector<OverlayImage>& images) {
    std::vector<OverlayRect> out = crosshair_rects(h, x, y, pw, ph, images);
    static const float pct = [] {
        const char* e = std::getenv("VC3_SINDEN_BORDER");
        const float v = e ? float(std::atof(e)) : 0.0f;
        return v > 0 ? std::clamp(v, 0.5f, 10.0f) : 0.0f;
    }();
    if (pct > 0) {
        const int t = std::max(2, int(float(h) * pct / 100.0f + 0.5f));
        out.push_back({0, 0, w, t, 255, 255, 255});
        out.push_back({0, h - t, w, t, 255, 255, 255});
        out.push_back({0, t, t, h - 2 * t, 255, 255, 255});
        out.push_back({w - t, t, t, h - 2 * t, 255, 255, 255});
    }
    return out;
}

// The pause menu on the GPU (OpenGL): ImGui's triangles, alpha-blended over the window, each command clipped to its
// rectangle. Every bit of GL state touched is put back afterwards (the device keeps its own record of what is set).
void draw_ui_gl(const dev::UiDraw& ui, int w, int h) {
    static GLuint prog = 0, vao = 0, vbo = 0, ebo = 0, samp = 0;
    static GLint loc_scale = -1;
    static std::map<int, std::pair<GLuint, uint64_t>> texs;  // id -> texture, version
    if (!prog) {
        const char* vs = "#version 450 core\n"
                         "layout(location=0) in vec2 p; layout(location=1) in vec2 t; layout(location=2) in vec4 c;\n"
                         "uniform vec2 scale; out vec2 vt; out vec4 vc;\n"
                         "void main() { vt = t; vc = c; gl_Position = vec4(p.x * scale.x - 1.0, 1.0 - p.y * scale.y, 0.0, 1.0); }\n";
        const char* fs = "#version 450 core\n"
                         "layout(binding=0) uniform sampler2D tex; in vec2 vt; in vec4 vc; out vec4 o;\n"
                         "void main() { o = vc * texture(tex, vt); }\n";
        auto sh = [](GLenum type, const char* src) {
            const GLuint s = glCreateShader(type);
            glShaderSource(s, 1, &src, nullptr);
            glCompileShader(s);
            return s;
        };
        const GLuint v = sh(GL_VERTEX_SHADER, vs), f = sh(GL_FRAGMENT_SHADER, fs);
        prog = glCreateProgram();
        glAttachShader(prog, v);
        glAttachShader(prog, f);
        glLinkProgram(prog);
        glDeleteShader(v);
        glDeleteShader(f);
        GLint ok = 0;
        glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        if (!ok) std::fprintf(stderr, "[gl] pause menu program didn't link\n");
        loc_scale = glGetUniformLocation(prog, "scale");
        glCreateVertexArrays(1, &vao);
        glCreateBuffers(1, &vbo);
        glCreateBuffers(1, &ebo);
        glVertexArrayVertexBuffer(vao, 0, vbo, 0, sizeof(dev::UiVert));
        glVertexArrayElementBuffer(vao, ebo);
        glEnableVertexArrayAttrib(vao, 0);
        glEnableVertexArrayAttrib(vao, 1);
        glEnableVertexArrayAttrib(vao, 2);
        glVertexArrayAttribFormat(vao, 0, 2, GL_FLOAT, GL_FALSE, offsetof(dev::UiVert, x));
        glVertexArrayAttribFormat(vao, 1, 2, GL_FLOAT, GL_FALSE, offsetof(dev::UiVert, u));
        glVertexArrayAttribFormat(vao, 2, 4, GL_UNSIGNED_BYTE, GL_TRUE, offsetof(dev::UiVert, col));
        for (int a = 0; a < 3; ++a) glVertexArrayAttribBinding(vao, GLuint(a), 0);
        glCreateSamplers(1, &samp);
        glSamplerParameteri(samp, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glSamplerParameteri(samp, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glSamplerParameteri(samp, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glSamplerParameteri(samp, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }
    // Textures: uploaded when new or changed; dropped when the menu no longer has them.
    for (const auto& t : ui.textures) {
        auto& [tex, ver] = texs[t->id];
        if (tex && ver == t->version) continue;
        if (tex) glDeleteTextures(1, &tex);
        glCreateTextures(GL_TEXTURE_2D, 1, &tex);
        glTextureStorage2D(tex, 1, GL_RGBA8, t->w, t->h);
        GLint align = 0, row = 0;
        glGetIntegerv(GL_UNPACK_ALIGNMENT, &align);
        glGetIntegerv(GL_UNPACK_ROW_LENGTH, &row);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        glTextureSubImage2D(tex, 0, 0, 0, t->w, t->h, GL_RGBA, GL_UNSIGNED_BYTE, t->px.data());
        glPixelStorei(GL_UNPACK_ALIGNMENT, align);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, row);
        ver = t->version;
    }
    for (auto it = texs.begin(); it != texs.end();) {
        bool used = false;
        for (const auto& t : ui.textures) used |= t->id == it->first;
        if (used) { ++it; continue; }
        glDeleteTextures(1, &it->second.first);
        it = texs.erase(it);
    }
    static uint64_t uploaded = 0;
    if (uploaded != ui.version) {  // (the same picture again: its buffers are already there)
        glNamedBufferData(vbo, GLsizeiptr(ui.vtx.size() * sizeof(dev::UiVert)), ui.vtx.data(), GL_STREAM_DRAW);
        glNamedBufferData(ebo, GLsizeiptr(ui.idx.size() * sizeof(uint16_t)), ui.idx.data(), GL_STREAM_DRAW);
        uploaded = ui.version;
    }
    // Save what is changed.
    GLint old_prog, old_vao, old_tex0, old_samp0, old_active, old_vp[4], old_sc[4], old_fbo;
    GLint old_bl_src_rgb, old_bl_dst_rgb, old_bl_src_a, old_bl_dst_a, old_bl_eq_rgb, old_bl_eq_a;
    GLboolean old_mask[4];
    glGetIntegerv(GL_CURRENT_PROGRAM, &old_prog);
    glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &old_vao);
    glGetIntegerv(GL_ACTIVE_TEXTURE, &old_active);
    glActiveTexture(GL_TEXTURE0);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &old_tex0);
    glGetIntegerv(GL_SAMPLER_BINDING, &old_samp0);
    glGetIntegerv(GL_VIEWPORT, old_vp);
    glGetIntegerv(GL_SCISSOR_BOX, old_sc);
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &old_fbo);
    glGetIntegerv(GL_BLEND_SRC_RGB, &old_bl_src_rgb);
    glGetIntegerv(GL_BLEND_DST_RGB, &old_bl_dst_rgb);
    glGetIntegerv(GL_BLEND_SRC_ALPHA, &old_bl_src_a);
    glGetIntegerv(GL_BLEND_DST_ALPHA, &old_bl_dst_a);
    glGetIntegerv(GL_BLEND_EQUATION_RGB, &old_bl_eq_rgb);
    glGetIntegerv(GL_BLEND_EQUATION_ALPHA, &old_bl_eq_a);
    glGetBooleanv(GL_COLOR_WRITEMASK, old_mask);
    const GLenum caps[] = {GL_BLEND, GL_SCISSOR_TEST, GL_DEPTH_TEST, GL_STENCIL_TEST, GL_CULL_FACE, GL_FRAMEBUFFER_SRGB,
                           GL_POLYGON_OFFSET_FILL};
    GLboolean old_cap[std::size(caps)];
    for (size_t i = 0; i < std::size(caps); ++i) old_cap[i] = glIsEnabled(caps[i]);
    // Draw.
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    glViewport(0, 0, w, h);
    glEnable(GL_BLEND);
    glBlendEquation(GL_FUNC_ADD);
    glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
    glEnable(GL_SCISSOR_TEST);
    for (GLenum c : {GL_DEPTH_TEST, GL_STENCIL_TEST, GL_CULL_FACE, GL_FRAMEBUFFER_SRGB, GL_POLYGON_OFFSET_FILL}) glDisable(c);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glUseProgram(prog);
    glUniform2f(loc_scale, 2.0f / float(w), 2.0f / float(h));
    glBindVertexArray(vao);
    glBindSampler(0, samp);
    for (const dev::UiCmd& c : ui.cmds) {
        const auto it = texs.find(c.tex);
        if (it == texs.end()) continue;
        const int x0 = std::max(0, int(c.clip[0])), y0 = std::max(0, int(c.clip[1]));
        const int x1 = std::min(w, int(std::ceil(c.clip[2]))), y1 = std::min(h, int(std::ceil(c.clip[3])));
        if (x1 <= x0 || y1 <= y0) continue;
        glScissor(x0, h - y1, x1 - x0, y1 - y0);  // (GL's rows run bottom-up)
        glBindTexture(GL_TEXTURE_2D, it->second.first);
        glDrawElementsBaseVertex(GL_TRIANGLES, GLsizei(c.idx_count), GL_UNSIGNED_SHORT,
                                 reinterpret_cast<const void*>(uintptr_t(c.idx_off) * sizeof(uint16_t)), GLint(c.vtx_off));
    }
    // Put it all back.
    glUseProgram(GLuint(old_prog));
    glBindVertexArray(GLuint(old_vao));
    glBindTexture(GL_TEXTURE_2D, GLuint(old_tex0));
    glBindSampler(0, GLuint(old_samp0));
    glActiveTexture(GLenum(old_active));
    glViewport(old_vp[0], old_vp[1], old_vp[2], old_vp[3]);
    glScissor(old_sc[0], old_sc[1], old_sc[2], old_sc[3]);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, GLuint(old_fbo));
    glBlendEquationSeparate(GLenum(old_bl_eq_rgb), GLenum(old_bl_eq_a));
    glBlendFuncSeparate(GLenum(old_bl_src_rgb), GLenum(old_bl_dst_rgb), GLenum(old_bl_src_a), GLenum(old_bl_dst_a));
    glColorMask(old_mask[0], old_mask[1], old_mask[2], old_mask[3]);
    for (size_t i = 0; i < std::size(caps); ++i) (old_cap[i] ? glEnable : glDisable)(caps[i]);
}

void draw_picture() {
    if (g_vulkan) return;  // vkp::present draws and presents in one go
    int w = 0, h = 0;
    SDL_GetWindowSizeInPixels(g_window, &w, &h);
    float x, y, pw, ph;
    picture_rect(float(w), float(h), x, y, pw, ph);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, w, h);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glNamedFramebufferTexture(g_read_fbo, GL_COLOR_ATTACHMENT0, g_src_tex, 0);
    // A picture over twice the window's size: halved first (2:1 linear blits = 2x2 averages), as in the
    // Vulkan presenter -- one linear blit from far larger shimmered (issue #3). VC3_NO_HALVING=1: off.
    GLuint read = g_read_fbo;
    int sw = g_src_w, sh = g_src_h;
    {
        static const bool no_halving = std::getenv("VC3_NO_HALVING") != nullptr;
        static GLuint half_tex[4] = {}, half_fbo[4] = {};
        static int half_w[4] = {}, half_h[4] = {};
        for (int i = 0; !no_halving && i < 4 && sw >= 2 * int(pw) && sh >= 2 * int(ph) && sw >= 4 && sh >= 4; ++i) {
            const int hw = sw / 2, hh = sh / 2;
            if (!half_tex[i] || half_w[i] != hw || half_h[i] != hh) {
                if (half_tex[i]) glDeleteTextures(1, &half_tex[i]);
                if (!half_fbo[i]) glCreateFramebuffers(1, &half_fbo[i]);
                glCreateTextures(GL_TEXTURE_2D, 1, &half_tex[i]);
                glTextureStorage2D(half_tex[i], 1, GL_RGBA8, hw, hh);
                glNamedFramebufferTexture(half_fbo[i], GL_COLOR_ATTACHMENT0, half_tex[i], 0);
                half_w[i] = hw, half_h[i] = hh;
            }
            glBlitNamedFramebuffer(read, half_fbo[i], 0, 0, hw * 2, hh * 2, 0, 0, hw, hh, GL_COLOR_BUFFER_BIT, GL_LINEAR);
            read = half_fbo[i];
            sw = hw, sh = hh;
        }
    }
    // Texture row 0 is the top line; the window's row 0 is the bottom.
    glBlitNamedFramebuffer(read, 0, 0, 0, sw, sh, GLint(x), GLint(y + ph), GLint(x + pw), GLint(y), GL_COLOR_BUFFER_BIT, GL_LINEAR);
    // Crosshairs, Sinden border: solid rectangles (scissored clears; GL's window rows run bottom-up).
    std::vector<OverlayImage> images;
    const std::vector<OverlayRect> rects = overlay_rects(w, h, x, y, pw, ph, images);
    glEnable(GL_SCISSOR_TEST);
    for (const OverlayRect& r : rects) {
        glScissor(r.x, h - r.y - r.h, r.w, r.h);
        glClearColor(r.r / 255.0f, r.g / 255.0f, r.b / 255.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
    }
    glDisable(GL_SCISSOR_TEST);
    // Custom crosshair images: uploaded once per change, then each run of drawn pixels in a row
    // copied 1:1 into the window (no blending: see crosshair_image.h).
    static GLuint tex[2] = {};
    static int tex_w[2] = {}, tex_h[2] = {};
    static uint64_t tex_version[2] = {};
    for (const OverlayImage& im : images) {
        const int sl = im.slot % 2;  // crosshairs 0/1
        if (!tex[sl] || tex_w[sl] != im.w || tex_h[sl] != im.h) {
            if (tex[sl]) glDeleteTextures(1, &tex[sl]);
            glCreateTextures(GL_TEXTURE_2D, 1, &tex[sl]);
            glTextureStorage2D(tex[sl], 1, GL_RGBA8, im.w, im.h);
            tex_w[sl] = im.w;
            tex_h[sl] = im.h;
            tex_version[sl] = 0;
        }
        if (tex_version[sl] != im.version) {
            dev::gl::tex_sub_image_bgra(tex[sl], 0, 0, 0, 0, im.w, im.h, 0, im.px);  // 0xAARRGGBB in memory = B,G,R,A
            tex_version[sl] = im.version;
        }
        glNamedFramebufferTexture(g_read_fbo, GL_COLOR_ATTACHMENT0, tex[sl], 0);
        for (int row = 0; row < im.h; ++row) {
            const int wy = im.y + row;
            if (wy < 0 || wy >= h) continue;
            const uint32_t* line = im.px + size_t(row) * size_t(im.w);
            for (int x0 = 0; x0 < im.w;) {
                if (!(line[x0] >> 24)) { ++x0; continue; }
                int x1 = x0;
                while (x1 < im.w && (line[x1] >> 24)) ++x1;
                glBlitNamedFramebuffer(g_read_fbo, 0, x0, row, x1, row + 1, im.x + x0, h - wy - 1, im.x + x1, h - wy,
                                       GL_COLOR_BUFFER_BIT, GL_NEAREST);
                x0 = x1;
            }
        }
    }
    if (const auto ui = overlay_ui()) draw_ui_gl(*ui, w, h);  // the pause menu (or a translated subtitle), over everything
}
}  // namespace

// Show the latched scan-out buffer (assumed 640x480 X8R8G8B8). Without the vsync
// lock, presents happen once per guest vblank (so adaptive-sync displays follow
// the game's 60 Hz); on a lockable display, every refresh is presented (the
// refreshes themselves drive the guest vblank). Returns false if nothing was shown.
std::string g_capture_shot;  // GL: where the next present saves the window (F9 capture)
void request_window_shot(const std::string& path) {
#ifdef VC3_HAVE_VULKAN
    if (g_vulkan) return vkp::request_shot(path);
#endif
    g_capture_shot = path;
}

// How presents are paced on Windows (see g_pacing). In a window the desktop compositor (DWM) shows the
// picture; there OpenGL's vsync'd swap came back irregularly (23-33 ms at every skipped picture) and the
// game's timer, locked on it, drifted: doubled frames ("jumpy", issue #12). So OpenGL in a window
// presents without waiting and the game's timer follows the compositor's own refresh times. In
// fullscreen (both renderers) Windows may show the picture without the compositor, and with G-Sync
// (variable refresh, on for fullscreen by default) every present makes the screen refresh: presenting
// the same picture again on every refresh (to keep in step with a fixed refresh) knocked the real
// frames' timing about -- jumpy with Vulkan and OpenGL alike. So fullscreen presents each new picture
// exactly once, vsync'd (no tearing): with a fixed refresh the compositor-locked timer puts each one on
// its own refresh; with G-Sync they arrive at a steady 60 per second and are shown as they come.
// VC3_GL_PACING=swap / VC3_FULLSCREEN_PACING=repeat: the old way (mode 0).
void choose_pacing() {
#ifdef _WIN32
    static const char* const gl_pacing = std::getenv("VC3_GL_PACING");
    static const char* const fs_pacing = std::getenv("VC3_FULLSCREEN_PACING");
    static const bool gl_swap = gl_pacing && !std::strcmp(gl_pacing, "swap");
    static const bool fs_repeat = fs_pacing && !std::strcmp(fs_pacing, "repeat");
    // Vulkan in a window (and the borderless "fullscreen") paces like OpenGL there: its vsync'd presents
    // came back unevenly after a resize (F11) and its timer, locked on them, drifted (16.72-16.96 ms on
    // a 16.68 ms display, ~33 pictures a minute skipped) until a restart. VC3_VK_PACING=fifo: the old way.
    static const bool vk_fifo = std::getenv("VC3_VK_PACING") && !std::strcmp(std::getenv("VC3_VK_PACING"), "fifo");
    const bool fullscreen = SDL_GetWindowFlags(g_window) & SDL_WINDOW_FULLSCREEN;
    int mode = 0;
    if (g_present_blocks && !g_dwm_failed) {
        if (fullscreen) mode = fs_repeat || (!g_vulkan && gl_swap) ? 0 : 2;
        else if (g_kmt) mode = 2;  // (the display's own vblanks as the clock; presents vsync'd)
        else if (g_vulkan ? !vk_fifo : !gl_swap) mode = 1;
    }
    if (mode == g_pacing) return;
    g_pacing = mode;
    g_dwm_mode = mode == 1;
    g_fresh_only = g_dwm_lock = mode != 0;
    g_vs_locked = false;  // lock again from the new timing source
    if (!g_vulkan) SDL_GL_SetSwapInterval(mode == 1 ? 0 : (g_present_blocks ? 1 : 0));
#ifdef VC3_HAVE_VULKAN
    else vkp::set_vsync(mode != 1 && g_present_blocks);  // mode 1: mailbox (the compositor takes the newest)
#endif
    if (g_present_blocks)
        std::fprintf(stderr, "[present] pacing: %s (%s, %s)\n",
                     mode == 1   ? "each new picture once, not waiting; timer on the desktop compositor's refreshes"
                     : mode == 2 ? "each new picture once, vsync'd; timer on the desktop compositor's refreshes"
                                 : "vsync'd present every refresh",
                     g_vulkan ? "Vulkan" : "OpenGL", fullscreen ? "fullscreen" : "window");
#endif
}

#ifdef _WIN32
// Report the compositor's latest refresh to the vblank timer's lock (modes 1 and 2).
// VC3_KMT_VBLANK=1 (testing): the lock on the display's real vblanks (platform::kmt_vblank_*) instead of the
// compositor's clock. Each step's time per vblank, median of the last 120 (as for the compositor).
void report_kmt_timing() {
    long long vb = 0;
    unsigned long long cnt = 0;
    if (!platform::kmt_vblank_latest(vb, cnt)) {
        if (g_vs_locked) {
            g_vs_locked = false;
            std::fprintf(stderr, "[present] display vblank clock stopped: game's own timer\n");
        }
        return;
    }
    static unsigned long long last_cnt = 0;
    static long long last_vb = 0;
    if (cnt == last_cnt) return;
    const unsigned long long jump = cnt - last_cnt;
    last_cnt = cnt;
    static std::deque<double> steps;
    if (last_vb && jump >= 1 && jump <= 8 && vb > last_vb) steps.push_back(double(vb - last_vb) / double(jump));
    last_vb = vb;
    while (steps.size() > 120) steps.pop_front();
    if (steps.size() < 30 || g_refresh <= 0) return;
    static std::vector<double> sorted;
    sorted.assign(steps.begin(), steps.end());
    std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
    const double per_ms = sorted[sorted.size() / 2] / 1e6, expected = 1000.0 / g_refresh;
    const bool ok = !g_lock_off && std::fabs(per_ms - expected) < (g_vs_locked ? 0.01 : 0.005) * expected;
    if (ok && !g_vs_locked) {
        g_vs_locked = true;
        static int logged = 0;
        if (logged++ < 30) std::fprintf(stderr, "[present] phase-locked to the display's vblanks (%.3f ms refresh)\n", per_ms);
    } else if (!ok && g_vs_locked) {
        g_vs_locked = false;
        static int logged = 0;
        if (logged++ < 30) std::fprintf(stderr, "[present] display vblank lock released (%.3f ms refresh)\n", per_ms);
    }
    if (ok && cnt % u64(std::max(1, g_vs_k)) == 0) {
        g_vs_report_ns.store(vb, std::memory_order_relaxed);
        g_vs_reports.fetch_add(1, std::memory_order_release);
    }
}
void report_dwm_timing() {
    long long vb = 0, per = 0;
    unsigned long long cnt = 0;
    static unsigned long long last_cnt = 0;
    if (!platform::dwm_timing(vb, per, cnt)) {
        g_dwm_failed = true;  // no compositor timing: mode 0 from the next present
        g_pacing = -1;
        g_dwm_mode = g_fresh_only = g_dwm_lock = false;
        g_vs_locked = false;
        std::fprintf(stderr, "[present] no desktop compositor timing: vsync'd presents every refresh\n");
        return;
    }
    // Only timing that is current counts: its latest refresh within 3 refreshes of now. A window the driver
    // shows without composing it (a borderless fullscreen one handed to the display directly: "independent
    // flip") leaves the compositor's clock standing -- on one Windows PC (Vulkan, borderless) the reported
    // refresh time took ~15 values in 80 s while the lock, on the reported period, kept steering the game's
    // tick toward that frozen time: ticks 15-18 ms apart, ~2% of pictures a refresh late at any phase. Stale
    // for ~0.5 s: lock released, the game's own timer; current again for ~1 s: may lock again.
    {
        static int stale_n = 0, fresh_n = 0, logged = 0;
        static bool stale_mode = false;
        const long long now_ns = to_ns(Clock::now());
        const bool stale = per <= 0 || now_ns - vb > 3 * per || vb > now_ns + per;
        if (stale) ++stale_n, fresh_n = 0;
        else ++fresh_n, stale_n = 0;
        if (!stale_mode && stale_n >= 30) {
            stale_mode = true;
            g_vs_locked = false;
            if (logged++ < 10)
                std::fprintf(stderr, "[present] the compositor's refresh times aren't updating (the picture likely goes to the "
                                     "display directly): game's own timer\n");
        } else if (stale_mode && fresh_n >= 60) {
            stale_mode = false;
            if (logged++ < 10) std::fprintf(stderr, "[present] the compositor's refresh times are updating again\n");
        }
        if (stale || stale_mode) return;
    }
    if (!g_vs_k || cnt == last_cnt) return;
    const unsigned long long jump = cnt - last_cnt;
    last_cnt = cnt;
    // The refresh period from the compositor's own vblank times over the last ~2 s (refreshes counted
    // between them), not its reported period: on some setups (an AMD card with CRT EmuDriver) that
    // estimate jumped to 17.7 ms and crept back over many seconds while the display ran steadily at
    // 60 Hz, so the lock kept dropping. Until there are 60 refreshes to measure, the reported one.
    // The refresh period: the median, over the last 120 readings, of each step's time per refresh (time between
    // the compositor's vblanks / refreshes it counted between them). Now and then the count and the time read
    // back belong to different refreshes: on a Steam Deck under Windows (AMD, Vulkan, borderless) that made a
    // measurement over a span (time / count between its ends) 16.85-16.95 ms instead of 16.67 -- and counting by
    // time instead, 16.39 -- so the lock (1%) dropped every ~30-60 s and the game's timer drifted against the
    // display meanwhile (jitter). One such step is an outlier the median ignores; a display really running at
    // another rate (the CRT case below) moves every step.
    static std::deque<double> steps;  // ns per refresh
    static long long last_vb = 0;
    // A refresh count that went back, jumped (more than 8 refreshes since the last reading: we read it every
    // present) or a vblank time that didn't move on: no step from it.
    if (last_vb && jump >= 1 && jump <= 8 && vb > last_vb) steps.push_back(double(vb - last_vb) / double(jump));
    last_vb = vb;
    while (steps.size() > 120) steps.pop_front();
    // Only a measurement close to the compositor's own estimate counts (within 20%): with VK_KHR_present_wait
    // in use, the counter / times read back on one Windows PC gave "0.02 ms" and the lock flipped 1300 times a
    // minute. Otherwise the reported period.
    const double reported_ms = double(per) / 1e6;
    double measured_ms = reported_ms;
    if (steps.size() >= 60) {
        static std::vector<double> sorted;
        sorted.assign(steps.begin(), steps.end());
        std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
        measured_ms = sorted[sorted.size() / 2] / 1e6;
    }
    // A Steam Deck to a TV: its compositor counted two refreshes per real one, steadily (8.33 ms a count, 16.67 ms
    // reported). That exact signature for ~5 s in a row: its clock is unreliable there (switch_to_kmt). (A desktop's
    // measurement wandered past 20% now and then: not a reason to switch.)
    {
        static int halves = 0;
        const double ratio = steps.size() >= 60 && reported_ms > 0 ? measured_ms / reported_ms : 1.0;
        halves = ratio > 0.45 && ratio < 0.55 ? halves + 1 : 0;
        if (halves >= 300) switch_to_kmt("the compositor counts two refreshes per display refresh");
    }
    const double per_ms = std::fabs(measured_ms - reported_ms) <= 0.2 * reported_ms ? measured_ms : reported_ms;
    const double expected = 1000.0 / g_refresh;
    // Lock only to a compositor running at the display's rate (0.5%), and report every k-th refresh
    // (one per guest vblank: 120 Hz -> every 2nd). Once locked, hold within 1% (the timer's own range):
    // a CRT mode measured at 16.67 / 16.75 ms (59.7 Hz) flapped in and out of the lock at 0.5%.
    const bool ok = !g_lock_off && std::fabs(per_ms - expected) < (g_vs_locked ? 0.01 : 0.005) * expected;
    if (ok && !g_vs_locked) {
        g_vs_locked = true;
        static int logged = 0;
        if (logged++ < 30) std::fprintf(stderr, "[present] phase-locked to the desktop compositor (%.3f ms refresh)\n", per_ms);
    } else if (!ok && g_vs_locked) {
        g_vs_locked = false;
        static int logged = 0;
        if (logged++ < 30)
            std::fprintf(stderr, "[present] compositor lock released (%.3f ms refresh; measured %.3f, reported %.3f, count +%llu)\n",
                         per_ms, measured_ms, reported_ms, jump);
    }
    if (ok && cnt % u64(g_vs_k) == 0) {
        g_vs_report_ns.store(vb, std::memory_order_relaxed);
        g_vs_reports.fetch_add(1, std::memory_order_release);
    }
}
#endif

#if defined(_WIN32) && defined(VC3_HAVE_VULKAN)
// Issue #21: on some Windows setups the timer locked to the compositor still left a picture up for two
// refreshes now and then, where the game's own 60 Hz timer may do better. With Vulkan's record of when
// pictures really reached the screen, from 20 s after the game starts (not start-up's loading or the attract
// demo's first pipelines): 10 s windows while locked, counting misses = one-refresh hitches (25-42 ms) +
// pictures barely seen (two within 8 ms) + pictures never presented (skipped: the free timer's way of
// missing, which the screen record doesn't see); a window with a longer gap (a load, a slow frame: no timer
// fixes those) doesn't count. Two windows in a row with 5+ misses and 1%+ of the pictures -> 30 s on the game's
// own timer (after 2 s to settle), kept if its miss rate is under half the locked one, else locked again.
// Decided once, logged (first Windows test: start-up hitches set it off and 10 skipped pictures a minute on
// the free timer went uncounted, so it wrongly kept the free timer). VC3_AUTO_UNLOCK=0: never.
// VC3_AUTO_UNLOCK_LATE=N: the miss count that sets it off (testing: 0 sets it off in the first window).
void auto_lock_check(Clock::time_point now) {
    static const bool off = std::getenv("VC3_AUTO_UNLOCK") && !std::strcmp(std::getenv("VC3_AUTO_UNLOCK"), "0");
    static const unsigned long long need = [] {
        const char* e = std::getenv("VC3_AUTO_UNLOCK_LATE");
        return e ? std::strtoull(e, nullptr, 10) : 5ull;
    }();
    static int state = 0;  // 0 watching the lock, 1 settling on the free timer, 2 measuring it, 3 decided
    static Clock::time_point t0{};
    static vkp::DisplayTotals w0;
    static double locked_rate = 0;
    static u64 sk0 = 0;
    static int bad_windows = 0;
    static Clock::time_point running_since{};
    if (off || state == 3 || !g_dwm_lock) return;
    if (!sched::game_running()) return;
    if (!running_since.time_since_epoch().count()) running_since = now;
    if (now - running_since < std::chrono::seconds(20)) return;
    vkp::DisplayTotals t;
    if (!vkp::display_totals(t)) return;
    const auto restart = [&] { t0 = now, w0 = t, sk0 = g_skipped_total; };
    if (pause::active()) return restart();  // (paused: nothing to judge)
    if (state == 0 && !g_vs_locked) {  // only time spent locked counts
        bad_windows = 0;
        return restart();
    }
    if (!t0.time_since_epoch().count() || t.long_gap != w0.long_gap) return restart();
    const double secs = std::chrono::duration<double>(now - t0).count();
    if (state == 1) {
        if (secs >= 2) {
            state = 2;
            restart();
        }
        return;
    }
    if (secs < (state == 0 ? 10 : 30)) return;
    const unsigned long long ds = t.shown - w0.shown,
                             dm = (t.hitch - w0.hitch) + (t.close - w0.close) + (g_skipped_total - sk0);
    if (ds < 300 * secs / 10) return restart();  // (too few pictures counted: not a fair window)
    const double rate = double(dm) / double(ds);
    if (state == 0) {
        // Pictures shown closer together than the refresh: a variable-refresh display (G-Sync / FreeSync in a
        // window). It has no fixed refreshes to lock to; the compositor's timing goes erratic (on one Windows PC:
        // updated every 0.25-5 s, its refresh count jumping by thousands) and the lock steered by it made a
        // picture half a refresh late every ~0.25 s, then a run of 14-15 ms gaps (4-20% of pictures) as the
        // display caught up; on the free timer 0.5%. -> the game's own steady 60 Hz for good, no trial.
        const unsigned long long df = t.fast - w0.fast;
        if (df >= 20 && df * 100 >= ds * 3) {
            std::fprintf(stderr, "[present] %llu of %llu pictures were shown closer together than the display's refresh in %.0f s: "
                                 "variable refresh (G-Sync / FreeSync), game's own timer\n", df, ds, secs);
            g_lock_off = true;
            g_vs_locked = false;
            state = 3;
            return;
        }
        const bool bad = dm >= need && dm * 100 >= ds * (need ? 1 : 0);
        bad_windows = bad ? bad_windows + 1 : 0;
        if (bad_windows == 1) locked_rate = rate;
        if (bad_windows >= 2) {
            locked_rate = std::min(locked_rate, rate);  // (the better of the two windows: the fairer comparison)
            std::fprintf(stderr, "[present] locked to the compositor: %llu of %llu pictures missed their refresh in %.0f s "
                                 "(twice in a row); trying the game's own timer\n", dm, ds, secs);
            g_lock_off = true;
            g_vs_locked = false;
            state = 1;
        }
        return restart();
    }
    state = 3;
    if (rate < locked_rate / 2) {
        std::fprintf(stderr, "[present] own timer: %llu of %llu pictures missed their refresh in %.0f s (locked: %.1f%%): "
                             "keeping the own timer\n", dm, ds, secs, locked_rate * 100);
    } else {
        std::fprintf(stderr, "[present] own timer: %llu of %llu pictures missed their refresh in %.0f s (locked: %.1f%%): "
                             "no better, locking again\n", dm, ds, secs, locked_rate * 100);
        g_lock_off = false;
    }
}
#endif

bool present() {
    if (!g_glctx && !g_vulkan) return false;
#ifdef VC3_HAVE_VULKAN
    if (g_vulkan && g_surface_reset_at.time_since_epoch().count() && Clock::now() >= g_surface_reset_at) {
        g_surface_reset_at = {};
        vkp::reset_surface();
    }
#endif
    static u64 shown_seq = 0;
    static Clock::time_point last_present{}, last_mode_check{};
    const auto now = Clock::now();
    if (now - last_mode_check > std::chrono::seconds(1)) {
        last_mode_check = now;
        update_display_mode();
    }
    const u64 seq = g_display_seq.load(std::memory_order_acquire);
    const bool fresh = seq != shown_seq;
    choose_pacing();
    if ((!g_vs_k || g_fresh_only) && !fresh && !pause::active() && now - last_present < std::chrono::milliseconds(100)) return false;
    // Paused (the menu, the start-up hold): ~60 presents a second for the menu. Uncapped, a non-blocking swapchain
    // presented ~5000 times a second (the window loop calls straight back), taking CPU and GPU from the shader build.
    if (pause::active() && now - last_present < std::chrono::microseconds(16000)) return false;
    last_present = now;
    static u64 uploads = 0, skipped = 0;
    static const bool tp = std::getenv("VC3_TRACE_PRESENT") != nullptr;
    static double last_upload_ms = 0, last_present_ms = 0;
    static Clock::time_point last_done{};
    if (fresh && shown_seq && seq - shown_seq > 1) {
        skipped += seq - shown_seq - 1;
        if (tp)
            std::fprintf(stderr, "[present] skipped %llu picture(s) at vblank %llu: %.1f ms since the last present returned "
                                 "(it took: upload %.1f ms, present %.1f ms)\n",
                         (unsigned long long)(seq - shown_seq - 1), (unsigned long long)seq,
                         std::chrono::duration<double, std::milli>(now - last_done).count(), last_upload_ms, last_present_ms);
    }
    const auto t_up = Clock::now();
    // A line a minute for bug reports: pictures skipped (never shown) mean uneven frame pacing;
    // missed refreshes (a present that came back more than 1.5 refreshes after the one before) and the
    // longest present work (picture upload + draw, before the swap) show where the time went.
    static u64 m_missed = 0;
    static double m_worst_work = 0, m_worst_gap = 0;
    {
        static u64 m_presents = 0, m_new = 0, m_skipped = 0;
        static auto m_t0 = now;
        ++m_presents;
        if (fresh) {
            ++m_new;
            if (shown_seq && seq - shown_seq > 1) m_skipped += seq - shown_seq - 1, g_skipped_total += seq - shown_seq - 1;
        }
        if (now - m_t0 > std::chrono::seconds(60)) {
            std::fprintf(stderr, "[present] last minute: %llu presents, %llu new pictures, %llu skipped; %.2f Hz display, %s%s; "
                                 "missed refreshes %llu, longest present work %.1f ms, longest gap between presents %.1f ms, "
                                 "frames not ready at the flip %llu\n",
                         (unsigned long long)m_presents, (unsigned long long)m_new, (unsigned long long)m_skipped, g_refresh,
                         g_vs_locked ? "phase-locked" : "free timer", g_present_blocks ? ", vsync" : "",
                         (unsigned long long)m_missed, m_worst_work, m_worst_gap, (unsigned long long)g_pics_stale);
            g_pics_stale = 0;
#ifdef VC3_HAVE_VULKAN
            unsigned long long shown = 0, late = 0, close = 0;
            double worst = 0;
            if (g_vulkan && vkp::take_display_stats(shown, late, close, worst))
                std::fprintf(stderr, "[present] on screen: %llu pictures shown; a gap over 25 ms (an older picture stayed up) %llu times, "
                                     "worst %.1f ms; two within 8 ms (one barely seen) %llu times\n",
                             shown, late, worst, close);
#endif
#ifdef _WIN32
            // What the desktop compositor counted meanwhile (refreshes, frames it composed, late/dropped/missed).
            static platform::DwmCounters c0;
            static bool have0 = false;
            platform::DwmCounters c1;
            if (platform::dwm_counters(c1)) {
                if (have0)
                    std::fprintf(stderr, "[present] compositor last minute: %llu refreshes, %llu frames composed, %llu late, "
                                         "%llu dropped, %llu missed, %llu displayed\n",
                                 c1.refresh - c0.refresh, c1.composed - c0.composed, c1.late - c0.late, c1.dropped - c0.dropped,
                                 c1.missed - c0.missed, c1.displayed - c0.displayed);
                c0 = c1;
                have0 = true;
            }
#endif
            m_presents = m_new = m_skipped = m_missed = 0;
            m_worst_work = m_worst_gap = 0;
            m_t0 = now;
        }
    }
    if (fresh) {
        shown_seq = seq;
        u32 start;
        {
            std::lock_guard lk(g.m);
            start = g_display_start & (mem::kRamSize - 1);
        }
        select_picture(start);
        ++uploads;
    }
    const auto t_pr = Clock::now();
    draw_picture();
    // VC3_WINDOW_SHOT=from:to:step: save the picture (render resolution) every `step`
    // vblanks to work/wshots/VVVVV_fFFFFF.ppm (vblank, guest flip) -- for surveying a run.
    if (static const char* ws = std::getenv("VC3_WINDOW_SHOT"); ws && std::strchr(ws, ':') && fresh) {
        static long from = std::atol(ws), to = std::atol(std::strchr(ws, ':') + 1),
                    step = std::strchr(std::strchr(ws, ':') + 1, ':') ? std::atol(std::strchr(std::strchr(ws, ':') + 1, ':') + 1) : 60;
        static long next = from;
        // VC3_SHOT_BY_FLIP=1: from/to/step count guest flips instead of vblanks (the same
        // game frames whatever the host speed; tests/render/compare.py).
        static const bool by_flip = std::getenv("VC3_SHOT_BY_FLIP") != nullptr;
        const long at = by_flip ? long(g.flips.load()) : long(seq);
        static const bool cam_near = std::getenv("VC3_CAM_NEAR") != nullptr;
        if (at >= next && at <= to && (!cam_near || pgraph::glb::g_cam_near.load(std::memory_order_relaxed))) {
            next = at + std::max(1L, step);
            std::filesystem::create_directories("work/wshots");
            std::vector<u8> src;
            read_picture(src);
            char name[128];
            std::snprintf(name, sizeof name, "work/wshots/%05ld_f%05llu.ppm", long(seq), (unsigned long long)g.flips.load());
            if (cam_near)
                std::snprintf(name, sizeof name, "work/wshots/%05ld_f%05llu_%.2f_%.2f_%.2f.ppm", long(seq), (unsigned long long)g.flips.load(),
                              pgraph::glb::g_cam[0], pgraph::glb::g_cam[1], pgraph::glb::g_cam[2]);
            if (std::FILE* f = std::fopen(name, "wb")) {
                std::fprintf(f, "P6\n%d %d\n255\n", g_src_w, g_src_h);
                std::vector<u8> rgb(size_t(g_src_w) * size_t(g_src_h) * 3);
                for (size_t i = 0; i < size_t(g_src_w) * size_t(g_src_h); ++i) std::memcpy(&rgb[i * 3], &src[i * 4], 3);
                std::fwrite(rgb.data(), 1, rgb.size(), f);
                std::fclose(f);
            }
        }
    }
    // An input script's "match FILE" (tools/findframe.py): each new picture compared.
    if (fresh && match::active()) {
        std::vector<u8> src;
        read_picture(src);
        match::feed(src.data(), g_src_w, g_src_h, seq);
    }
    // An input script's "shot NAME" (picture checks, tools/checks.py): the next new picture (render resolution) to
    // $VC3_CHECK_DIR/NAME.ppm (default work/checks).
    if (std::string check; fresh && io::script_shot(check)) {
        static const std::string dir = std::getenv("VC3_CHECK_DIR") ? std::getenv("VC3_CHECK_DIR") : "work/checks";
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        std::vector<u8> src;
        read_picture(src);
        const std::string name = dir + "/" + check + ".ppm";
        if (std::FILE* f = std::fopen(name.c_str(), "wb")) {
            std::fprintf(f, "P6\n%d %d\n255\n", g_src_w, g_src_h);
            std::vector<u8> rgb(size_t(g_src_w) * size_t(g_src_h) * 3);
            for (size_t i = 0; i < size_t(g_src_w) * size_t(g_src_h); ++i) std::memcpy(&rgb[i * 3], &src[i * 4], 3);
            std::fwrite(rgb.data(), 1, rgb.size(), f);
            std::fclose(f);
            std::fprintf(stderr, "[script] picture %s (%dx%d, vblank %ld)\n", name.c_str(), g_src_w, g_src_h, long(seq));
        }
    }
    // A capture (F9): the window as shown, on GL here (Vulkan: in its presenter).
    if (!g_capture_shot.empty() && !g_vulkan) {
        int w = 0, h = 0;
        SDL_GetWindowSizeInPixels(g_window, &w, &h);
        std::vector<u8> px(size_t(w) * size_t(h) * 3);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, px.data());
        if (std::FILE* f = std::fopen(g_capture_shot.c_str(), "wb")) {
            std::fprintf(f, "P6\n%d %d\n255\n", w, h);
            for (int y = h - 1; y >= 0; --y) std::fwrite(&px[size_t(y) * size_t(w) * 3], 1, size_t(w) * 3, f);
            std::fclose(f);
        }
        g_capture_shot.clear();
    }
    // VC3_WINDOW_SHOT=N: save what the window shows at guest vblank N (work/window_shot.ppm,
    // window resolution) -- checks the display path, unlike VC3_SHOT_EVERY (guest RAM).
    if (static const long shot_at = std::getenv("VC3_WINDOW_SHOT") && !std::strchr(std::getenv("VC3_WINDOW_SHOT"), ':')
                                        ? std::atol(std::getenv("VC3_WINDOW_SHOT")) : -1;
        shot_at >= 0 && fresh && seq >= u64(shot_at)) {
        static bool done = false;
        if (!done && !g_vulkan) {
            done = true;
            int w = 0, h = 0;
            SDL_GetWindowSizeInPixels(g_window, &w, &h);
            std::vector<u8> px(size_t(w) * size_t(h) * 3);
            glPixelStorei(GL_PACK_ALIGNMENT, 1);
            glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, px.data());
            if (std::FILE* f = std::fopen("work/window_shot.ppm", "wb")) {
                std::fprintf(f, "P6\n%d %d\n255\n", w, h);
                for (int y = h - 1; y >= 0; --y) std::fwrite(&px[size_t(y) * size_t(w) * 3], 1, size_t(w) * 3, f);
                std::fclose(f);
            }
            // ...and the picture itself at render resolution (work/window_src.ppm).
            std::vector<u8> src;
            read_picture(src);
            if (std::FILE* f = std::fopen("work/window_src.ppm", "wb")) {
                std::fprintf(f, "P6\n%d %d\n255\n", g_src_w, g_src_h);
                std::vector<u8> rgb(size_t(g_src_w) * size_t(g_src_h) * 3);
                for (size_t i = 0; i < size_t(g_src_w) * size_t(g_src_h); ++i) std::memcpy(&rgb[i * 3], &src[i * 4], 3);
                std::fwrite(rgb.data(), 1, rgb.size(), f);
                std::fclose(f);
            }
            std::fprintf(stderr, "[present] (guest flip %llu at this vblank)\n", (unsigned long long)g.flips.load());
            std::fprintf(stderr, "[present] wrote work/window_shot.ppm (%dx%d, source %dx%d %s)\n", w, h, g_src_w, g_src_h,
                         g_src_from_ram ? "from guest RAM" : "from GPU");
        }
    }
    const auto t_swap = Clock::now();
    m_worst_work = std::max(m_worst_work, std::chrono::duration<double, std::milli>(t_swap - now).count());
    // A new picture goes up a fixed time after its tick. With the game on its own timer (a display that isn't ~60 Hz)
    // the time from tick to present followed the picture work and the queue (0.2-8 ms): on a
    // variable-refresh display (G-Sync / FreeSync / VRR), where each present is a refresh, the pictures' time on screen
    // wobbled 15-18 ms (a VRR desktop). The due time: how late presents get ready (97th percentile of the last
    // 4 s, + 0.3 ms), so nearly all go at the same point after their tick; a later one goes at once and raises it.
    // (hotd3-recomp does the same.) Not with the vsync lock (the refreshes pace those), paused, or fast-forwarding.
    // Only on displays above 65 Hz (where variable refresh happens): at a fixed 60 Hz the refreshes set the rhythm and
    // the wait only added delay (Windows 60 Hz, compositor bypassed: 99.2% vs 98.2% on time, +3.5 ms).
    // Linux only: Windows on a high-refresh display (fullscreen 120 Hz mode) measured the same with and without it (on screen:
    // 232 vs 219 late pictures a minute, 50.0% vs 48.9% within 1 ms) -- the wait only added latency there.
    // VC3_PRESENT_DUE=0: off, =1: on (Windows too). The wait itself is right before the submit, in the Vulkan presenter. Vulkan only: its
    // presenter's own work (image, recording, the queue it shares with the GPU thread) is what varied; OpenGL's swaps
    // already leave 0.4 ms after the tick, 0.1 ms apart (a due time only added ~4 ms there).
    static double due_ms = 2.0;
    static long long due_tick_ns = 0;  // the tick of the present that waits (0: none)
    due_tick_ns = 0;
    static const bool due_on = [] {
        const char* e = std::getenv("VC3_PRESENT_DUE");
#ifdef _WIN32
        return e && !std::strcmp(e, "1");
#else
        return !(e && !std::strcmp(e, "0"));
#endif
    }();
    if (due_on && g_vulkan && g_refresh > 65.0 && fresh && !g_vs_locked.load(std::memory_order_relaxed) && !pause::active() && !g_fast_hold.load(std::memory_order_relaxed) &&
        g_scene_fast.load(std::memory_order_relaxed) <= 1) {
        const s64 t = g_tick_ns.load(std::memory_order_relaxed);
        const double since = double(to_ns(Clock::now()) - t) / 1e6;
        if (t && since >= 0 && since < 16.0) due_tick_ns = t;
    }
    // Learn from when a present was ready (just before its wait).
    auto learn = [](double ready) {
        if (ready < 0 || ready >= 16.0) return;
        static double ring[240] = {};
        static int n = 0;
        ring[n % 240] = ready;
        if (++n % 60 == 0 && n >= 240) {
            double sorted[240];
            std::copy(std::begin(ring), std::end(ring), sorted);
            std::nth_element(sorted, sorted + 232, sorted + 240);
            due_ms = sorted[232] + 0.3;
        }
        if (ready > due_ms) due_ms += (ready - due_ms) * 0.25;
        due_ms = std::clamp(due_ms, 0.5, 6.0);
        if (static const bool tp2 = std::getenv("VC3_TRACE_PRESENT") != nullptr; tp2 && n % 600 == 0)
            std::fprintf(stderr, "[present] due %.2f ms after the tick\n", due_ms);
    };
#ifdef VC3_HAVE_VULKAN
    if (g_vulkan) {
        int w = 0, h = 0;
        SDL_GetWindowSizeInPixels(g_window, &w, &h);
        float x, y, pw, ph;
        picture_rect(float(w), float(h), x, y, pw, ph);
        std::vector<OverlayImage> images;
        const std::vector<OverlayRect> rects = overlay_rects(w, h, x, y, pw, ph, images);
        if (vkp::screen_trace_on()) {
            long long vb = 0, per = 0;
            unsigned long long cnt = 0;
#ifdef _WIN32
            platform::dwm_timing(vb, per, cnt);
#endif
            vkp::note_screen_meta(g_tick_ns.load(std::memory_order_relaxed), vb, cnt);
        }
        if (due_tick_ns) vkp::set_present_not_before(due_tick_ns + s64(due_ms * 1e6));
        vkp::present(x, y, pw, ph, rects, images, overlay_ui().get());
        if (due_tick_ns) learn(double(vkp::present_ready_ns() - due_tick_ns) / 1e6);
    } else
#endif
    {
        SDL_GL_SwapWindow(g_window);
        if (static const bool tp3 = std::getenv("VC3_TRACE_PRESENT") != nullptr; tp3 && fresh && !pause::active()) {
            // (testing) how evenly swaps leave after their tick: spread of tick -> swap, per 600 new pictures
            static double sum = 0, sum2 = 0, worst = 0;
            static int k = 0;
            const double d = double(to_ns(Clock::now()) - g_tick_ns.load(std::memory_order_relaxed)) / 1e6;
            if (d >= 0 && d < 16.0) sum += d, sum2 += d * d, worst = std::max(worst, d), ++k;
            if (k == 600) {
                const double m = sum / k;
                std::fprintf(stderr, "[present] GL swap after the tick: mean %.2f ms, spread %.2f ms, latest %.2f ms\n", m,
                             std::sqrt(std::max(0.0, sum2 / k - m * m)), worst);
                sum = sum2 = worst = 0, k = 0;
            }
        }
        // Hard sync (OpenGL, VSync): wait here until the swap is done. Otherwise the driver queues
        // frames ahead -- NVIDIA on Windows up to 3, plus the copy on Optimus laptops -- which adds
        // input lag and makes the time a present returns say little about the real refresh (which
        // the vsync lock steers by). On by default on Windows; VC3_GL_HARD_SYNC=0/1 overrides.
        static const bool hard_sync = [] {
            if (const char* e = std::getenv("VC3_GL_HARD_SYNC")) return std::strcmp(e, "0") != 0;
#ifdef _WIN32
            return true;
#else
            return false;
#endif
        }();
        if (hard_sync && g_present_blocks && !g_dwm_mode) glFinish();
    }
    {
        const auto done_at = Clock::now();
        if (last_done.time_since_epoch().count()) {
            const double gap = std::chrono::duration<double, std::milli>(done_at - last_done).count();
            if (gap < 1000) {
                m_worst_gap = std::max(m_worst_gap, gap);
                // (only where presents follow every refresh: 60/120/180/240 Hz; elsewhere they follow the pictures)
                if (g_vs_k && !g_fresh_only && g_present_blocks && g_refresh > 0 && gap > 1.5 * 1000.0 / g_refresh) ++m_missed;
            }
        }
        last_done = done_at;
    }
    last_upload_ms = std::chrono::duration<double, std::milli>(t_pr - t_up).count();
    last_present_ms = std::chrono::duration<double, std::milli>(last_done - t_pr).count();
#ifdef _WIN32
    // VC3_TRACE_FRAMES=1 (Windows, testing): every present to vc3.frames.csv beside the log -- when the game ticked,
    // the present's start and return, and the compositor's counters at that moment (where the display side is
    // otherwise invisible: AMD's Vulkan driver on Windows has no present-wait).
    if (static const bool tf = std::getenv("VC3_TRACE_FRAMES") != nullptr; tf) {
        static std::FILE* f = [] {
            std::FILE* o = std::fopen("vc3.frames.csv", "w");
            if (o) std::fprintf(o, "vblank,new_picture,tick_ns,present_start_ns,present_end_ns,dwm_vblank_ns,dwm_refresh,"
                                   "dwm_composed,dwm_late,dwm_dropped,dwm_missed,dwm_displayed,locked\n");
            return o;
        }();
        platform::DwmCounters c;
        platform::dwm_counters(c);
        if (f) {
            std::fprintf(f, "%llu,%d,%lld,%lld,%lld,%lld,%llu,%llu,%llu,%llu,%llu,%llu,%d\n", (unsigned long long)seq, int(fresh),
                         (long long)g_tick_ns.load(std::memory_order_relaxed), (long long)to_ns(t_pr), (long long)to_ns(last_done),
                         c.vblank_ns, c.refresh, c.composed, c.late, c.dropped, c.missed, c.displayed, int(g_vs_locked.load()));
            static int n = 0;
            if (++n % 600 == 0) std::fflush(f);
        }
    }
    if (static const bool force = std::getenv("VC3_KMT_VBLANK") && !std::strcmp(std::getenv("VC3_KMT_VBLANK"), "1"); force)
        switch_to_kmt("VC3_KMT_VBLANK=1");
    if (g_kmt) report_kmt_timing();
    else if (g_dwm_lock) report_dwm_timing();
#ifdef VC3_HAVE_VULKAN
    if (g_vulkan) auto_lock_check(now);
#endif
#endif
    if (g_vs_k && !g_dwm_lock) {
#ifndef _WIN32
        if (!report_shown_clock())
#endif
            on_refresh(last_done);
    }
    if (tp) {
        static u64 n = 0, base_frames = 0;
        static auto t0 = now;
        ++n;
        if (now - t0 > std::chrono::seconds(5)) {
            const u64 fr = g.frames;
            std::fprintf(stderr, "[present] 5 s: %llu presents, %llu new pictures, %llu skipped, %llu guest vblanks, %s; "
                                 "pictures from GPU %llu, from RAM %llu (no GPU frame %llu, CPU-drawn %llu)\n",
                         (unsigned long long)n, (unsigned long long)uploads, (unsigned long long)skipped,
                         (unsigned long long)(fr - base_frames), g_vs_locked ? "phase-locked" : "free timer",
                         (unsigned long long)g_pics_gpu, (unsigned long long)g_pics_ram, (unsigned long long)g_pics_none,
                         (unsigned long long)g_pics_cpu_wrote);
            g_pics_gpu = g_pics_ram = g_pics_none = g_pics_cpu_wrote = 0;
            n = uploads = skipped = 0;
            base_frames = fr;
            t0 = now;
        }
    }
    return true;
}

void shutdown() {
#ifdef VC3_HAVE_VULKAN
    vkp::shutdown();
#endif
    if (g_glctx) SDL_GL_DestroyContext(g_glctx);
    g_glctx = nullptr;
}

}  // namespace vc3::gpu
