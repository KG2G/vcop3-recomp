#include "scheduler.h"

#ifdef _WIN32
#include <immintrin.h>
#endif
#include "platform.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdlib>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "vc3/recomp.h"
#include "det.h"

namespace vc3 {

std::atomic<bool> g_yield_request{false};

namespace sched {
std::atomic<bool> g_pause_request{false};
namespace {

// Host threads that aren't guest threads (the kernel worker delivering ISRs and
// DPCs) run above every guest thread, like DISPATCH_LEVEL work on the real kernel.
constexpr int kHostPriority = 64;

// A queued thread's priority is read live from its source, so raising the
// priority of a thread that is already waiting for the lock (CRI boosts its idle
// thread that way) takes effect immediately.
//
// Handing the lock over wakes only the thread that gets it, through its own wake-up
// object. Thread wake-ups are slow on Windows (MinGW's condition variables, the OS
// scheduler), and the game hands the lock over hundreds of times a second: waking every
// waiter on each handoff (and the slower wake-up there) cost Windows about one frame in
// six (laggy input, late coins). There a waiter also spins briefly before sleeping.
#ifdef _WIN32
thread_local void* t_wake = platform::make_event();  // auto-reset; lives with the thread
#else
thread_local std::condition_variable t_wake;
#endif
struct Waiter {
    const std::atomic<int>* source;
    int fixed;  // priority for threads without a source
    int64_t seq;  // order within a priority: lower first (front placements are negative)
    std::atomic<bool> granted{false};
    int64_t granted_at = 0;  // steady-clock ns (handoff timing for the log)
    int64_t queued_at = std::chrono::steady_clock::now().time_since_epoch().count();  // (anti-starvation)
    bool boost = false;      // granted because it starved: runs at kBoostPriority for one slice
    int floor = INT_MIN;     // still within such a slice (handed the lock to a higher thread meanwhile): at least this
#ifdef _WIN32
    void* wake = t_wake;
#else
    std::condition_variable* wake = &t_wake;
#endif
    int priority() const { return std::max(source ? source->load(std::memory_order_relaxed) : fixed, floor); }
};

std::mutex g_m;
bool g_owned = false;
bool g_owner_boosted = false;  // the owner runs on an anti-starvation boost (g_m)
int g_owner_priority = 0;
int64_t g_seq = 0, g_front_seq = 0;
std::vector<Waiter*> g_waiters;
std::atomic<int> g_best_waiting{INT_MIN};  // highest priority among waiters (INT_MIN: none)
// Anti-starvation, as the NT kernel's balance-set manager does: a ready thread that hasn't had the CPU
// for a while runs once at a raised priority. Without it, a higher-priority thread spinning on work a
// lower one must do (CRI's thread 7, priority 10, waiting on threads of 6-9) held the game still until
// a pause reshuffled the threads (issue #23: "pressing Esc twice fixes it").
constexpr int64_t kStarveNs = 100'000'000;  // waited this long for the lock: its turn
constexpr int64_t kBoostNs = 20'000'000;    // ... for one time slice
constexpr int kBoostPriority = 15;
std::atomic<int64_t> g_oldest_wait{INT64_MAX};  // queued_at of the longest waiter (INT64_MAX: none)
std::atomic<bool> g_starve_on{false};  // from the first stage on (sched::anti_starvation): boot's thread setup as before
thread_local int64_t t_boost_until = 0;
// Handoff timing for the log: from being granted the lock to running.
std::atomic<unsigned long long> g_handoffs{0}, g_handoff_ns_sum{0}, g_handoff_ns_max{0};
std::atomic<int64_t> g_owner_since{0};      // steady-clock ns when the current owner got the lock
void (*g_hook)() = nullptr;
bool g_fifo = false;  // VC3_SCHED_FIFO=1: ignore priorities (the old behaviour; debugging aid)

thread_local const std::atomic<int>* t_priority = nullptr;

}  // namespace
std::atomic<uint64_t> g_yields{0}, g_refused_irql{0}, g_refused_prio{0};
std::atomic<uint64_t> g_io_ns{0};
namespace {
// VC3_TRACE_SCHED=1: once a second, how long each thread held the guest lock.
bool g_trace = false;
struct HoldStat { int priority; uint64_t ns; };
std::map<const void*, HoldStat> g_hold;  // key: priority source (nullptr: host threads)
thread_local std::chrono::steady_clock::time_point t_acquired;
std::atomic<uint64_t> g_max_hold_ns{0};
std::atomic<int> g_max_hold_prio{0};
void trace_report() {
    static auto last = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (now - last < std::chrono::seconds(1)) return;
    last = now;
    char hdr[160];
    std::snprintf(hdr, sizeof hdr, "[sched] yields %llu, refused: irql %llu prio %llu; best waiting %d; lock held (ms):",
                  (unsigned long long)g_yields.exchange(0), (unsigned long long)g_refused_irql.exchange(0),
                  (unsigned long long)g_refused_prio.exchange(0), g_best_waiting.load());
    std::string r = hdr;
    for (auto& [k, v] : g_hold) {
        char b[64];
        std::snprintf(b, sizeof b, " %p/p%d=%.0f", k, v.priority, double(v.ns) / 1e6);
        r += b;
        v.ns = 0;
    }
    std::fprintf(stderr, "%s\n", r.c_str());
}

int64_t now_ns() { return std::chrono::steady_clock::now().time_since_epoch().count(); }

int my_priority() {
    if (g_fifo) return 0;
    if (!t_priority) return kHostPriority;
    const int p = t_priority->load(std::memory_order_relaxed);
    if (t_boost_until) {
        if (now_ns() < t_boost_until) return std::max(p, kBoostPriority);
        t_boost_until = 0;
    }
    return p;
}

void update_best() {
    int best = INT_MIN;
    int64_t oldest = INT64_MAX;
    for (const Waiter* w : g_waiters) {
        best = std::max(best, g_fifo ? 0 : w->priority());
        oldest = std::min(oldest, w->queued_at);
    }
    g_best_waiting.store(best, std::memory_order_relaxed);
    g_oldest_wait.store(oldest, std::memory_order_relaxed);
}

// A waiter has gone without the lock for kStarveNs.
bool starving() {
    if (g_fifo || !g_starve_on.load(std::memory_order_relaxed)) return false;
    const int64_t oldest = g_oldest_wait.load(std::memory_order_relaxed);
    return oldest != INT64_MAX && now_ns() - oldest > kStarveNs;
}

}  // namespace

void set_priority_source(const std::atomic<int>* p) { t_priority = p; }
void anti_starvation(bool on) { g_starve_on = on; }
std::atomic<bool> g_game_running{false};
void set_game_running() { g_game_running = true; }
bool game_running() { return g_game_running.load(std::memory_order_relaxed); }

void priority_changed() {
    std::lock_guard lk(g_m);
    update_best();
    if (g_owned && g_best_waiting.load(std::memory_order_relaxed) > g_owner_priority)
        g_yield_request.store(true, std::memory_order_relaxed);
}

static void acquire_raw(bool front = false) {
    const int prio = my_priority();
    std::unique_lock lk(g_m);
    if (!g_owned && g_waiters.empty()) {
        g_owned = true;
        g_owner_boosted = false;
        g_owner_priority = prio;
        t_acquired = std::chrono::steady_clock::now();
        g_owner_since.store(t_acquired.time_since_epoch().count(), std::memory_order_relaxed);
        return;
    }
    // NT ready-queue placement: a thread preempted by a higher-priority one goes
    // back to the front of its priority's queue; one whose time slice ran out (or
    // that just became ready) goes to the back.
    Waiter w{g_fifo ? nullptr : t_priority, prio, front ? --g_front_seq : g_seq++};
    // A boosted thread that gave way (to an interrupt or a priority-15 thread) keeps its boost while it waits:
    // otherwise every interrupt ended its slice and a starved thread (the Sofdec movie decoder at mission
    // select) never got enough turns.
    if (!g_fifo && t_boost_until && now_ns() < t_boost_until) w.floor = kBoostPriority;
    g_waiters.push_back(&w);
    update_best();
    // A higher-priority thread became ready: ask the running one to yield at its next
    // back-edge instead of waiting for the time slice to end.
    // (A boosted owner also gives way to a real priority-15 thread: the boost doesn't outrank those.)
    if (g_owned && (prio > g_owner_priority || (g_owner_boosted && prio >= kBoostPriority)))
        g_yield_request.store(true, std::memory_order_relaxed);
#ifdef _WIN32
    lk.unlock();
    // A handoff that comes within a few microseconds needs no OS wake-up at all.
    for (int i = 0; i < 2000 && !w.granted.load(std::memory_order_acquire); ++i) _mm_pause();
    while (!w.granted.load(std::memory_order_acquire)) platform::wait_event(w.wake, ~0u);
#else
    w.wake->wait(lk, [&] { return w.granted.load(std::memory_order_relaxed); });
    lk.unlock();
#endif
    if (w.boost) {
        t_boost_until = now_ns() + kBoostNs;
        static std::atomic<int> logged{0};
        if (logged.fetch_add(1) < 20)
            std::fprintf(stderr, "[sched] a thread (priority %d) waited %.0f ms for its turn: given one (anti-starvation)\n",
                         w.priority(), double(w.granted_at - w.queued_at) / 1e6);
    }
    {
        const int64_t now = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto ns = uint64_t(std::max<int64_t>(0, now - w.granted_at));
        ++g_handoffs;
        g_handoff_ns_sum += ns;
        if (ns > g_handoff_ns_max.load(std::memory_order_relaxed)) g_handoff_ns_max.store(ns, std::memory_order_relaxed);
    }
    t_acquired = std::chrono::steady_clock::now();
}

static bool det_acquire();
static void det_run_hook();
void gil_acquire() {
    if (det::g_on && det_acquire()) return;
    acquire_raw();
    if (g_hook) g_hook();
}

// Hand the lock to a higher-priority waiter and get it back ahead of our equals.
void yield_preempted() {
    if (det::g_on) { det_check_preempt(); return; }
    gil_release();
    acquire_raw(true);
    if (g_hook) g_hook();
}

void set_acquire_hook(void (*hook)()) { g_hook = hook; }

// Hand the lock to the highest-priority waiter (FIFO among equals), or free it.
void take_max_hold(uint64_t& ns, int& priority) {
    ns = g_max_hold_ns.exchange(0);
    priority = g_max_hold_prio.load();
}

void gil_release() {
    if (det::g_on) return;  // deterministic mode: the lock changes hands only through det_* (below)
#ifdef _WIN32
    void* wake_after = nullptr;
#endif
    {
        const uint64_t held = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t_acquired).count());
        if (held > g_max_hold_ns.load(std::memory_order_relaxed)) {
            g_max_hold_ns.store(held, std::memory_order_relaxed);
            g_max_hold_prio.store(my_priority(), std::memory_order_relaxed);
        }
        std::lock_guard lk(g_m);
        if (g_trace) {
            HoldStat& h = g_hold[t_priority];
            h.priority = my_priority();
            h.ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_acquired).count());
            trace_report();
        }
        if (g_waiters.empty()) {
            g_owned = false;
        } else {
            size_t best = 0;
            for (size_t i = 1; i < g_waiters.size(); ++i) {
                const Waiter* a = g_waiters[i];
                const Waiter* b = g_waiters[best];
                const int pa = g_fifo ? 0 : a->priority(), pb = g_fifo ? 0 : b->priority();
                if (pa > pb || (pa == pb && a->seq < b->seq)) best = i;
            }
            // Anti-starvation: the longest waiter, once it has waited kStarveNs, goes first (boosted) -- but never
            // ahead of a thread at the boost priority or above (the XDK USB driver's threads, 15): NT's boost
            // doesn't outrank them either. After the start-up shader hold every thread is ready at once, and
            // oldest-first turns of 20 ms each kept the USB threads waiting 100-190 ms; the driver's transfers
            // then timed out and its clean-up walked a freed descriptor (Windows boot crash in fn_001ac5a4).
            bool boost = false;
            if (starving() && (g_fifo ? 0 : g_waiters[best]->priority()) < kBoostPriority) {
                size_t oldest = 0;
                for (size_t i = 1; i < g_waiters.size(); ++i)
                    if (g_waiters[i]->queued_at < g_waiters[oldest]->queued_at) oldest = i;
                if (oldest != best) {
                    best = oldest;
                    boost = true;
                }
            }
            Waiter* w = g_waiters[best];
            w->boost = boost;
            g_waiters.erase(g_waiters.begin() + std::ptrdiff_t(best));
            update_best();
            const int64_t now = std::chrono::steady_clock::now().time_since_epoch().count();
            g_owner_since.store(now, std::memory_order_relaxed);
            g_owned = true;
            g_owner_boosted = boost;
            g_owner_priority = g_fifo ? 0 : boost ? std::max(w->priority(), kBoostPriority) : w->priority();
            w->granted_at = now;
#ifdef _WIN32
            void* const wake = w->wake;  // (w may be gone once granted: copy first)
            w->granted.store(true, std::memory_order_release);
            wake_after = wake;
#else
            w->granted.store(true, std::memory_order_relaxed);
            w->wake->notify_one();  // under the lock: the waiter can't return (and go) before
#endif
        }
    }
#ifdef _WIN32
    if (wake_after) platform::set_event(wake_after);
#endif
}

std::string describe_lock() {
    std::lock_guard lk(g_m);
    char b[96];
    const double held_ms = double(std::chrono::steady_clock::now().time_since_epoch().count() -
                                  g_owner_since.load(std::memory_order_relaxed)) / 1e6;
    std::snprintf(b, sizeof b, "lock %s (owner priority %d, %.0f ms), waiting:", g_owned ? "held" : "free", g_owner_priority,
                  g_owned ? held_ms : 0.0);
    std::string r = b;
    for (const Waiter* w : g_waiters) r += " p" + std::to_string(w->priority());
    if (g_waiters.empty()) r += " none";
    return r;
}

void take_handoff_stats(double& avg_us, double& max_us, unsigned long long& count) {
    count = g_handoffs.exchange(0);
    const unsigned long long sum = g_handoff_ns_sum.exchange(0);
    avg_us = count ? double(sum) / double(count) / 1e3 : 0;
    max_us = double(g_handoff_ns_max.exchange(0)) / 1e3;
}

void start_preemption() {
    static std::once_flag once;
    std::call_once(once, [] {
        if (det::g_on) return;  // no wall-clock time slices (det_tick counts back-edges instead)
        g_fifo = std::getenv("VC3_SCHED_FIFO") != nullptr;
        g_trace = std::getenv("VC3_TRACE_SCHED") != nullptr;
        // Time slice for round-robin among equal-priority threads: about the Xbox
        // kernel's quantum (~20 ms). Higher-priority threads don't wait for it (they
        // preempt at the next back-edge). Much shorter slices let freshly created
        // threads run before their creator can suspend them, which the real kernel
        // wouldn't, and which deadlocked CRI's thread setup. VC3_SLICE_US overrides.
        static const int slice_us = std::getenv("VC3_SLICE_US") ? std::atoi(std::getenv("VC3_SLICE_US")) : 20000;
        // The slice is the owner's own: counted from when it got the lock (like NT's
        // per-thread quantum), so a thread that just got the CPU isn't cut off at once.
        std::thread([] {
            const int64_t slice_ns = int64_t(slice_us) * 1000;
            for (;;) {
                std::this_thread::sleep_for(std::chrono::microseconds(std::max(slice_us / 4, 250)));
                if (g_best_waiting.load(std::memory_order_relaxed) == INT_MIN) continue;
                if (starving()) {  // someone has had no turn for too long: the owner gives way at its next chance
                    g_yield_request.store(true, std::memory_order_relaxed);
                    continue;
                }
                const int64_t now = std::chrono::steady_clock::now().time_since_epoch().count();
                if (now - g_owner_since.load(std::memory_order_relaxed) >= slice_ns)
                    g_yield_request.store(true, std::memory_order_relaxed);
            }
        }).detach();
    });
}

// A thread of priority `prio` was just made ready (resumed / woken). On the real
// single-core kernel it preempts the caller immediately if it outranks it; here it
// is a host thread that must first queue for the lock, so wait briefly for that
// and then hand over.
void preempt_for(int prio) {
    if (det::g_on) { det_check_preempt(); return; }
    if (g_fifo || prio <= my_priority()) return;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
    while (g_best_waiting.load(std::memory_order_relaxed) < prio) {
        if (std::chrono::steady_clock::now() > deadline) return;
        std::this_thread::yield();
    }
    yield_preempted();
}

// A strictly higher-priority thread is waiting (preemption, not time-slice end).
bool preempted() { return g_best_waiting.load(std::memory_order_relaxed) > my_priority(); }

bool should_yield() {
    // Time slices only rotate among threads of equal priority; a lower-priority
    // thread never runs while a higher one is ready.
    return g_best_waiting.load(std::memory_order_relaxed) >= my_priority() || starving();
}

void yield_to_equals() {
    if (det::g_on) { det_yield(); return; }
    if (preempted()) {
        yield_preempted();
    } else if (should_yield()) {
        gil_release();
        gil_acquire();
    }
}

// ================================================================ deterministic mode
// The lock is handed over only by its owner, at points fixed by guest progress: blocking (det_block),
// yielding, a time slice counted in back-edges, or a thread it made ready outranking it. The ready
// queue order comes from the owner's own actions, so both PCs pick the same thread every time.
namespace {
struct DetT {
    const std::atomic<int>* prio = nullptr;
    int64_t seq = 0;
    bool granted = false;
    bool started = false;  // (has taken the lock once: its first take runs the acquire hook however it got it)
    std::condition_variable cv;
    int priority() const { return prio ? prio->load(std::memory_order_relaxed) : kHostPriority; }
};
std::mutex g_dm;
std::vector<DetT*> g_dready;
DetT* g_drun = nullptr;
int64_t g_dseq = 0, g_dfront = 0;
uint64_t g_dslice_start = 0;
bool g_dpreempt = false;
thread_local DetT* t_det = nullptr;
// About the Xbox kernel's ~20 ms quantum at the default 20 ns per back-edge.
const uint64_t kDetSlice = std::getenv("VC3_DET_SLICE") ? std::strtoull(std::getenv("VC3_DET_SLICE"), nullptr, 10) : 1'000'000;

size_t det_best() {  // (g_dm held, queue not empty)
    size_t best = 0;
    for (size_t i = 1; i < g_dready.size(); ++i) {
        const int pa = g_dready[i]->priority(), pb = g_dready[best]->priority();
        if (pa > pb || (pa == pb && g_dready[i]->seq < g_dready[best]->seq)) best = i;
    }
    return best;
}
int det_best_priority() {  // (g_dm held)
    int b = INT_MIN;
    for (const DetT* t : g_dready) b = std::max(b, t->priority());
    return b;
}

// The owner gives up the lock (`requeue`: back = 1, front = -1, not at all = 0) and returns once it has
// it again. With nobody ready, the owner's host thread moves virtual time on itself (idle_step), which
// may make a thread ready, the owner included.
void det_switch(DetT* self, int requeue) {
    std::unique_lock lk(g_dm);
    if (requeue) {
        self->seq = requeue < 0 ? --g_dfront : g_dseq++;
        g_dready.push_back(self);
    }
    g_drun = nullptr;  // (nobody runs guest code meanwhile: a blocked owner can be made ready again)
    for (;;) {
        if (g_dready.empty()) {
            lk.unlock();
            det::idle_step();
            lk.lock();
            continue;
        }
        const size_t i = det_best();
        DetT* next = g_dready[i];
        g_dready.erase(g_dready.begin() + std::ptrdiff_t(i));
        g_dslice_start = det::g_ticks;
        g_drun = next;
        if (next == self) return;
        next->granted = true;
        next->cv.notify_one();
        break;
    }
    if (!self) return;  // (an exiting thread)
    self->granted = false;
    self->cv.wait(lk, [&] { return self->granted; });
}
}  // namespace

void* det_new_thread(const std::atomic<int>* prio) {
    DetT* t = new DetT;  // (lives as long as the thread; a few dozen at most)
    t->prio = prio;
    std::lock_guard lk(g_dm);
    // The boot thread: nobody owns the lock yet. (Only the first: a thread made while every thread waits --
    // by a DPC run from idle_step, with no owner -- is queued like any other, not run at once beside it.)
    static bool booted = false;
    if (!booted) {
        booted = true;
        g_drun = t;
        t->granted = true;
        return t;
    }
    t->seq = g_dseq++;
    g_dready.push_back(t);
    if (g_drun && t->priority() > g_drun->priority()) { g_dpreempt = true; det::g_next = det::g_ticks; }
    return t;
}

void det_attach(void* h) { t_det = static_cast<DetT*>(h); }
void* det_self() { return t_det; }

static bool det_acquire() {
    if (!t_det) {
        std::fprintf(stderr, "[det] a host thread without a guest thread took the guest lock\n");
        std::abort();
    }
    std::unique_lock lk(g_dm);
    const bool first = !t_det->started;
    t_det->started = true;
    if (g_drun == t_det) {  // (already the owner: a release/acquire pair is a no-op here)
        // A new thread can find itself the owner already (granted before its host thread got here): it still
        // runs the hook -- a thread created suspended parks there -- as it does when it waits for the grant.
        if (first) {
            lk.unlock();
            det_run_hook();
        }
        return true;
    }
    t_det->cv.wait(lk, [] { return t_det->granted; });
    lk.unlock();
    det_run_hook();
    return true;
}
static void det_run_hook() { if (g_hook) g_hook(); }

void det_block() {
    det_switch(t_det, 0);
    det_run_hook();
}

void det_ready(void* h) {
    DetT* t = static_cast<DetT*>(h);
    std::lock_guard lk(g_dm);
    if (t == g_drun || std::find(g_dready.begin(), g_dready.end(), t) != g_dready.end()) return;
    t->seq = g_dseq++;
    g_dready.push_back(t);
    if (g_drun && t->priority() > g_drun->priority()) { g_dpreempt = true; det::g_next = det::g_ticks; }
}

void det_exit() { det_switch(nullptr, 0); }

void det_check_preempt() {
    if (det::in_service() || !t_det) return;
    bool go;
    {
        std::lock_guard lk(g_dm);
        go = det_best_priority() > t_det->priority();
        g_dpreempt = false;
    }
    if (go) { det_switch(t_det, -1); det_run_hook(); }
}

void det_yield() {
    if (det::in_service() || !t_det) return;
    bool go;
    {
        std::lock_guard lk(g_dm);
        go = det_best_priority() >= t_det->priority();
    }
    if (go) { det_switch(t_det, 1); det_run_hook(); }
}

void det_tick() {
    if (det::in_service() || !t_det) return;
    int requeue = 0;
    {
        std::lock_guard lk(g_dm);
        const int best = det_best_priority(), mine = t_det->priority();
        if (best > mine) requeue = -1;
        else if (best == mine && det::g_ticks - g_dslice_start >= kDetSlice) requeue = 1;
        g_dpreempt = false;
    }
    if (requeue) { det_switch(t_det, requeue); det_run_hook(); }
}

}  // namespace sched

void yield_point(Cpu& c) {
    // Code at IRQL >= DISPATCH_LEVEL (DPCs, ISRs, KeRaiseIrql sections) is never
    // preempted on the real kernel; that is how drivers protect shared state.
    // The IRQL lives in the KPCR (fs:[0x24]). Keep the request pending for later.
    if (c.fs_base && rd<uint8_t>(c.fs_base + 0x24) >= 2) {
        sched::g_refused_irql.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    g_yield_request.store(false, std::memory_order_relaxed);
    if (sched::g_pause_request.load(std::memory_order_relaxed)) {  // the pause menu: park (acquire hook)
        sched::gil_release();
        sched::gil_acquire();
        return;
    }
    if (!sched::should_yield()) {
        sched::g_refused_prio.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    sched::g_yields.fetch_add(1, std::memory_order_relaxed);
    if (sched::preempted()) {
        sched::yield_preempted();
    } else {
        sched::gil_release();
        sched::gil_acquire();
    }
}

}  // namespace vc3
