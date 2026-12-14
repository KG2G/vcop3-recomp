// Sampling profiler (VC3_PROFILE=from:to, in vblanks; "1" = whole run; "stop:N" = the N vblanks after VC3_FAST_STOP_FRAME).
//
// ITIMER_PROF fires SIGPROF every 1 ms of process CPU time, on whichever thread is
// running; the handler records the interrupted instruction pointer (and the
// thread). Every 10 s, and when the window closes, work/profile.txt gets a
// histogram of program-relative addresses; tools/profile.py (or addr2line -f)
// turns them into function names.
#ifndef _WIN32  // (Linux-only developer tool; Windows gets the empty version below)
#include "profiler.h"

#include <signal.h>
#include <sys/time.h>
#include <ucontext.h>
#include <unistd.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <time.h>
#include <map>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace vc3::gpu { extern std::atomic<bool> g_fast_stop; }

namespace vc3::profiler {
namespace {

constexpr size_t kRing = 1 << 20;
uintptr_t g_pc[kRing];
std::atomic<size_t> g_head{0};
std::atomic<bool> g_on{false};
uintptr_t g_base = 0;  // load address of the executable
long g_from = -1, g_to = -1;
long g_after_stop = 0;  // "stop:N": the N vblanks after VC3_FAST_STOP_FRAME's stop

void on_sigprof(int, siginfo_t*, void* uc) {
    if (!g_on.load(std::memory_order_relaxed)) return;
    const auto* ctx = static_cast<const ucontext_t*>(uc);
    const size_t i = g_head.fetch_add(1, std::memory_order_relaxed);
    if (i < kRing) g_pc[i] = uintptr_t(ctx->uc_mcontext.gregs[REG_RIP]);
}

// VC3_PROFILE_THREAD=gpu,guest1 (names: gpu, guestN = Nth guest thread; guest1 = the game loop): those threads sampled every ms of wall time with a short stack (blocked time counts too).
constexpr size_t kGpuRing = 1 << 20, kDepth = 12;
uintptr_t g_gst[kGpuRing][kDepth];
std::atomic<size_t> g_ghead{0};

void on_gpu_sample(int, siginfo_t*, void* uc) {
    if (!g_on.load(std::memory_order_relaxed)) return;
    const size_t i = g_ghead.fetch_add(1, std::memory_order_relaxed);
    if (i >= kGpuRing) return;
    void* b[kDepth + 2];
    const int n = backtrace(b, kDepth + 2);
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    g_gst[i][0] = uintptr_t(gettid()) | (uintptr_t(ts.tv_sec * 1000 + ts.tv_nsec / 1000000) << 32);
    g_gst[i][1] = uintptr_t(static_cast<const ucontext_t*>(uc)->uc_mcontext.gregs[REG_RIP]);
    for (size_t k = 2; k < kDepth; ++k) g_gst[i][k] = int(k + 1) < n ? uintptr_t(b[k + 1]) : 0;
}

void dump_gpu();

uintptr_t exe_base() {
    // First mapping of our own executable in /proc/self/maps.
    char exe[4096];
    const ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n <= 0) return 0;
    exe[n] = 0;
    std::FILE* f = std::fopen("/proc/self/maps", "r");
    if (!f) return 0;
    char line[8192];
    uintptr_t base = 0;
    while (std::fgets(line, sizeof line, f))
        if (std::strstr(line, exe)) {
            base = std::strtoull(line, nullptr, 16);
            break;
        }
    std::fclose(f);
    return base;
}

}  // namespace

void init() {
    const char* spec = std::getenv("VC3_PROFILE");
    if (!spec) return;
    if (!std::strncmp(spec, "stop:", 5)) {
        g_after_stop = std::atol(spec + 5);
        g_from = 1L << 62;
        g_to = g_from + 1;
    } else if (std::strchr(spec, ':')) {
        g_from = std::atol(spec);
        g_to = std::atol(std::strchr(spec, ':') + 1);
    } else {
        g_from = 0;
        g_to = -1;
    }
    g_base = exe_base();
    struct sigaction sa{};
    sa.sa_sigaction = on_sigprof;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGPROF, &sa, nullptr);
    itimerval t{};
    t.it_interval.tv_usec = 1000;
    t.it_value.tv_usec = 1000;
    setitimer(ITIMER_PROF, &t, nullptr);
    std::fprintf(stderr, "[profile] sampling vblanks %ld..%ld, exe base %#lx\n", g_from, g_to, (unsigned long)g_base);
}

void dump() {
    if (g_from < 0) return;
    const size_t n = std::min(g_head.load(), kRing);
    std::unordered_map<uintptr_t, size_t> hist;
    for (size_t i = 0; i < n; ++i) ++hist[g_pc[i] - g_base];
    std::vector<std::pair<uintptr_t, size_t>> v(hist.begin(), hist.end());
    std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second > b.second; });
    std::filesystem::create_directories("work");
    std::FILE* f = std::fopen("work/profile.txt", "w");
    if (!f) return;
    std::fprintf(f, "# %zu samples (1 ms CPU each); offset count\n", n);
    for (auto& [pc, c] : v) std::fprintf(f, "%#lx %zu\n", (unsigned long)pc, c);
    std::fclose(f);
    dump_gpu();
}

void thread_start(const char* name) {
    const char* want = std::getenv("VC3_PROFILE_THREAD");
    if (g_from < 0 || !want || !std::strstr(want, name)) return;
    void* warm[4];
    backtrace(warm, 4);  // (loads the unwinder outside the signal handler)
    struct sigaction sa{};
    sa.sa_sigaction = on_gpu_sample;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&sa.sa_mask);
    static bool installed = false;
    if (!installed) installed = true, sigaction(SIGRTMIN + 3, &sa, nullptr);
    sigevent ev{};
    ev.sigev_notify = SIGEV_THREAD_ID;
    ev.sigev_signo = SIGRTMIN + 3;
    ev._sigev_un._tid = gettid();
    timer_t t;
    if (timer_create(CLOCK_MONOTONIC, &ev, &t) != 0) return;
    itimerspec its{};
    its.it_interval.tv_nsec = its.it_value.tv_nsec = 1000000;
    timer_settime(t, 0, &its, nullptr);
    std::fprintf(stderr, "[profile] sampling the %s thread %d by wall clock\n", name, int(gettid()));
}

namespace {
void dump_gpu() {
    const size_t n = std::min(g_ghead.load(), kGpuRing);
    if (!n) return;
    std::map<uintptr_t, std::string> names;
    auto name = [&](uintptr_t a) -> std::string {
        if (!a) return "-";
        auto it = names.find(a);
        if (it != names.end()) return it->second;
        Dl_info di{};
        char buf[512];
        if (a >= g_base && dladdr(reinterpret_cast<void*>(a), &di) && di.dli_fbase == reinterpret_cast<void*>(g_base))
            std::snprintf(buf, sizeof buf, "exe+%#lx", (unsigned long)(a - g_base));
        else if (dladdr(reinterpret_cast<void*>(a), &di) && di.dli_fname) {
            const char* f = std::strrchr(di.dli_fname, '/');
            std::snprintf(buf, sizeof buf, "%s:%s", f ? f + 1 : di.dli_fname, di.dli_sname ? di.dli_sname : "?");
        } else
            std::snprintf(buf, sizeof buf, "%#lx", (unsigned long)a);
        return names[a] = buf;
    };
    // The raw samples in time order too: ms tid frames...
    if (std::FILE* raw = std::fopen("work/profile_raw.txt", "w")) {
        for (size_t i = 0; i < n; ++i) {
            std::fprintf(raw, "%lu %lu", (unsigned long)(g_gst[i][0] >> 32), (unsigned long)(g_gst[i][0] & 0xFFFFFFFF));
            for (size_t d = 1; d < kDepth; ++d) std::fprintf(raw, " %s", name(g_gst[i][d]).c_str());
            std::fprintf(raw, "\n");
        }
        std::fclose(raw);
    }
    std::map<std::string, size_t> hist;
    for (size_t i = 0; i < n; ++i) {
        std::string k;
        k = "tid" + std::to_string(g_gst[i][0] & 0xFFFFFFFF) + " ";
        for (size_t d = 1; d < kDepth; ++d) k += name(g_gst[i][d]) + " ";
        ++hist[k];
    }
    std::vector<std::pair<std::string, size_t>> v(hist.begin(), hist.end());
    std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second > b.second; });
    std::FILE* f = std::fopen("work/profile_thread.txt", "w");
    if (!f) return;
    std::fprintf(f, "# %zu thread samples (1 ms wall each); count leaf callers...\n", n);
    for (auto& [k, c] : v) std::fprintf(f, "%zu %s\n", c, k.c_str());
    std::fclose(f);
}
}  // namespace

void vblank(long frame) {
    if (g_from < 0) return;
    if (g_after_stop > 0 && gpu::g_fast_stop.load(std::memory_order_relaxed)) {
        g_from = frame;
        g_to = frame + g_after_stop;
        g_after_stop = 0;
        std::fprintf(stderr, "[profile] sampling vblanks %ld..%ld\n", g_from, g_to);
    }
    const bool on = frame >= g_from && (g_to < 0 || frame < g_to);
    if (on != g_on.load(std::memory_order_relaxed)) {
        g_on.store(on, std::memory_order_relaxed);
        if (!on) {
            dump();
            std::fprintf(stderr, "[profile] wrote work/profile.txt (%zu samples)\n", std::min(g_head.load(), kRing));
        }
    } else if (on && frame % 600 == 0) {
        dump();
    }
}

}  // namespace vc3::profiler

#else
#include "profiler.h"
namespace vc3::profiler {
void init() {}
void vblank(long) {}
void dump() {}
void thread_start(const char*) {}
}  // namespace vc3::profiler
#endif
