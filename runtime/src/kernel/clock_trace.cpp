// VC3_TRACE_CLOCKS=1 (testing): counts of guest clock reads by clock and caller, printed every 5 s as
// reads per 60 Hz frame -- to tell whether the game's own code samples a clock each frame (time-based motion).
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <utility>

namespace vc3::kernel::ke {

void note_clock_read(const char* which, uint32_t caller) {
    static const bool on = std::getenv("VC3_TRACE_CLOCKS") != nullptr;
    if (!on) return;
    static std::mutex m;
    static std::map<std::pair<std::string, uint32_t>, uint64_t> counts;
    static auto t0 = std::chrono::steady_clock::now();
    std::lock_guard lk(m);
    ++counts[{which, caller}];
    const auto now = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(now - t0).count();
    if (secs < 5.0) return;
    std::fprintf(stderr, "[clocks] last %.0f s, reads per frame:", secs);
    for (const auto& [k, n] : counts)
        if (double(n) / (secs * 60.0) >= 0.05) std::fprintf(stderr, " %s from %08x: %.2f;", k.first.c_str(), k.second, double(n) / (secs * 60.0));
    std::fprintf(stderr, "\n");
    counts.clear();
    t0 = now;
}

}  // namespace vc3::kernel::ke
