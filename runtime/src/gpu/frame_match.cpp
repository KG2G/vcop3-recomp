#include "gpu/frame_match.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <mutex>

#include "game_state.h"
#include "log.h"

namespace vc3::gpu::match {
namespace {
constexpr int kW = 64, kH = 48;
struct Ref {
    std::string name;
    std::vector<float> px;  // normalised: mean 0, length 1
    double best = -1.0;
    uint64_t best_vblank = 0;
    std::string best_where;
    double logged = -1.0;
};
std::mutex g_m;
std::vector<Ref> g_refs;
std::atomic<bool> g_active{false};
std::atomic<int> g_score{0};

void normalise(std::vector<float>& v) {
    double mean = 0;
    for (float f : v) mean += f;
    mean /= double(v.size());
    double len = 0;
    for (float& f : v) f = float(f - mean), len += double(f) * f;
    len = std::sqrt(len);
    if (len > 1e-6)
        for (float& f : v) f = float(f / len);
}

std::string where() {
    long state = 0, stage = 0, section = 0, frame = 0;
    game::value("state", state);
    game::value("stage", stage);
    game::value("section", section);
    game::value("frame", frame);
    char b[128];
    std::snprintf(b, sizeof b, "%s, stage %ld frame %ld, section %ld", game::state_name(int(state)).c_str(), stage, frame, section);
    return b;
}
}  // namespace

bool load(const std::vector<std::string>& files) {
    std::vector<Ref> refs;
    bool ok = true;
    for (const std::string& f : files) {
        std::ifstream in(f, std::ios::binary);
        std::string magic;
        int w = 0, h = 0, maxv = 0;
        in >> magic >> w >> h >> maxv;
        in.get();
        if (!in || magic != "P5" || w != kW || h != kH || maxv != 255) {
            std::fprintf(stderr, "[match] can't use %s (a 64x48 PGM from tools/findframe.py)\n", f.c_str());
            ok = false;
            continue;
        }
        std::vector<unsigned char> raw(size_t(kW) * kH);
        in.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size()));
        Ref r;
        r.name = f.substr(f.find_last_of("/\\") + 1);
        r.px.assign(raw.begin(), raw.end());
        normalise(r.px);
        refs.push_back(std::move(r));
    }
    std::lock_guard lk(g_m);
    g_refs = std::move(refs);
    g_active = !g_refs.empty();
    g_score = 0;
    std::fprintf(stderr, "[match] %zu picture(s) to find\n", g_refs.size());
    return ok;
}

bool active() { return g_active.load(std::memory_order_relaxed); }
int score() { return g_score.load(std::memory_order_relaxed); }

void feed(const uint8_t* rgba, int w, int h, uint64_t vblank) {
    if (!active() || w <= 0 || h <= 0) return;
    // As tools/findframe.py: black bars cut off the edges, then the 4:3 middle, area-averaged to 64x48 grey.
    // (Worked on a copy at up to ~4 pixels per fingerprint pixel: every pixel isn't needed at high resolutions.)
    const int step = std::max(1, std::min(w / (kW * 4), h / (kH * 4)));
    const int gw = w / step, gh = h / step;
    std::vector<float> grey(size_t(gw) * gh), bright(size_t(gw) * gh);
    for (int y = 0; y < gh; ++y)
        for (int x = 0; x < gw; ++x) {
            const uint8_t* p = rgba + (size_t(y * step) * size_t(w) + size_t(x * step)) * 4;
            grey[size_t(y) * gw + x] = 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
            bright[size_t(y) * gw + x] = (p[0] + p[1] + p[2]) / 3.0f;
        }
    int top = 0, bottom = gh - 1, left = 0, right = gw - 1;
    auto row_lit = [&](int y) { for (int x = 0; x < gw; ++x) if (bright[size_t(y) * gw + x] > 24) return true; return false; };
    auto col_lit = [&](int x) { for (int y = 0; y < gh; ++y) if (bright[size_t(y) * gw + x] > 24) return true; return false; };
    while (top < bottom && !row_lit(top)) ++top;
    while (bottom > top && !row_lit(bottom)) --bottom;
    while (left < right && !col_lit(left)) ++left;
    while (right > left && !col_lit(right)) --right;
    if (bottom - top < 7 || right - left < 7) top = 0, bottom = gh - 1, left = 0, right = gw - 1;
    int cw = right - left + 1, ch = bottom - top + 1, x0 = left, y0 = top;
    if (cw * 3 > ch * 4) x0 += (cw - ch * 4 / 3) / 2, cw = ch * 4 / 3;
    else if (cw * 3 < ch * 4) y0 += (ch - cw * 3 / 4) / 2, ch = cw * 3 / 4;
    std::vector<float> v(size_t(kW) * kH, 0.0f);
    std::vector<int> n(v.size(), 0);
    for (int y = 0; y < ch; ++y)
        for (int x = 0; x < cw; ++x) {
            const size_t i = size_t(y * kH / ch) * kW + size_t(x * kW / cw);
            v[i] += grey[size_t(y0 + y) * gw + size_t(x0 + x)];
            ++n[i];
        }
    for (size_t i = 0; i < v.size(); ++i) v[i] = n[i] ? v[i] / float(n[i]) : 0.0f;
    normalise(v);
    std::lock_guard lk(g_m);
    double best_now = 0;
    for (Ref& r : g_refs) {
        double c = 0;
        for (size_t i = 0; i < v.size(); ++i) c += double(v[i]) * r.px[i];
        best_now = std::max(best_now, c);
        if (c > r.best) {
            r.best = c, r.best_vblank = vblank, r.best_where = where();
            if (c >= 0.5 && c - r.logged >= 0.02) {  // (each clear step up)
                r.logged = c;
                std::fprintf(stderr, "[match] %.1f s vblank %llu: %s %.0f%% (%s)\n", log::uptime(), (unsigned long long)vblank,
                             r.name.c_str(), c * 100.0, r.best_where.c_str());
            }
        }
    }
    g_score = int(std::lround(std::max(0.0, best_now) * 100.0));
}

void report() {
    std::lock_guard lk(g_m);
    for (const Ref& r : g_refs)
        std::fprintf(stderr, "[match] best for %s: %.0f%% at vblank %llu (%s)\n", r.name.c_str(), std::max(0.0, r.best) * 100.0,
                     (unsigned long long)r.best_vblank, r.best_where.c_str());
}

}  // namespace vc3::gpu::match
