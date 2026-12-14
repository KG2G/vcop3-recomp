#include "gpu/timed_device.h"

#include <atomic>
#include <chrono>
#include <cstdio>

namespace vc3::gpu::dev {
namespace {

enum Cat { kDraw, kUpload, kCopy, kRead, kWait, kTarget, kClear, kProgram, kStream, kFlush, kTexture, kCount };
const char* const kNames[kCount] = {"draws",  "uploads", "copies",   "readbacks", "GPU waits", "target switches",
                                    "clears", "shaders", "streaming", "submits",  "textures made"};
std::atomic<unsigned long long> g_ns[kCount], g_n[kCount];
std::atomic<unsigned long long> g_write_ns{0}, g_write_bytes{0}, g_write_ns_all{0}, g_write_bytes_all{0};
std::atomic<unsigned long long> g_exec_ns{0}, g_exec_max_ns{0}, g_exec_n{0};

struct Timer {
    Cat cat;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    explicit Timer(Cat c) : cat(c) {}
    ~Timer() {
        g_ns[cat].fetch_add(u64(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()),
                            std::memory_order_relaxed);
        g_n[cat].fetch_add(1, std::memory_order_relaxed);
    }
};

class TimedDevice final : public Device {
public:
    explicit TimedDevice(Device* d) : d_(d) {}
    const char* name() const override { return d_->name(); }
    bool supports_bc() const override { return d_->supports_bc(); }
    bool depth_clamp() const override { return d_->depth_clamp(); }
    Tex create_texture(int w, int h, int levels, Fmt fmt, bool cube) override {
        Timer t(kTexture);
        return d_->create_texture(w, h, levels, fmt, cube);
    }
    void destroy_texture(Tex x) override {
        Timer t(kTexture);
        d_->destroy_texture(x);
    }
    void upload(Tex x, int level, int face, int px, int py, int w, int h, const void* data, size_t bytes) override {
        Timer t(kUpload);
        d_->upload(x, level, face, px, py, w, h, data, bytes);
    }
    void copy(Tex s, Tex dst, int w, int h) override {
        Timer t(kCopy);
        d_->copy(s, dst, w, h);
    }
    void copy_region(Tex s, Tex dst, int x, int y, int w, int h) override {
        Timer t(kCopy);
        d_->copy_region(s, dst, x, y, w, h);
    }
    void blit(Tex s, int sx0, int sy0, int sx1, int sy1, Tex dst, int dx0, int dy0, int dx1, int dy1, bool linear) override {
        Timer t(kCopy);
        d_->blit(s, sx0, sy0, sx1, sy1, dst, dx0, dy0, dx1, dy1, linear);
    }
    void read(Tex x, int w, int h, void* dst) override {
        Timer t(kRead);
        d_->read(x, w, h, dst);
    }
    u32 read_start(Tex x, int w, int h) override {
        Timer t(kRead);
        return d_->read_start(x, w, h);
    }
    const void* read_poll(u32 id, bool wait) override {
        Timer t(kRead);
        return d_->read_poll(id, wait);
    }
    void read_release(u32 id) override { d_->read_release(id); }
    void set_target(Tex color, Tex depth, int w, int h) override {
        Timer t(kTarget);
        d_->set_target(color, depth, w, h);
    }
    void clear(int x, int y, int w, int h, bool color, u8 mask, const float rgba[4], bool depth, float z, bool stencil, u8 s) override {
        Timer t(kClear);
        d_->clear(x, y, w, h, color, mask, rgba, depth, z, stencil, s);
    }
    Program program(const std::string& vs, const std::string& fs) override {
        Timer t(kProgram);
        return d_->program(vs, fs);
    }
    u8* stream(size_t bytes, size_t align, Slice& out) override {
        Timer t(kStream);
        return d_->stream(bytes, align, out);
    }
    size_t ubo_align() const override { return d_->ubo_align(); }
    bool draw(const DrawCall& dc) override {
        Timer t(kDraw);
        return d_->draw(dc);
    }
    bool query_result(u32 id, u64& samples) override { return d_->query_result(id, samples); }
    void query_forget_below(u32 id) override { d_->query_forget_below(id); }
    Sync fence() override { return d_->fence(); }
    bool wait(Sync s, u64 timeout_ns) override {
        Timer t(kWait);
        return d_->wait(s, timeout_ns);
    }
    void gpu_wait(Sync s) override { d_->gpu_wait(s); }
    void release(Sync s) override { d_->release(s); }
    void flush() override {
        Timer t(kFlush);
        d_->flush();
    }

private:
    Device* d_;
};

}  // namespace

Device* timed(Device* inner) { return inner ? new TimedDevice(inner) : nullptr; }
void note_gpu_exec(u64 ns) {
    g_exec_ns.fetch_add(ns, std::memory_order_relaxed);
    g_exec_n.fetch_add(1, std::memory_order_relaxed);
    if (ns > g_exec_max_ns.load(std::memory_order_relaxed)) g_exec_max_ns.store(ns, std::memory_order_relaxed);
}
void note_stream_write(u64 ns, size_t bytes) {
    g_write_ns.fetch_add(ns, std::memory_order_relaxed);
    g_write_bytes.fetch_add(bytes, std::memory_order_relaxed);
    g_write_ns_all.fetch_add(ns, std::memory_order_relaxed);
    g_write_bytes_all.fetch_add(bytes, std::memory_order_relaxed);
}
void stream_write_totals(u64& ns, u64& bytes) {
    ns = g_write_ns_all.load(std::memory_order_relaxed);
    bytes = g_write_bytes_all.load(std::memory_order_relaxed);
}

std::string take_timing_report(double frames, double* total_ms) {
    if (frames < 1) frames = 1;
    std::string r;
    double total = 0;
    for (int c = 0; c < kCount; ++c) {
        const unsigned long long ns = g_ns[c].exchange(0), n = g_n[c].exchange(0);
        if (!n) continue;
        total += double(ns) / 1e6 / frames;
        char b[96];
        std::snprintf(b, sizeof b, "%s%s %.2f ms (%.0f)", r.empty() ? "" : ", ", kNames[c], double(ns) / 1e6 / frames,
                      double(n) / frames);
        r += b;
    }
    {
        const unsigned long long ns = g_write_ns.exchange(0), bytes = g_write_bytes.exchange(0);
        if (bytes) {
            char b[96];
            std::snprintf(b, sizeof b, "%sstream writes %.2f ms (%.0f KB)", r.empty() ? "" : ", ", double(ns) / 1e6 / frames,
                          double(bytes) / 1024.0 / frames);
            r += b;  // (part of the backend's own work, not of the API total)
        }
    }
    {
        const unsigned long long ns = g_exec_ns.exchange(0), n = g_exec_n.exchange(0), mx = g_exec_max_ns.exchange(0);
        if (n) {
            char b[128];
            std::snprintf(b, sizeof b, "; GPU rendering %.2f ms per frame (longest submission %.2f ms)", double(ns) / 1e6 / frames,
                          double(mx) / 1e6);
            r += b;
        }
    }
    if (total_ms) *total_ms = total;
    return r;
}

}  // namespace vc3::gpu::dev
