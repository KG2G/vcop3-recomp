// Where the GPU thread's time goes, per kind of device call (for the log's minute line): a Device that
// times every call and forwards it to the real one (OpenGL or Vulkan). What isn't in any of these is the
// backend's own work (the game's commands decoded, textures converted, state compared).
#pragma once

#include <chrono>
#include <string>

#include "gpu/device.h"

namespace vc3::gpu::dev {

Device* timed(Device* inner);
// The backend's copies into streamed memory (vertices, indices, uniforms): reported as "stream writes".
void note_stream_write(u64 ns, size_t bytes);
// Running totals of the same since start (never reset): for the GL device's choice of upload method.
void stream_write_totals(u64& ns, u64& bytes);
// GPU execution time of one submission (Vulkan timestamps): reported as "GPU rendering".
void note_gpu_exec(u64 ns);
struct StreamWriteTimer {
    size_t bytes;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    explicit StreamWriteTimer(size_t b) : bytes(b) {}
    ~StreamWriteTimer() {
        note_stream_write(u64(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()), bytes);
    }
};
// "draws 4.1 ms (1203), uploads 0.3 ms (12), ..." per guest frame on average since the last call; resets.
std::string take_timing_report(double frames, double* total_ms = nullptr);  // (total: all categories, ms per frame)

}  // namespace vc3::gpu::dev
