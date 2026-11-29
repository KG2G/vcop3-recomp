// Where the GPU thread's time goes, per kind of device call (for the log's minute line): a Device that
// times every call and forwards it to the real one (OpenGL or Vulkan). What isn't in any of these is the
// backend's own work (the game's commands decoded, textures converted, state compared).
#pragma once

#include <string>

#include "gpu/device.h"

namespace vc3::gpu::dev {

Device* timed(Device* inner);
// "draws 4.1 ms (1203), uploads 0.3 ms (12), ..." per guest frame on average since the last call; resets.
std::string take_timing_report(double frames, double* total_ms = nullptr);  // (total: all categories, ms per frame)

}  // namespace vc3::gpu::dev
