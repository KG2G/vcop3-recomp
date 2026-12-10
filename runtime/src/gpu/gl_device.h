// OpenGL device: context set-up, plus the shader source store shared by both backends.
#pragma once
#include <vector>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <string>

namespace vc3::gpu::dev {

namespace gl {
// Windowed mode: the window's EGL display/config/context, set before create_context().
// The GPU thread's context then shares objects with the window's. (Windows: a hidden window
// and the WGL context already made for the GPU thread, sharing with the window's; config unused.)
void set_share(void* egl_display, void* egl_config, void* egl_context);
bool shared();
// Creates an EGL context current on the calling thread (shared with the window's if set).
bool create_context();
// BGRA pixel transfers (issue #29: on AMD's legacy Windows driver red and blue came out swapped). The first call
// (needs a current context) uploads and reads back a few known pixels, BGRA against RGBA; where the driver gets
// BGRA wrong, these convert on the CPU and use RGBA instead. VC3_GL_BGRA_SWAP=up,read forces it (testing).
// Upload BGRA8 pixels (rows of exactly w) into an RGBA8 texture; depth > 0: a 3D/cube/array sub-image at z.
void tex_sub_image_bgra(unsigned tex, int level, int x, int y, int z, int w, int h, int depth, const void* px);
// Read level 0 as BGRA8 into dst, or into the bound pixel-pack buffer at offset 0 when dst is null.
void get_tex_image_bgra(unsigned tex, int bytes, void* dst);
bool bgra_read_swapped();  // a pack-buffer read (dst null) then needs swap_rb on the CPU copy
void swap_rb(void* px, size_t bytes);
}  // namespace gl

// Every generated program's GLSL is kept (work/shadercache/v4/sources/, any driver and
// backend): on a new machine or after a driver update, startup compiles them all up
// front instead of hitching through each scene once.
namespace shader_store {
extern std::atomic<int> warm_done, warm_total;  // startup compilation progress
extern std::atomic<uint64_t> compile_ns, compile_n;  // compile time and count (VC3_TRACE_HITCH)
struct Timer {  // adds its lifetime to compile_ns
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    ~Timer();
};
void save(const std::string& vs, const std::string& fs);
// Calls fn for every stored program (and enables saving new ones).
void for_each(const std::function<void(const std::string& vs, const std::string& fs)>& fn);
void forget(const std::string& vs, const std::string& fs);  // no longer compiles
// Depth handled by the device's depth clamp (Device::depth_clamp): stored vertex shaders from
// builds that clamped per vertex are rewritten as the current build generates them (set by
// the device before for_each). migrated(): (old vs, new vs, fs) of those rewritten by for_each.
void set_linear_z(bool on);
const std::vector<std::array<std::string, 3>>& migrated();
bool disk();
void mark_used(const std::string& path);  // a driver cache in use now (kept by the startup clean-up)  // false with the shader cache off (VC3_SHADER_CACHE=0): no cache files read or written
bool write_file(const std::string& path, const void* a, size_t na, const void* b = nullptr, size_t nb = 0);
// Append a Vulkan pipeline recipe (pipe_recipe.h) to vk-recipes.bin unless it is there already.
void record_recipe(const void* recipe, size_t size);
}  // namespace shader_store

}  // namespace vc3::gpu::dev
