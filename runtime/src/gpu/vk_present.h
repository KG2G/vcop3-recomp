// Vulkan window presentation (window thread): the counterpart of the GL path in nv2a.cpp.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "gpu/device.h"

struct SDL_Window;

namespace vc3::gpu::vkp {

bool init(SDL_Window* window);  // vk::init(window) first; false: use OpenGL instead
bool active();
// When the latest picture reached the screen (steady clock, ns) and a running count; false without present-wait.
bool shown_clock(long long& ns, unsigned long long& count);
// When pictures reached the screen, since the last call (VK_KHR_present_wait; false where unsupported):
// pictures shown, gaps over 25 ms (an older picture stayed up: a hitch), pairs within 8 ms (one barely seen).
bool take_display_stats(unsigned long long& shown, unsigned long long& late, unsigned long long& close, double& worst_ms);
// Running totals since start (never reset): pictures shown; one-refresh hitches (a gap of 25-42 ms); two within
// 8 ms (one barely seen); long gaps (42-250 ms: a load or a slow frame, nothing a timer could fix); fast (9-15.2 ms:
// closer than a 60 Hz refresh -- only a variable-refresh display, G-Sync / FreeSync, shows pictures like that).
struct DisplayTotals { unsigned long long shown = 0, hitch = 0, close = 0, long_gap = 0, fast = 0; };
bool display_totals(DisplayTotals& t);
// VC3_TRACE_SCREEN=1: every picture's timeline to vc3.screen.csv (when its guest vblank ticked, when it was
// presented, when it reached the screen; the compositor's latest refresh time and count at the present).
// Called just before present() with what the present belongs to (steady-clock ns; 0 where unknown).
bool screen_trace_on();
void note_screen_meta(long long tick_ns, long long vblank_ns, unsigned long long refresh_count);
// Blocking (vsync) presents or not (newest picture wins).
void set_vsync(bool block);
// The next present shows device texture `t` (w x h), copied once `ready` (a device Sync)
// is reached. Returns the Sync marking the end of that copy (the slot may be reused).
dev::Sync take_texture(dev::Tex t, int w, int h, dev::Sync ready);
// ...or guest RAM pixels (BGRA, w x h).
void take_ram(const void* bgra, int w, int h);
// Draws the current picture into the window rectangle (pixels) and presents.
// The next present goes to the queue no sooner than this (steady clock ns; 0 = at once). present_ready_ns(): when the
// last present was ready to go (before that wait), for learning the due time (nv2a.cpp present()).
void set_present_not_before(long long ns);
long long present_ready_ns();
void present(float x, float y, float pw, float ph, const std::vector<dev::OverlayRect>& overlay = {},
             const std::vector<dev::OverlayImage>& images = {}, const dev::UiDraw* ui = nullptr);
// The next present also saves the window to `path` (PPM; the F9 capture).
void request_shot(const std::string& path);
// The current picture (BGRA rows) for screenshots.
bool read_picture(std::vector<uint8_t>& bgra, int& w, int& h);
// A fresh window surface and swapchain, as at startup (nothing carried over from the old ones).
void reset_surface();
void shutdown();

}  // namespace vc3::gpu::vkp
