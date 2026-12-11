// The pause menu (Resume / Options / Exit to desktop): opened by the pause key or button (setting
// "pause"; Esc and the gamepad's guide button by default). Laid out with Dear ImGui; its triangles
// are drawn over the frozen game by the renderer on the GPU (OpenGL and Vulkan alike). Options change live and are saved to settings.ini.
#pragma once
#include <SDL3/SDL.h>

#include "gpu/device.h"

namespace vc3::pause_menu {

// Window events: true if the menu took it (opening or closing it, or input for it while open).
bool handle_event(SDL_Window* win, const SDL_Event& e);
// Once per window-loop pass: lays out and draws the menu while paused.
void frame(SDL_Window* win);
void netplay_tick();  // (each window-loop pass) netplay: the menu follows the other player's
// The menu to draw over the game (nullptr when not shown): triangles in window pixels, drawn by the renderer on the GPU.
std::shared_ptr<const vc3::gpu::dev::UiDraw> ui();
// "Exit to desktop" was chosen.
bool exit_requested();
bool launcher_requested();  // "Exit to launcher": close the game and start the launcher
// Changes are saved to settings.ini (not for runs without settings, e.g. --no-settings).
void set_saving(bool on);
// (testing) Open the menu (on its options page) / close it, as the pause key would.
void test_open(bool open, bool options = false);

}  // namespace vc3::pause_menu
