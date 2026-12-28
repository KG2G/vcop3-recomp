// Translated subtitles: the game's subtitles are pictures (media/capdat_e.bin, capdat_j.bin; one per line ID such
// as N010_000). With a translation file for the chosen language, the renderer leaves the subtitle picture out and
// the translated line is drawn in its place with the menus' font, over the game (the pause menu's way: ImGui
// triangles in window pixels). The game itself runs unchanged (its memory too: netplay games stay alike).
//
// Translation files: translations/<language code>.txt in the data folder (next to work/), lines "ID = text"
// (\n: a new line; # comments; an empty text keeps the game's picture). The fan translations are kept in their own
// repository (vcop3-recomp-translations); nothing of the game's text is in this one.
#pragma once
#include <SDL3/SDL.h>

#include <cstdint>
#include <memory>
#include <string>

#include "gpu/device.h"

namespace vc3 { struct Cpu; }

namespace vc3::subtitles {

// Translation packs (the launcher): translations/<code>.txt downloaded from the translations repository into the
// install folder. Languages with one: de fr es it ko ru zh (Japanese plays the game's own Japanese version).
bool pack_exists(const std::string& code);
bool pack_installed(const std::string& code);
void start_pack_download(const std::string& code);  // (background)
int pack_state();  // 0 idle, 1 downloading, 2 done, 3 failed
void remove_pack(const std::string& code);
// Is a newer version of an installed pack in the repository? (background: downloads it to compare; Update then puts it
// in place). 0 not checked, 1 checking, 2 up to date, 3 update available, 4 check failed.
void start_pack_check(const std::string& code);
int pack_check_state(const std::string& code);
void apply_pack_update(const std::string& code);  // (after 3: the downloaded version in place of the installed one)
// At start (after the settings and the launcher): reads the translation file for the game-text language
// (VC3_GAME_TEXT=<code> or "off"; otherwise the menu language).
void load();
// (testing) VC3_PATCH_TEST=<folder>: repaints the decoded pictures saved there and exits (see subtitles.cpp).
void self_test();
// (game thread) The game's subtitle draw (fn_000261a0, hooks.cpp), each frame a subtitle is up.
void guest_draw(Cpu& c);
// (game thread) The game's text print (fn_000b4e30, right after formatting into its buffer: hooks.cpp): phrases with a
// translation (HOLD YOUR FIRE, PRESS START TO SKIP) are swapped for font cells patch() paints the translation into.
void guest_print(Cpu& c);
void guest_print_done();  // (its letters drawn: the letter spacing a translated phrase set aside, back)
// (renderer) True if a texture at this RAM address is the subtitle picture to leave out.
bool hide_texture(uint32_t base);
// (renderer) Words in the game's pictures (RELOAD, ...): true if this texture (content hash) gets repainted...
bool patches(uint64_t hash);
// ...by this, as it's loaded: px = its level 0 as 0xAARRGGBB, rows as in memory.
void patch(uint64_t hash, uint32_t w, uint32_t h, uint32_t* px);
// (window loop) Lays out the current translated line.
void frame(SDL_Window* win);
// The line to draw over the game (nullptr when none): triangles in window pixels.
std::shared_ptr<const gpu::dev::UiDraw> ui();

}  // namespace vc3::subtitles
