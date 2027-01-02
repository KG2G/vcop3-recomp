#include "gpu/grade.h"
#include "pause_menu.h"
#include "netplay.h"
#include "gpu/crosshair_image.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "audio/apu.h"
#include "gpu/gl_backend.h"
#include "gpu/nv2a.h"
#include "imgui.h"
#include "imgui_internal.h"  // (NavMoveRequestTryWrapping)
#include "io/input.h"
#include "platform.h"
#include "io/jvs.h"
#include "i18n.h"
#include "pause.h"
#include "settings.h"

namespace vc3::pause_menu {

namespace {

ImGuiContext* g_ctx = nullptr;
int g_w = 0, g_h = 0, g_x = 0, g_y = 0;  // the panel: size and place in the window (pixels)
float g_scale = 0;
// Main: Resume, Options, Exit. Options: the categories (as the launcher's tabs). Category: one category's settings.
enum class Page { kMain, kOptions, kCategory } g_page = Page::kMain;
int g_cat = 0;              // the category shown (kCategory)
bool g_focus_cat = false;   // back on Options: the cursor to the category just left
bool g_focus_first = false, g_exit = false, g_to_launcher = false, g_saving = true;
// What the renderer draws (ui()): the newest picture's triangles, and the textures they use (by our own id).
std::mutex g_ui_m;
std::shared_ptr<const gpu::dev::UiDraw> g_ui;  // (g_ui_m) null: nothing to show
uint64_t g_ui_version = 0;
int g_ui_h = 0;  // the shown picture's panel height
int g_ui_ww = 0, g_ui_wh = 0;  // and the window's size it was made for
std::map<int, std::shared_ptr<const gpu::dev::UiTexture>> g_textures;
int g_next_tex = 1;
void publish(std::shared_ptr<const gpu::dev::UiDraw> d) {
    std::lock_guard lk(g_ui_m);
    g_ui = std::move(d);
}
Uint64 g_last_ns = 0;
float g_content_h[3] = {0, 0, 0};  // each page's height as last laid out (the panel fits it): main, category, options
int g_page_frames = 0;  // frames drawn since the page (or the menu) opened
// Options: the keyboard / gamepad focus is on Back (last frame): Down from there scrolls the list to its top.
bool g_back_focused = false;
ImGuiID g_first_row_id = 0;  // the Options list's first row (Up there goes round to Back)
std::string g_last_row_key;  // the Options list's last row (Up on Back goes round to it)
bool g_focus_last_row = false;
// The left stick as the D-pad (up, down, left, right): which way each holds.
const ImGuiKey kDirKeys[4] = {ImGuiKey_GamepadDpadUp, ImGuiKey_GamepadDpadDown, ImGuiKey_GamepadDpadLeft, ImGuiKey_GamepadDpadRight};
// Up / down / left / right from the arrow keys, the D-pad and the left stick: one held state per direction, so a press
// that comes from two at once (Steam's desktop layout on the Steam Deck sends arrow keys for the D-pad, while the
// game reads the D-pad too) moves one row, not two.
bool g_stick_dir[4] = {}, g_dpad_dir[4] = {}, g_arrow_dir[4] = {};
void feed_dir(ImGuiIO& io, int d) { io.AddKeyEvent(kDirKeys[d], g_stick_dir[d] || g_dpad_dir[d] || g_arrow_dir[d]); }
int arrow_dir(SDL_Keycode k) {
    return k == SDLK_UP ? 0 : k == SDLK_DOWN ? 1 : k == SDLK_LEFT ? 2 : k == SDLK_RIGHT ? 3 : -1;
}
float g_list_h = 0;  // the Options rows' own height (unclipped); they scroll when the window is too small for them

// The live settings (key, as in settings.cpp), by category -- the launcher's tabs.
struct Category {
    const char* title;
    std::vector<const char*> keys;
};
const Category kCategories[] = {
    {"Graphics", {"movie_wide", "wide_hud", "haze", "arcade_timing"}},
    {"Display", {"fullscreen", "gamma", "contrast", "brightness", "vsync", "crosshair", "crosshair_style", "crosshair_size", "crosshair_color_p1", "crosshair_color_p2"}},
    {"Sound", {"volume", "music_volume", "sfx_volume"}},
    {"Controls", {"offscreen_reload", "pad_join", "p1_aim", "p1_pad", "p1_pad_mode", "p1_pad_sensitivity", "p1_pad_deadzone", "p1_pad_curve", "p1_gyro",
                  "p1_gyro_sensitivity", "p1_mouse_sensitivity", "p1_rumble", "p1_adaptive_triggers", "p2_aim", "p2_pad", "p2_pad_mode",
                  "p2_pad_sensitivity", "p2_pad_deadzone", "p2_pad_curve", "p2_gyro", "p2_gyro_sensitivity",
                  "p2_mouse_sensitivity", "p2_rumble", "p2_adaptive_triggers"}},
};

void destroy() {
    if (g_ctx) {
        ImGuiContext* prev = ImGui::GetCurrentContext();
        ImGui::SetCurrentContext(g_ctx);
        for (ImTextureData* t : ImGui::GetPlatformIO().Textures)  // (ours: dropped with the context)
            if (t->Status != ImTextureStatus_Destroyed) t->SetTexID(ImTextureID_Invalid), t->SetStatus(ImTextureStatus_Destroyed);
        ImGui::DestroyContext(g_ctx);
        ImGui::SetCurrentContext(prev == g_ctx ? nullptr : prev);
        g_ctx = nullptr;
    }
    g_textures.clear();
    publish(nullptr);
}

void style(float scale) {  // the launcher's look
    ImGuiStyle& s = ImGui::GetStyle();
    ImGui::StyleColorsDark();
    s.WindowRounding = 0;  // (square, the look it always had)
    s.FrameRounding = 6;
    s.GrabRounding = 6;
    s.FramePadding = ImVec2(12, 8);
    s.ItemSpacing = ImVec2(12, 10);
    s.WindowPadding = ImVec2(28, 24);
    s.WindowBorderSize = 2;
    ImVec4* c = s.Colors;
    c[ImGuiCol_WindowBg] = ImVec4(0.06f, 0.07f, 0.10f, 1.0f);
    c[ImGuiCol_PopupBg] = ImVec4(0.08f, 0.09f, 0.13f, 1.0f);
    c[ImGuiCol_Border] = ImVec4(0.75f, 0.10f, 0.12f, 1.0f);
    c[ImGuiCol_FrameBg] = ImVec4(0.13f, 0.15f, 0.21f, 1.0f);
    c[ImGuiCol_FrameBgHovered] = ImVec4(0.19f, 0.22f, 0.31f, 1.0f);
    c[ImGuiCol_Header] = ImVec4(0.75f, 0.10f, 0.12f, 0.55f);
    c[ImGuiCol_HeaderHovered] = ImVec4(0.85f, 0.15f, 0.17f, 0.75f);
    c[ImGuiCol_Button] = ImVec4(0.16f, 0.19f, 0.27f, 1.0f);
    c[ImGuiCol_ButtonHovered] = ImVec4(0.24f, 0.28f, 0.40f, 1.0f);
    c[ImGuiCol_NavCursor] = ImVec4(1.0f, 0.75f, 0.20f, 1.0f);
    s.ScaleAllSizes(scale);
}

void ensure(int w, int h, float scale) {
    if (g_ctx && w == g_w && h == g_h && scale == g_scale) return;
    if (std::getenv("VC3_TRACE_MENU")) std::fprintf(stderr, "[menu] new context %dx%d (was %dx%d)\n", w, h, g_w, g_h);
    destroy();
    g_ctx = ImGui::CreateContext();
    ImGui::SetCurrentContext(g_ctx);
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad;
    io.KeyRepeatDelay = 0.45f;  // (as the launcher: a slightly long press moved two rows)
    io.KeyRepeatRate = 0.07f;
    io.BackendFlags |= ImGuiBackendFlags_HasGamepad;
    // Drawn by the game's renderer on the GPU (see frame()): its textures handed over by us, big meshes in parts.
    io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures | ImGuiBackendFlags_RendererHasVtxOffset;
    io.BackendRendererName = "vc3";
    io.ConfigInputTrickleEventQueue = false;  // a click arriving with a mouse move counts at once, not a frame later
    io.FontGlobalScale = 1.25f * scale;
    style(scale);
    g_w = w;
    g_h = h;
    g_scale = scale;
    g_focus_first = true;
}

int g_np_by = -1;  // (netplay) who opened the menu: 0 = Player 1, 1 = Player 2
void open(bool from_peer = false) {  // (from_peer: the other player's synced pause opened it)
    g_np_by = !netplay::in_game() ? -1 : from_peer ? 1 - netplay::my_player() : netplay::my_player();
    netplay::set_pause_from_peer(from_peer);  // (before pause::set: the game thread reads both)
    pause::set(true);
    g_page = Page::kMain;
    g_focus_first = true;
    // (Directions let go of while the menu was closed never reached it: none held.)
    for (int d = 0; d < 4; ++d) g_stick_dir[d] = g_dpad_dir[d] = g_arrow_dir[d] = false;
    if (g_ctx) {
        ImGuiContext* prev = ImGui::GetCurrentContext();
        ImGui::SetCurrentContext(g_ctx);
        ImGui::GetIO().ClearInputKeys();
        ImGui::SetCurrentContext(prev);
    }
    SDL_ShowCursor();
}
void close() {
    pause::set(false);
    io::input::release_held();
    publish(nullptr);
    SDL_HideCursor();
}
// Back: from Options to the menu, from the menu to the game.
void back() {
    if (g_page == Page::kCategory) {
        g_page = Page::kOptions;
        g_focus_cat = true;
        g_back_focused = false;
    } else if (g_page == Page::kOptions) {
        g_page = Page::kMain;
        g_focus_first = true;
    } else {
        close();
    }
}

void apply(const char* key, const std::string& v) {
    if (!std::strcmp(key, "volume")) audio::apu::set_volume(float(std::atof(v.c_str())));
    else if (!std::strcmp(key, "music_volume")) audio::apu::set_music_volume(float(std::atof(v.c_str())));
    else if (!std::strcmp(key, "sfx_volume")) audio::apu::set_sfx_volume(float(std::atof(v.c_str())));
    else if (!std::strcmp(key, "fullscreen")) {
        if ((v == "1") != gpu::fullscreen_on()) gpu::toggle_fullscreen();
    } else if (!std::strcmp(key, "vsync")) gpu::set_vsync(v != "0");
    else if (!std::strcmp(key, "crosshair_style"))
        gpu::crosshair::set_style(settings::get("crosshair_style"));
    else if (!std::strcmp(key, "crosshair") || !std::strcmp(key, "crosshair_size"))
        gpu::set_crosshair(settings::get("crosshair").c_str(), float(std::atof(settings::get("crosshair_size").c_str())));
    else if (!std::strcmp(key, "crosshair_color_p1")) gpu::set_crosshair_color(0, v);
    else if (!std::strcmp(key, "crosshair_color_p2")) gpu::set_crosshair_color(1, v);
    else if (!std::strcmp(key, "wide_hud")) gpu::pgraph::glb::set_wide_hud(v != "0");
    else if (!std::strcmp(key, "movie_wide")) gpu::pgraph::glb::set_movie_wide(v.c_str());
    else if (!std::strcmp(key, "haze")) gpu::pgraph::glb::set_haze(v == "1");
    else if (!std::strcmp(key, "arcade_timing")) platform::set_env("VC3_ARCADE_TIMING", v.c_str());  // (read per frame: hooks.cpp)
    else if (!std::strcmp(key, "gamma") || !std::strcmp(key, "contrast") || !std::strcmp(key, "brightness"))
        gpu::grade::set(float(std::atof(settings::get("brightness").c_str())), float(std::atof(settings::get("contrast").c_str())),
                        float(std::atof(settings::get("gamma").c_str())));
}

const settings::Option* find_option(const char* key) {
    for (const auto& o : settings::options())
        if (!std::strcmp(o.key, key)) return &o;
    return nullptr;
}

ImGuiKey nav_key(SDL_Keycode k) {
    switch (k) {
        case SDLK_UP: return ImGuiKey_UpArrow;
        case SDLK_DOWN: return ImGuiKey_DownArrow;
        case SDLK_LEFT: return ImGuiKey_LeftArrow;
        case SDLK_RIGHT: return ImGuiKey_RightArrow;
        case SDLK_RETURN: return ImGuiKey_Enter;
        case SDLK_KP_ENTER: return ImGuiKey_KeypadEnter;
        case SDLK_SPACE: return ImGuiKey_Space;
        case SDLK_TAB: return ImGuiKey_Tab;
        default: return ImGuiKey_None;
    }
}
ImGuiKey pad_key(Uint8 b) {
    switch (b) {
        case SDL_GAMEPAD_BUTTON_DPAD_UP: return ImGuiKey_GamepadDpadUp;
        case SDL_GAMEPAD_BUTTON_DPAD_DOWN: return ImGuiKey_GamepadDpadDown;
        case SDL_GAMEPAD_BUTTON_DPAD_LEFT: return ImGuiKey_GamepadDpadLeft;
        case SDL_GAMEPAD_BUTTON_DPAD_RIGHT: return ImGuiKey_GamepadDpadRight;
        case SDL_GAMEPAD_BUTTON_SOUTH: return ImGuiKey_GamepadFaceDown;   // A: select
        case SDL_GAMEPAD_BUTTON_EAST: return ImGuiKey_GamepadFaceRight;   // B: back
        default: return ImGuiKey_None;
    }
}

}  // namespace

// Netplay (synced pause, the lobby's default): the pause menu is open on both PCs together -- one player opening it opens it for the other, one
// resuming closes it for both (the games stay frozen while either has it open).
void netplay_tick() {
    if (!netplay::in_game() || !netplay::synced_pause()) return;  // (not synced: each player's menu is their own)
    static bool peer_was = false;
    const bool peer = netplay::peer_pause_wanted();
    if (peer && !peer_was && !pause::menu_open()) open(true);
    else if (!peer && peer_was && pause::menu_open()) close();
    peer_was = peer;
}

void set_saving(bool on) { g_saving = on; }
void test_open(bool want, bool options) {
    if (want && !pause::menu_open()) open();
    if (want && options) {
        // VC3_TEST_PAUSE_PAGE=options: the categories; a category's name (e.g. controls): that category.
        g_page = Page::kOptions;
        const char* pg = std::getenv("VC3_TEST_PAUSE_PAGE");
        for (int c = 0; pg && c < int(std::size(kCategories)); ++c)
            if (!SDL_strcasecmp(pg, kCategories[c].title)) g_page = Page::kCategory, g_cat = c;
    }
    if (!want && pause::menu_open()) close();
}
bool exit_requested() { return g_exit; }
bool launcher_requested() { return g_to_launcher; }
std::shared_ptr<const gpu::dev::UiDraw> ui() {
    if (!pause::menu_open()) return nullptr;
    std::lock_guard lk(g_ui_m);
    return g_ui;
}

bool handle_event(SDL_Window* win, const SDL_Event& e) {
    const bool toggle = io::input::is_pause_event(e);
    if (!pause::menu_open()) {
        if (toggle) open();
        return toggle;
    }
    // While paused: quitting, window events and the fullscreen keys still work as usual.
    if (e.type == SDL_EVENT_QUIT || (e.type >= SDL_EVENT_WINDOW_FIRST && e.type <= SDL_EVENT_WINDOW_LAST)) return false;
    if (e.type == SDL_EVENT_KEY_DOWN && (e.key.key == SDLK_F11 || e.key.key == SDLK_F9 || (e.key.key == SDLK_RETURN && (e.key.mod & SDL_KMOD_ALT))))
        return false;  // (F9: a capture of the menu too)
    if (toggle) {
        back();
        return true;
    }
    if (!g_ctx) return true;
    ImGuiContext* prev = ImGui::GetCurrentContext();
    ImGui::SetCurrentContext(g_ctx);
    ImGuiIO& io = ImGui::GetIO();
    const float d = SDL_GetWindowPixelDensity(win);
    switch (e.type) {
        case SDL_EVENT_MOUSE_MOTION:
            io.AddMousePosEvent(e.motion.x * d - float(g_x), e.motion.y * d - float(g_y));
            break;
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
        case SDL_EVENT_MOUSE_BUTTON_UP:
            io.AddMousePosEvent(e.button.x * d - float(g_x), e.button.y * d - float(g_y));
            if (e.button.button == SDL_BUTTON_LEFT) io.AddMouseButtonEvent(0, e.type == SDL_EVENT_MOUSE_BUTTON_DOWN);
            if (e.button.button == SDL_BUTTON_RIGHT && e.type == SDL_EVENT_MOUSE_BUTTON_DOWN &&
                !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId))
                back();  // right click (reload): back, like the gamepad's B
            break;
        case SDL_EVENT_MOUSE_WHEEL: io.AddMouseWheelEvent(e.wheel.x, e.wheel.y); break;
        case SDL_EVENT_KEY_DOWN:
        case SDL_EVENT_KEY_UP:
            if (const int d = arrow_dir(e.key.key); d >= 0) {
                if (!e.key.repeat) g_arrow_dir[d] = e.type == SDL_EVENT_KEY_DOWN, feed_dir(io, d);  // (ImGui repeats)
            } else if (const ImGuiKey k = nav_key(e.key.key); k != ImGuiKey_None) {
                io.AddKeyEvent(k, e.type == SDL_EVENT_KEY_DOWN);
            }
            break;
        case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
        case SDL_EVENT_GAMEPAD_BUTTON_UP: {
            const bool down = e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN;
            // B or Back (Select / View): out of Options, and from the menu back to the game.
            if (down && (e.gbutton.button == SDL_GAMEPAD_BUTTON_EAST || e.gbutton.button == SDL_GAMEPAD_BUTTON_BACK) &&
                !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId)) {
                back();
                break;
            }
            if (const ImGuiKey k = pad_key(e.gbutton.button); k != ImGuiKey_None) {
                bool dir = false;
                for (int d = 0; d < 4; d++)
                    if (kDirKeys[d] == k) g_dpad_dir[d] = down, feed_dir(io, d), dir = true;
                if (!dir) io.AddKeyEvent(k, down);
            }
            break;
        }
        case SDL_EVENT_GAMEPAD_AXIS_MOTION: {
            // The left stick works exactly like the D-pad: one step per push, the D-pad's key repeat while held.
            // (Fed as ImGui's analog stick it also scrolled the list by its own -- with a stick resting slightly off
            // centre, by itself -- and its steps fought the wraps at the list's ends.) Hysteresis: on past half
            // way, off again below a third, so a stick held near the threshold doesn't step twice.
            const float v = float(e.gaxis.value) / 32767.0f;
            auto stick = [&](int neg, int pos) {
                for (const int d : {neg, pos}) {
                    const float along = d == neg ? -v : v;
                    const bool on = g_stick_dir[d] ? along > 0.33f : along > 0.5f;
                    if (on != g_stick_dir[d]) g_stick_dir[d] = on, feed_dir(io, d);
                }
            };
            if (e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFTY) stick(0, 1);
            else if (e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFTX) stick(2, 3);
            break;
        }
        default: break;
    }
    ImGui::SetCurrentContext(prev);
    return true;
}

void frame(SDL_Window* win) {
    if (!pause::menu_open()) return;
    int ww = 0, wh = 0;
    SDL_GetWindowSizeInPixels(win, &ww, &wh);
    if (ww <= 0 || wh <= 0) return;
    const float scale = std::clamp(float(wh) / 720.0f, 0.8f, 3.0f);
    const int page = g_page == Page::kMain ? 0 : g_page == Page::kCategory ? 1 : 2;
    static int last_page = -1;
    static unsigned last_open = ~0u;
    const int page_key = page * 16 + (page == 1 ? g_cat : 0);
    if (page_key != last_page || pause::resumes() != last_open) g_page_frames = 0;  // a page / the menu opened
    last_page = page_key;
    last_open = pause::resumes();
    ++g_page_frames;
    const float want_h = g_content_h[page] > 0 ? g_content_h[page] : (page == 1 ? 560.0f : 330.0f) * scale;
    const int pw = std::min(ww - 8, int(560 * scale)), ph = std::min(wh - 8, int(want_h + 0.5f));
    ensure(pw, ph, scale);
    if (!g_ctx) return;
    g_x = (ww - pw) / 2;
    g_y = (wh - ph) / 2;
    ImGuiContext* prev = ImGui::GetCurrentContext();
    ImGui::SetCurrentContext(g_ctx);
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(float(pw), float(ph));
    const Uint64 now = SDL_GetTicksNS();
    io.DeltaTime = g_last_ns ? std::clamp(float(now - g_last_ns) / 1e9f, 0.001f, 0.1f) : 1.0f / 60.0f;
    g_last_ns = now;
    i18n::prepare_font();
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(io.DisplaySize);
    ImGui::Begin("pause", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings);
    ImGui::SetWindowFontScale(1.6f);
    std::string title = tr(g_page == Page::kMain ? "PAUSED" : "OPTIONS");
    if (g_page == Page::kCategory) {
        title = tr(kCategories[g_cat].title);
        if (i18n::language() != i18n::Lang::kJa && i18n::language() != i18n::Lang::kKo)  // (ASCII upper case; other letters stay)
            for (char& ch : title) ch = char(std::toupper(static_cast<unsigned char>(ch)));
        if (i18n::language() == i18n::Lang::kRu)  // (Cyrillic upper case: U+0430-044F -> U+0410-042F, U+0451 -> U+0401)
            for (size_t k = 0; k + 1 < title.size(); ++k) {
                unsigned char& a = reinterpret_cast<unsigned char&>(title[k]);
                unsigned char& b = reinterpret_cast<unsigned char&>(title[k + 1]);
                if (a == 0xD0 && b >= 0xB0 && b <= 0xBF) b -= 0x20, ++k;
                else if (a == 0xD1 && b >= 0x80 && b <= 0x8F) a = 0xD0, b += 0x20, ++k;
                else if (a == 0xD1 && b == 0x91) a = 0xD0, b = 0x81, ++k;
            }
    }
    ImGui::TextColored(ImVec4(0.95f, 0.25f, 0.25f, 1.0f), "%s", title.c_str());
    if (netplay::in_game() && netplay::synced_pause()) {  // (netplay) who paused: both PCs agree once the games are frozen
        const int s = netplay::sync_paused_by(), by = s >= 0 ? s : g_np_by;
        if (by >= 0) {
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(0.95f, 0.25f, 0.25f, 1.0f), tr("by %s"), netplay::player_label(by).c_str());
        }
    }
    ImGui::SetWindowFontScale(1.0f);
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();
    const float bw = ImGui::GetContentRegionAvail().x;
    float hidden_h = 0;  // Options rows the scroll area doesn't show
    const float list_before = g_list_h;  // (the rows' height this frame was laid out with)
    if (g_page == Page::kMain) {
        if (g_focus_first) ImGui::SetKeyboardFocusHere(), ImGui::SetNavCursorVisible(true), g_focus_first = false;
        if (ImGui::Button(tr("Resume"), ImVec2(bw, 0))) close();
        if (ImGui::Button(tr("Options"), ImVec2(bw, 0))) {
            g_page = Page::kOptions;
            g_focus_first = true;
        }
        ImGui::Spacing();
        if (ImGui::Button(tr("Exit to launcher"), ImVec2(bw, 0))) g_to_launcher = true;
        if (ImGui::Button(tr("Exit to desktop"), ImVec2(bw, 0))) g_exit = true;
    } else if (g_page == Page::kOptions) {
        if (g_focus_first) ImGui::SetKeyboardFocusHere(), ImGui::SetNavCursorVisible(true), g_focus_first = false;
        for (int c = 0; c < int(std::size(kCategories)); ++c) {
            if (g_focus_cat && c == g_cat) ImGui::SetKeyboardFocusHere(), ImGui::SetNavCursorVisible(true), g_focus_cat = false;
            if (ImGui::Button((std::string(tr(kCategories[c].title)) + "##cat" + std::to_string(c)).c_str(), ImVec2(bw, 0))) {
                g_page = Page::kCategory;
                g_cat = c;
                g_focus_first = true;
                g_list_h = 0;  // (another category: its rows' height is measured again)
            }
        }
        // Launcher at start: right here (no page of its own).
        ImGui::Spacing();
        if (const settings::Option* o = find_option("skip_launcher")) {
            const std::string cur = settings::get(o->key);
            const char* cur_label = cur.c_str();
            for (const auto& c : o->choices)
                if (cur == c.value) cur_label = tr(c.label);
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(tr(o->label));
            ImGui::SameLine(bw * 0.48f);
            ImGui::SetNextItemWidth(-1);
            if (ImGui::BeginCombo("##skip_launcher", cur_label)) {
                for (const auto& c : o->choices) {
                    const bool sel = cur == c.value;
                    if (ImGui::Selectable(tr(c.label), sel) && !sel) {
                        settings::set(o->key, c.value);
                        if (g_saving) settings::save();
                    }
                    if (sel) ImGui::SetItemDefaultFocus();
                }
                ImGui::EndCombo();
            }
        }
        ImGui::Spacing();
        if (ImGui::Button(tr("Back"), ImVec2(bw, 0))) back();
    } else {
        const float label_w = bw * 0.48f;
        bool first = g_focus_first;
        g_focus_first = false;
        // The rows scroll in their own area (with a scroll bar) when the window can't show them all; Back stays below.
        const ImGuiStyle& st = ImGui::GetStyle();
        const float back_h = ImGui::GetFrameHeight() + st.ItemSpacing.y * 2;
        const float room = ImGui::GetContentRegionAvail().y - back_h;
        const float list_h = std::max(ImGui::GetFrameHeight(), g_list_h > 0 ? std::min(g_list_h, room) : room);
        const float list_y = ImGui::GetCursorPosY();
        // A scroll bar only when the rows don't fit, decided here from their measured height (ImGui's own appeared a
        // frame late and narrowed the rows: the contents jumped). Until they're measured, laid out with one. (Stable:
        // rows with the bar are never shorter than without it, so the choice doesn't flip back and forth.)
        const bool bar = g_list_h <= 0 || g_list_h > room + 0.5f;
        ImGui::BeginChild("##options", ImVec2(0, list_h), ImGuiChildFlags_NavFlattened,
                          bar ? ImGuiWindowFlags_AlwaysVerticalScrollbar : ImGuiWindowFlags_NoScrollbar);
        const float row_w = ImGui::GetContentRegionAvail().x;
        if (std::getenv("VC3_TEST_PAUSE_SCROLL") && g_page_frames > 3) ImGui::SetScrollY(ImGui::GetScrollMaxY());  // (testing: scrolled down)
        // Down on Back: round to the top (the list from its top, so the wrap lands on the first row, not the first
        // one showing). Arriving on Back leaves the list where it is.
        if (g_back_focused && (ImGui::IsKeyPressed(ImGuiKey_DownArrow) || ImGui::IsKeyPressed(ImGuiKey_GamepadDpadDown)))
            ImGui::SetScrollY(0);
        // Up on Back: the row above Back is the list's last one (scrolled to), not the lowest one showing.
        if (g_back_focused && !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId) &&
            (ImGui::IsKeyPressed(ImGuiKey_UpArrow) || ImGui::IsKeyPressed(ImGuiKey_GamepadDpadUp)))
            g_focus_last_row = true;
        const bool focus_last = g_focus_last_row && !g_back_focused;  // (the frame after: ImGui's own move is done)
        if (focus_last) g_focus_last_row = false;
        bool first_row = true;
        std::string last_row;
        int heading = -1;  // (the player whose heading was drawn last)
        for (const char* key : kCategories[g_cat].keys) {
            const settings::Option* o = find_option(key);
            if (!o || settings::crosshair_row_hidden(key)) continue;  // (as in the launcher)
            // A player's stick settings: only while they aim with a gamepad stick (the aim speed also for keys).
            std::string label = tr(o->label);
            // A player's aiming device and gamepad (changed live: io::input::set_aim); the gamepad not for None.
            const bool dev_row = (!std::strncmp(key, "p1_", 3) || !std::strncmp(key, "p2_", 3)) &&
                                 (!std::strcmp(key + 2, "_aim") || !std::strcmp(key + 2, "_pad"));
            if (dev_row && key[3] == 'p' && settings::get((std::string(key, 3) + "aim").c_str()) == "none") continue;
            const bool feel = std::strstr(key, "_rumble") || std::strstr(key, "_adaptive_triggers");  // (the gamepad: always)
            if (feel && std::strstr(key, "_adaptive_triggers") && io::input::pad_not_dualsense(key[1] - '1')) continue;
            if (feel && settings::get((std::string(key, 3) + "pad").c_str()) == "0") continue;  // (no gamepad)
            if (feel && settings::get((std::string(key, 3) + "aim").c_str()) == "none") continue;  // (the player is off)
            if (feel && key[1] == '2' && settings::players_share_pad()) continue;  // (player 1's settings for that gamepad)
            if (feel || dev_row) {
            } else if (!std::strncmp(key, "p1_", 3) || !std::strncmp(key, "p2_", 3)) {
                const std::string aim = settings::get((std::string(key, 3) + "aim").c_str());
                const bool stick = aim == "pad" || aim == "pad_left";
                if (std::strstr(key, "_mouse_sensitivity")) {
                    if (aim != "mouse" && aim.rfind("raw:", 0) != 0) continue;  // (a mouse: the system one or a separate one)
                } else if (!stick && !(aim == "keys" && std::strstr(key, "_pad_sensitivity"))) continue;
                else if (std::strstr(key, "_gyro_sensitivity") && settings::get((std::string(key, 3) + "gyro").c_str()) != "1") continue;
                else if (std::strstr(key, "_gyro") && io::input::pad_lacks_gyro(key[1] - '1')) continue;
                else if (stick && !std::strstr(key, "_pad_mode") &&
                         settings::get((std::string(key, 3) + "pad_mode").c_str()).rfind("absolute", 0) == 0) continue;  // (no speed etc.)
            }
            // Each player's rows under a heading in their crosshair colour.
            if (const int pl = !std::strncmp(key, "p1_", 3) ? 0 : !std::strncmp(key, "p2_", 3) ? 1 : -1; pl >= 0 && pl != heading) {
                heading = pl;
                const unsigned rgb = unsigned(std::strtoul(settings::get(pl ? "crosshair_color_p2" : "crosshair_color_p1").c_str(), nullptr, 16));
                ImGui::Spacing();
                ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(float((rgb >> 16) & 255) / 255.0f, float((rgb >> 8) & 255) / 255.0f,
                                                            float(rgb & 255) / 255.0f, 1.0f));
                ImGui::SeparatorText(tr(pl ? "Player 2" : "Player 1"));
                ImGui::PopStyleColor();
            }
            std::string cur = settings::get(key);
            if (!std::strcmp(key, "fullscreen")) cur = gpu::fullscreen_on() ? "1" : "0";  // (F11 may have switched)
            std::vector<std::pair<std::string, std::string>> choices;  // value, label
            for (const auto& c : o->choices) choices.emplace_back(c.value, tr(c.label));
            if (dev_row && key[3] == 'a') {
                // The simple devices; a separate mouse / light gun / Wiimote / joystick only the one the player started with.
                label = tr("Aiming device");
                choices = {{"mouse", tr("System mouse")}, {"pad_left", tr("Gamepad (left stick)")}, {"pad", tr("Gamepad (right stick)")},
                           {"keys", tr("Keyboard / buttons")}};
                const std::string start = io::input::start_aim(key[1] - '1');
                if (start.rfind("raw:", 0) == 0) choices.emplace_back(start, start.substr(4));
                else if (start.rfind("joy:", 0) == 0) choices.emplace_back(start, start.substr(4) + tr(" (joystick)"));
                choices.emplace_back("none", tr("None (player off)"));
            } else if (dev_row) {
                label = tr("Gamepad");
                for (int n = 1; n <= 5; ++n) {
                    const int slot = n % 5;
                    const std::string name = io::input::gamepad_name(slot);
                    choices.emplace_back(std::to_string(slot), slot == 0 ? std::string(tr("None"))
                                                                         : tr("Gamepad ") + std::to_string(slot) +
                                                                               (name.empty() ? std::string(tr(" (not connected)")) : " - " + name));
                }
            }
            std::string cur_label = cur;
            for (const auto& c : choices)
                if (cur == c.first) cur_label = c.second;
            const bool locked = settings::overridden(key);
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(label.c_str());
            ImGui::SameLine(std::min(label_w, row_w * 0.48f));
            ImGui::SetNextItemWidth(-1);
            ImGui::BeginDisabled(locked);
            if (first) ImGui::SetKeyboardFocusHere(), ImGui::SetNavCursorVisible(true), first = false;  // (keys work at once)
            if (first_row) g_first_row_id = ImGui::GetID((std::string("##") + key).c_str()), first_row = false;
            if (focus_last && g_last_row_key == key) ImGui::SetKeyboardFocusHere();
            last_row = key;
            if (ImGui::BeginCombo((std::string("##") + key).c_str(), cur_label.c_str())) {
                for (const auto& c : choices) {
                    const bool sel = cur == c.first;
                    if (ImGui::Selectable(c.second.c_str(), sel) && !sel) {
                        settings::set(key, c.first);
                        if (g_saving) settings::save();
                        apply(key, c.first);
                        if (dev_row) {
                            const std::string pre(key, 3);
                            io::input::set_aim(key[1] - '1', settings::get((pre + "aim").c_str()),
                                               std::atoi(settings::get((pre + "pad").c_str()).c_str()));
                        }
                    }
                    if (sel) ImGui::SetItemDefaultFocus();
                }
                ImGui::EndCombo();
            }
            ImGui::EndDisabled();
            if (dev_row && key[3] == 'p' && settings::players_share_pad()) {  // (both players on one gamepad)
                ImGui::PushTextWrapPos(0.0f);
                ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.3f, 1.0f), "%s",
                                   tr(key[1] == '1' ? "This gamepad is also selected for player 2."
                                                    : "This gamepad is also selected for player 1: player 1's rumble and adaptive trigger settings are used for it."));
                ImGui::PopTextWrapPos();
            }
        }
        // (all rows, whatever the area shows: the last row's bottom plus the area's padding below, as above them)
        // (GetCursorStartPos is the padding less the scroll: the scroll back in, else the rows "shrank" when scrolled)
        g_list_h = ImGui::GetCursorPosY() - st.ItemSpacing.y + ImGui::GetCursorStartPos().y + ImGui::GetScrollY();
        g_last_row_key = last_row;
        ImGui::EndChild();
        ImGui::Spacing();
        // Up on the first row: round to Back (the rows are in their own scroll area, where ImGui's wrap doesn't reach).
        if (GImGui->NavCursorVisible && GImGui->NavId == g_first_row_id && g_first_row_id &&
            !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId) &&
            (ImGui::IsKeyPressed(ImGuiKey_UpArrow) || ImGui::IsKeyPressed(ImGuiKey_GamepadDpadUp)))
            ImGui::SetKeyboardFocusHere();
        if (ImGui::Button(tr("Back"), ImVec2(bw, 0))) back();
        const bool on_back = ImGui::IsItemFocused() && GImGui->NavCursorVisible;  // (by keys / gamepad, not a click)
        g_back_focused = on_back;
        // The panel asks for room for every row; the window's height caps it (then the rows scroll).
        hidden_h = std::max(0.0f, g_list_h - list_h);
        (void)list_y;
    }
    // The page's height, for the panel's size from the next frame on. A frame drawn at another size isn't
    // shown (the panel jumped when a page opened: first a default size, then the fitted one).
    g_content_h[page] = ImGui::GetCursorPosY() - ImGui::GetStyle().ItemSpacing.y + ImGui::GetStyle().WindowPadding.y + hidden_h;
    // Options: also only once the rows' height is known and unchanged -- the first frame lays them out in whatever room
    // there is (any panel size looks "fitted" then), and showing it made the panel jump when the page opened.
    const bool list_known = page != 1 || (list_before > 0 && std::abs(g_list_h - list_before) < 0.5f);
    // (A page's first two frames aren't shown either: the keyboard / gamepad focus frame only appears on its third.)
    const bool fitted = g_page_frames >= 3 && list_known && (std::abs(int(g_content_h[page] + 0.5f) - ph) <= 1 || ph >= wh - 8);
    // Down past the last row goes round to the first, up from the first to the last (as in the launcher).
    ImGui::NavMoveRequestTryWrapping(ImGui::GetCurrentWindow(), ImGuiNavMoveFlags_LoopY);
    ImGui::End();
    if (std::getenv("VC3_TRACE_MENU")) {
        static bool last_popup = false;
        const bool popup = ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId);
        if (popup != last_popup || ImGui::IsKeyPressed(ImGuiKey_Space) || ImGui::IsKeyPressed(ImGuiKey_DownArrow) || ImGui::IsKeyPressed(ImGuiKey_UpArrow))
            std::fprintf(stderr, "[menu] frame %d: popup %d space %d down %d focus %08x\n", ImGui::GetFrameCount(), popup,
                         ImGui::IsKeyPressed(ImGuiKey_Space), ImGui::IsKeyPressed(ImGuiKey_DownArrow), unsigned(GImGui->NavId));
        last_popup = popup;
    }
    ImGui::Render();
    // Textures ImGui wants made, changed or dropped (the font atlas): copied for the renderer under our own ids.
    for (ImTextureData* t : ImGui::GetPlatformIO().Textures) {
        if (t->Status == ImTextureStatus_WantCreate || t->Status == ImTextureStatus_WantUpdates) {
            if (t->Status == ImTextureStatus_WantCreate) t->SetTexID(ImTextureID(g_next_tex++));
            auto tex = std::make_shared<gpu::dev::UiTexture>();
            tex->id = int(t->TexID);
            tex->w = t->Width;
            tex->h = t->Height;
            tex->px.resize(size_t(t->Width) * size_t(t->Height));
            const unsigned char* src = static_cast<const unsigned char*>(t->GetPixels());
            if (t->Format == ImTextureFormat_Alpha8)
                for (size_t i = 0; i < tex->px.size(); ++i) tex->px[i] = uint32_t(src[i]) << 24 | 0x00FFFFFFu;  // (white)
            else
                std::memcpy(tex->px.data(), src, tex->px.size() * 4);  // RGBA bytes
            static uint64_t tex_version = 0;
            tex->version = ++tex_version;
            g_textures[tex->id] = std::move(tex);
            t->SetStatus(ImTextureStatus_OK);
        } else if (t->Status == ImTextureStatus_WantDestroy && t->UnusedFrames > 0) {
            g_textures.erase(int(t->TexID));
            t->SetTexID(ImTextureID_Invalid);
            t->SetStatus(ImTextureStatus_Destroyed);
        }
    }
    // A new picture only when it changed (same triangles, place and textures: the renderer keeps showing the last).
    const ImDrawData* dd = ImGui::GetDrawData();
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    };
    const int geom[4] = {pw, ph, g_x, g_y};
    mix(geom, sizeof geom);
    for (const auto& [id, t] : g_textures) mix(&t->version, sizeof t->version);
    for (const ImDrawList* l : dd->CmdLists) {
        mix(l->VtxBuffer.Data, size_t(l->VtxBuffer.Size) * sizeof(ImDrawVert));
        mix(l->IdxBuffer.Data, size_t(l->IdxBuffer.Size) * sizeof(ImDrawIdx));
        for (const ImDrawCmd& c : l->CmdBuffer) {
            mix(&c.ClipRect, sizeof c.ClipRect);
            const ImTextureID id = c.GetTexID();
            mix(&id, sizeof id);
            const unsigned u[3] = {c.VtxOffset, c.IdxOffset, c.ElemCount};
            mix(u, sizeof u);
        }
    }
    static uint64_t shown_hash = 0;
    const bool showing = [] { std::lock_guard lk(g_ui_m); return g_ui != nullptr; }();
    ImGui::SetCurrentContext(prev);
    if (!fitted) {  // (the panel's size is still settling: keep showing the last picture -- the page before, when one
                    // opened (dropping it flickered) -- unless the window's size changed: it'd be in the wrong place)
        if (showing && (g_ui_ww != ww || g_ui_wh != wh)) publish(nullptr);
        return;
    }
    if (h == shown_hash && showing) return;
    const Uint64 t0 = SDL_GetTicksNS();
    auto d = std::make_shared<gpu::dev::UiDraw>();
    static_assert(sizeof(ImDrawVert) == sizeof(gpu::dev::UiVert) && sizeof(ImDrawIdx) == sizeof(uint16_t));
    for (const ImDrawList* l : dd->CmdLists) {
        const uint32_t vbase = uint32_t(d->vtx.size()), ibase = uint32_t(d->idx.size());
        d->vtx.resize(vbase + size_t(l->VtxBuffer.Size));
        std::memcpy(d->vtx.data() + vbase, l->VtxBuffer.Data, size_t(l->VtxBuffer.Size) * sizeof(ImDrawVert));
        for (size_t i = vbase; i < d->vtx.size(); ++i) d->vtx[i].x += float(g_x), d->vtx[i].y += float(g_y);  // (window pixels)
        d->idx.insert(d->idx.end(), l->IdxBuffer.Data, l->IdxBuffer.Data + l->IdxBuffer.Size);
        for (const ImDrawCmd& c : l->CmdBuffer) {
            if (c.UserCallback || !c.ElemCount) continue;
            gpu::dev::UiCmd uc{};
            uc.clip[0] = c.ClipRect.x + float(g_x), uc.clip[1] = c.ClipRect.y + float(g_y);
            uc.clip[2] = c.ClipRect.z + float(g_x), uc.clip[3] = c.ClipRect.w + float(g_y);
            uc.tex = int(c.GetTexID());
            uc.idx_off = ibase + c.IdxOffset;
            uc.idx_count = c.ElemCount;
            uc.vtx_off = vbase + c.VtxOffset;
            d->cmds.push_back(uc);
        }
    }
    for (const auto& [id, t] : g_textures) d->textures.push_back(t);
    d->version = ++g_ui_version;
    shown_hash = h;
    g_ui_h = ph;
    g_ui_ww = ww, g_ui_wh = wh;
    publish(std::move(d));
    if (std::getenv("VC3_TRACE_MENU"))
        std::fprintf(stderr, "[menu] picture %llu made in %.2f ms (%zu vertices)\n", (unsigned long long)g_ui_version,
                     double(SDL_GetTicksNS() - t0) / 1e6, size_t(dd->TotalVtxCount));
}

}  // namespace vc3::pause_menu
