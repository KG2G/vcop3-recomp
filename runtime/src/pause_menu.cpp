#include "pause_menu.h"
#include "gpu/crosshair_image.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <map>
#include <vector>

#include "audio/apu.h"
#include "gpu/gl_backend.h"
#include "gpu/nv2a.h"
#include "imgui.h"
#include "imgui_internal.h"  // (NavMoveRequestTryWrapping)
#include "imgui_impl_sdlrenderer3.h"
#include "io/input.h"
#include "io/jvs.h"
#include "pause.h"
#include "settings.h"

namespace vc3::pause_menu {

namespace {

ImGuiContext* g_ctx = nullptr;
SDL_Surface* g_surf = nullptr;
SDL_Renderer* g_ren = nullptr;
int g_w = 0, g_h = 0, g_x = 0, g_y = 0;  // the panel: size and place in the window (pixels)
float g_scale = 0;
enum class Page { kMain, kOptions } g_page = Page::kMain;
bool g_focus_first = false, g_exit = false, g_to_launcher = false, g_saving = true;
std::vector<uint32_t> g_px;
uint64_t g_version = 0;
gpu::dev::OverlayImage g_img{};
bool g_has_img = false;
Uint64 g_last_ns = 0;
float g_content_h[2] = {0, 0};  // each page's height as last laid out (the panel fits it)
int g_page_frames = 0;  // frames drawn since the page (or the menu) opened
// Options: the keyboard / gamepad focus is on Back (last frame): Down from there scrolls the list to its top.
bool g_back_focused = false;
ImGuiID g_first_row_id = 0;  // the Options list's first row (Up there goes round to Back)
std::string g_last_row_key;  // the Options list's last row (Up on Back goes round to it)
bool g_focus_last_row = false;
// The left stick as the D-pad (up, down, left, right): which way each holds.
const ImGuiKey kDirKeys[4] = {ImGuiKey_GamepadDpadUp, ImGuiKey_GamepadDpadDown, ImGuiKey_GamepadDpadLeft, ImGuiKey_GamepadDpadRight};
bool g_stick_dir[4] = {}, g_dpad_dir[4] = {};
float g_list_h = 0;  // the Options rows' own height (unclipped); they scroll when the window is too small for them

// The live settings (key, as in settings.cpp).
const char* const kOptionKeys[] = {"volume", "music_volume", "sfx_volume", "fullscreen", "vsync", "crosshair", "crosshair_style", "crosshair_color_p1", "crosshair_color_p2", "crosshair_size", "wide_hud", "haze", "rumble", "adaptive_triggers",
                                    "p1_pad_mode", "p1_pad_sensitivity", "p1_pad_deadzone", "p1_pad_curve", "p1_gyro", "p1_gyro_sensitivity",
                                    "p2_pad_mode", "p2_pad_sensitivity", "p2_pad_deadzone", "p2_pad_curve", "p2_gyro", "p2_gyro_sensitivity",
                                    "p1_mouse_sensitivity", "p2_mouse_sensitivity", "skip_launcher"};

void destroy() {
    if (g_ctx) {
        ImGuiContext* prev = ImGui::GetCurrentContext();
        ImGui::SetCurrentContext(g_ctx);
        ImGui_ImplSDLRenderer3_Shutdown();
        ImGui::DestroyContext(g_ctx);
        ImGui::SetCurrentContext(prev == g_ctx ? nullptr : prev);
        g_ctx = nullptr;
    }
    if (g_ren) SDL_DestroyRenderer(g_ren);
    if (g_surf) SDL_DestroySurface(g_surf);
    g_ren = nullptr;
    g_surf = nullptr;
}

void style(float scale) {  // the launcher's look
    ImGuiStyle& s = ImGui::GetStyle();
    ImGui::StyleColorsDark();
    s.WindowRounding = 0;  // (square: the picture is drawn without blending, see crosshair_image.h)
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
    g_surf = SDL_CreateSurface(w, h, SDL_PIXELFORMAT_ARGB8888);
    g_ren = g_surf ? SDL_CreateSoftwareRenderer(g_surf) : nullptr;
    if (!g_ren) return;
    g_ctx = ImGui::CreateContext();
    ImGui::SetCurrentContext(g_ctx);
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad;
    io.BackendFlags |= ImGuiBackendFlags_HasGamepad;
    io.ConfigInputTrickleEventQueue = false;  // a click arriving with a mouse move counts at once, not a frame later
    io.FontGlobalScale = 1.25f * scale;
    style(scale);
    ImGui_ImplSDLRenderer3_Init(g_ren);
    g_w = w;
    g_h = h;
    g_scale = scale;
    g_focus_first = true;
}

void open() {
    pause::set(true);
    g_page = Page::kMain;
    g_focus_first = true;
    SDL_ShowCursor();
}
void close() {
    pause::set(false);
    io::input::release_held();
    g_has_img = false;
    SDL_HideCursor();
}
// Back: from Options to the menu, from the menu to the game.
void back() {
    if (g_page == Page::kOptions) {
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
        gpu::set_crosshair(settings::get("crosshair") != "off", float(std::atof(settings::get("crosshair_size").c_str())));
    else if (!std::strcmp(key, "crosshair_color_p1")) gpu::set_crosshair_color(0, v);
    else if (!std::strcmp(key, "crosshair_color_p2")) gpu::set_crosshair_color(1, v);
    else if (!std::strcmp(key, "wide_hud")) gpu::pgraph::glb::set_wide_hud(v != "0");
    else if (!std::strcmp(key, "haze")) gpu::pgraph::glb::set_haze(v == "1");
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

void set_saving(bool on) { g_saving = on; }
void test_open(bool want, bool options) {
    if (want && !pause::menu_open()) open();
    if (want && options) g_page = Page::kOptions;
    if (!want && pause::menu_open()) close();
}
bool exit_requested() { return g_exit; }
bool launcher_requested() { return g_to_launcher; }
const gpu::dev::OverlayImage* image() { return pause::menu_open() && g_has_img ? &g_img : nullptr; }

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
            if (const ImGuiKey k = nav_key(e.key.key); k != ImGuiKey_None) io.AddKeyEvent(k, e.type == SDL_EVENT_KEY_DOWN);
            break;
        case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
        case SDL_EVENT_GAMEPAD_BUTTON_UP: {
            const bool down = e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN;
            if (down && e.gbutton.button == SDL_GAMEPAD_BUTTON_EAST && !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId)) {
                back();
                break;
            }
            if (const ImGuiKey k = pad_key(e.gbutton.button); k != ImGuiKey_None) {
                bool held = down;
                for (int d = 0; d < 4; d++)
                    if (kDirKeys[d] == k) g_dpad_dir[d] = down, held = down || g_stick_dir[d];  // (with the stick)
                io.AddKeyEvent(k, held);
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
                    if (on != g_stick_dir[d]) g_stick_dir[d] = on, io.AddKeyEvent(kDirKeys[d], on || g_dpad_dir[d]);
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
    const int page = g_page == Page::kMain ? 0 : 1;
    static int last_page = -1;
    static unsigned last_open = ~0u;
    if (page != last_page || pause::resumes() != last_open) g_page_frames = 0;  // a page / the menu opened
    last_page = page;
    last_open = pause::resumes();
    ++g_page_frames;
    const float want_h = g_content_h[page] > 0 ? g_content_h[page] : (page ? 560.0f : 330.0f) * scale;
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
    ImGui_ImplSDLRenderer3_NewFrame();
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(io.DisplaySize);
    ImGui::Begin("pause", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings);
    ImGui::SetWindowFontScale(1.6f);
    ImGui::TextColored(ImVec4(0.95f, 0.25f, 0.25f, 1.0f), g_page == Page::kMain ? "PAUSED" : "OPTIONS");
    ImGui::SetWindowFontScale(1.0f);
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();
    const float bw = ImGui::GetContentRegionAvail().x;
    float hidden_h = 0;  // Options rows the scroll area doesn't show
    const float list_before = g_list_h;  // (the rows' height this frame was laid out with)
    if (g_page == Page::kMain) {
        if (g_focus_first) ImGui::SetKeyboardFocusHere(), ImGui::SetNavCursorVisible(true), g_focus_first = false;
        if (ImGui::Button("Resume", ImVec2(bw, 0))) close();
        if (ImGui::Button("Options", ImVec2(bw, 0))) {
            g_page = Page::kOptions;
            g_focus_first = true;
        }
        ImGui::Spacing();
        if (ImGui::Button("Exit to launcher", ImVec2(bw, 0))) g_to_launcher = true;
        if (ImGui::Button("Exit to desktop", ImVec2(bw, 0))) g_exit = true;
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
        // (The scroll bar is always there: one that appeared a frame late narrowed the rows -- the contents jumped.)
        ImGui::BeginChild("##options", ImVec2(0, list_h), ImGuiChildFlags_NavFlattened, ImGuiWindowFlags_AlwaysVerticalScrollbar);
        const float row_w = ImGui::GetContentRegionAvail().x;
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
        for (const char* key : kOptionKeys) {
            const settings::Option* o = find_option(key);
            if (!o || settings::crosshair_row_hidden(key)) continue;  // (as in the launcher)
            // A player's stick settings: only while they aim with a gamepad stick (the aim speed also for keys).
            std::string label = o->label;
            if (!std::strncmp(key, "p1_", 3) || !std::strncmp(key, "p2_", 3)) {
                const std::string aim = settings::get((std::string(key, 3) + "aim").c_str());
                const bool stick = aim == "pad" || aim == "pad_left";
                if (std::strstr(key, "_mouse_sensitivity")) {
                    if (aim != "mouse" && aim.rfind("raw:", 0) != 0) continue;  // (a mouse: the system one or a separate one)
                } else if (!stick && !(aim == "keys" && std::strstr(key, "_pad_sensitivity"))) continue;
                else if (std::strstr(key, "_gyro_sensitivity") && settings::get((std::string(key, 3) + "gyro").c_str()) != "1") continue;
                else if (std::strstr(key, "_gyro") && io::input::pad_lacks_gyro(key[1] - '1')) continue;
                else if (stick && !std::strstr(key, "_pad_mode") &&
                         settings::get((std::string(key, 3) + "pad_mode").c_str()).rfind("absolute", 0) == 0) continue;  // (no speed etc.)
                label = std::string(key[1] == '1' ? "P1 " : "P2 ") + label;
            }
            std::string cur = settings::get(key);
            if (!std::strcmp(key, "fullscreen")) cur = gpu::fullscreen_on() ? "1" : "0";  // (F11 may have switched)
            const char* cur_label = cur.c_str();
            for (const auto& c : o->choices)
                if (cur == c.value) cur_label = c.label;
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
            if (ImGui::BeginCombo((std::string("##") + key).c_str(), cur_label)) {
                for (const auto& c : o->choices) {
                    const bool sel = cur == c.value;
                    if (ImGui::Selectable(c.label, sel) && !sel) {
                        settings::set(key, c.value);
                        if (g_saving) settings::save();
                        apply(key, c.value);
                    }
                    if (sel) ImGui::SetItemDefaultFocus();
                }
                ImGui::EndCombo();
            }
            ImGui::EndDisabled();
        }
        // (all rows, whatever the area shows: the last row's bottom plus the area's padding below, as above them)
        g_list_h = ImGui::GetCursorPosY() - st.ItemSpacing.y + ImGui::GetCursorStartPos().y;
        g_last_row_key = last_row;
        ImGui::EndChild();
        ImGui::Spacing();
        // Up on the first row: round to Back (the rows are in their own scroll area, where ImGui's wrap doesn't reach).
        if (GImGui->NavCursorVisible && GImGui->NavId == g_first_row_id && g_first_row_id &&
            !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId) &&
            (ImGui::IsKeyPressed(ImGuiKey_UpArrow) || ImGui::IsKeyPressed(ImGuiKey_GamepadDpadUp)))
            ImGui::SetKeyboardFocusHere();
        if (ImGui::Button("Back", ImVec2(bw, 0))) back();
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
    const bool list_known = page == 0 || (list_before > 0 && std::abs(g_list_h - list_before) < 0.5f);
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
    // Drawing the panel is software rendering (~10+ ms for the Options page on a slower CPU), so it is redone only when
    // the picture changed: same draw lists, same place and size, no texture upload pending -> the shown one stays.
    // (Drawing every frame held the menu to ~20 frames a second there: it felt laggy.)
    const ImDrawData* dd = ImGui::GetDrawData();
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    };
    const int geom[4] = {pw, ph, g_x, g_y};
    mix(geom, sizeof geom);
    bool tex_busy = false;
    if (dd->Textures)
        for (const ImTextureData* t : *dd->Textures) tex_busy |= t->Status != ImTextureStatus_OK;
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
    const bool same = !tex_busy && h == shown_hash && g_has_img && g_img.w == pw && g_img.h == ph;
    if (!fitted || same || !pause::menu_open()) {
        if (tex_busy) ImGui_ImplSDLRenderer3_RenderDrawData(ImGui::GetDrawData(), g_ren);  // (uploads the textures)
        ImGui::SetCurrentContext(prev);
        if (!fitted) g_has_img = g_has_img && g_img.h == ph;  // nothing new to show yet (the next frame is fitted)
        return;
    }
    // Only the part that changed is drawn again when the geometry is the same as last time (a hover highlight, a value):
    // the triangles whose vertices differ give the area; everything is clipped to it. Moving the mouse over the list
    // then costs a strip of the panel instead of all of it (~13 ms in software).
    ImDrawData* ddw = ImGui::GetDrawData();
    // Each window's draw list (the panel, an open dropdown's popup) is compared with its own last version, matched by the
    // list (it stays the same object while its window exists): a dropdown that opens or closes then dirties only its
    // own area and the row it belongs to, not the whole panel.
    struct LastList { std::vector<ImDrawVert> vtx; std::vector<ImDrawIdx> idx; std::vector<ImDrawCmd> cmds; };
    static std::map<const ImDrawList*, LastList> last_lists;
    static int last_geom[4] = {0, 0, 0, 0};
    bool full = !g_has_img || tex_busy || std::memcmp(last_geom, geom, sizeof geom) != 0 || int(g_px.size()) != pw * ph;
    float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
    auto grow = [&](const ImVec2& v) { x0 = std::min(x0, v.x); y0 = std::min(y0, v.y); x1 = std::max(x1, v.x); y1 = std::max(y1, v.y); };
    auto grow_all = [&](const ImDrawVert* v, int n) { for (int i = 0; i < n; ++i) grow(v[i].pos); };
    for (int li = 0; !full && li < ddw->CmdLists.Size; ++li) {
        const ImDrawList* l = ddw->CmdLists[li];
        const auto it = last_lists.find(l);
        if (it == last_lists.end()) {  // a window that wasn't there (a dropdown opening): its whole area
            grow_all(l->VtxBuffer.Data, l->VtxBuffer.Size);
            continue;
        }
        const auto& ov = it->second.vtx;
        const auto& oi = it->second.idx;
        if (int(ov.size()) != l->VtxBuffer.Size || int(oi.size()) != l->IdxBuffer.Size ||
            std::memcmp(oi.data(), l->IdxBuffer.Data, oi.size() * sizeof(ImDrawIdx)) != 0) {
            // Something was added or removed (a focus frame, a highlight): ImGui draws in order, so the vertices that
            // match at the start and (shifted) at the end are unchanged shapes; only the differing middle, old and new.
            const int no = int(ov.size()), nn = l->VtxBuffer.Size;
            int pre = 0;
            while (pre < no && pre < nn && !std::memcmp(&ov[size_t(pre)], &l->VtxBuffer[pre], sizeof(ImDrawVert))) ++pre;
            int suf = 0;
            while (suf < no - pre && suf < nn - pre &&
                   !std::memcmp(&ov[size_t(no - 1 - suf)], &l->VtxBuffer[nn - 1 - suf], sizeof(ImDrawVert)))
                ++suf;
            grow_all(ov.data() + pre, no - pre - suf);
            grow_all(l->VtxBuffer.Data + pre, nn - pre - suf);
            // The triangle list compared the same way (same corners, joined differently): the differing triangles' corners.
            const int mo = int(oi.size()), mn = l->IdxBuffer.Size;
            int ipre = 0;
            while (ipre < mo && ipre < mn && oi[size_t(ipre)] == l->IdxBuffer[ipre]) ++ipre;
            int isuf = 0;
            // (at the end, corners are numbered later by the vertices added before them)
            while (isuf < mo - ipre && isuf < mn - ipre && int(oi[size_t(mo - 1 - isuf)]) + (nn - no) == int(l->IdxBuffer[mn - 1 - isuf])) ++isuf;
            for (int i = ipre - ipre % 3; i < mo - isuf; ++i)
                if (oi[size_t(i)] < ov.size()) grow(ov[oi[size_t(i)]].pos);
            for (int i = ipre - ipre % 3; i < mn - isuf; ++i)
                if (l->IdxBuffer[i] < nn) grow(l->VtxBuffer[l->IdxBuffer[i]].pos);
            // (a triangle reaching across the edge of the middle: its other corners too)
            for (const ImDrawCmd& c : l->CmdBuffer)
                for (unsigned i = 0; i + 2 < c.ElemCount; i += 3) {
                    const int v[3] = {int(c.VtxOffset + l->IdxBuffer[int(c.IdxOffset + i)]), int(c.VtxOffset + l->IdxBuffer[int(c.IdxOffset + i + 1)]),
                                      int(c.VtxOffset + l->IdxBuffer[int(c.IdxOffset + i + 2)])};
                    bool mid = false, edge = false;
                    for (int k : v) (k >= pre && k < nn - suf ? mid : edge) = true;
                    if (mid && edge)
                        for (int k : v) grow(l->VtxBuffer[k].pos);
                }
        } else {
            for (const ImDrawCmd& c : l->CmdBuffer)
                for (unsigned i = 0; i + 2 < c.ElemCount; i += 3) {
                    const unsigned v[3] = {c.VtxOffset + l->IdxBuffer[int(c.IdxOffset + i)], c.VtxOffset + l->IdxBuffer[int(c.IdxOffset + i + 1)],
                                           c.VtxOffset + l->IdxBuffer[int(c.IdxOffset + i + 2)]};
                    bool changed = false;
                    for (unsigned k : v) changed |= std::memcmp(&ov[k], &l->VtxBuffer[int(k)], sizeof(ImDrawVert)) != 0;
                    if (changed)
                        for (unsigned k : v) grow(ov[k].pos), grow(l->VtxBuffer[int(k)].pos);
                }
        }
        // Clipping areas or textures that are new or gone (same vertices, drawn differently): those areas. Compared as
        // sets -- a command added in the middle shifts the rest, and pairing them by position marked everything.
        const auto& oc = it->second.cmds;
        auto same_cmd = [](const ImDrawCmd& a, const ImDrawCmd& b) {
            return !std::memcmp(&a.ClipRect, &b.ClipRect, sizeof a.ClipRect) && a.GetTexID() == b.GetTexID();
        };
        for (const ImDrawCmd& c : l->CmdBuffer) {
            bool found = false;
            for (const ImDrawCmd& o : oc) found |= same_cmd(c, o);
            if (!found) grow(ImVec2(c.ClipRect.x, c.ClipRect.y)), grow(ImVec2(c.ClipRect.z, c.ClipRect.w));
        }
        for (const ImDrawCmd& o : oc) {
            bool found = false;
            for (const ImDrawCmd& c : l->CmdBuffer) found |= same_cmd(c, o);
            if (!found) grow(ImVec2(o.ClipRect.x, o.ClipRect.y)), grow(ImVec2(o.ClipRect.z, o.ClipRect.w));
        }
    }
    if (!full)
        for (const auto& [l, last] : last_lists) {  // a window gone (a dropdown closing): where it was
            bool present = false;
            for (const ImDrawList* c : ddw->CmdLists) present |= c == l;
            if (!present) grow_all(last.vtx.data(), int(last.vtx.size()));
        }
    // Windows drawn in a different order (one brought to the front, or a closing dropdown drawn underneath for its last
    // frame): only where two windows that swapped places overlap.
    static std::vector<const ImDrawList*> last_order;
    if (!full) {
        auto box = [](const ImDrawList* l, ImVec4& b) {
            b = ImVec4(1e9f, 1e9f, -1e9f, -1e9f);
            for (const ImDrawVert& v : l->VtxBuffer)
                b.x = std::min(b.x, v.pos.x), b.y = std::min(b.y, v.pos.y), b.z = std::max(b.z, v.pos.x), b.w = std::max(b.w, v.pos.y);
        };
        auto old_pos = [&](const ImDrawList* l) {
            for (size_t i = 0; i < last_order.size(); ++i)
                if (last_order[i] == l) return int(i);
            return -1;
        };
        for (int a = 0; a < ddw->CmdLists.Size; ++a)
            for (int b = a + 1; b < ddw->CmdLists.Size; ++b) {
                const int oa = old_pos(ddw->CmdLists[a]), ob = old_pos(ddw->CmdLists[b]);
                if (oa < 0 || ob < 0 || oa < ob) continue;  // (new or still in the same order)
                ImVec4 ba, bb;
                box(ddw->CmdLists[a], ba);
                box(ddw->CmdLists[b], bb);
                const float ix0 = std::max(ba.x, bb.x), iy0 = std::max(ba.y, bb.y), ix1 = std::min(ba.z, bb.z), iy1 = std::min(ba.w, bb.w);
                if (ix0 < ix1 && iy0 < iy1) grow(ImVec2(ix0, iy0)), grow(ImVec2(ix1, iy1));
            }
    }
    // (Still nothing found although the hash differs: something not covered above -- draw it all.)
    if (!full && x1 < x0) full = true;
    SDL_Rect dirty{0, 0, pw, ph};
    // This frame's commands as ImGui made them (kept for the next comparison before they are clipped below).
    std::vector<std::vector<ImDrawCmd>> cmds_now(size_t(ddw->CmdLists.Size));
    for (int li = 0; li < ddw->CmdLists.Size; ++li)
        cmds_now[size_t(li)].assign(ddw->CmdLists[li]->CmdBuffer.Data, ddw->CmdLists[li]->CmdBuffer.Data + ddw->CmdLists[li]->CmdBuffer.Size);
    if (!full) {
        dirty.x = std::max(0, int(std::floor(x0)) - 2);
        dirty.y = std::max(0, int(std::floor(y0)) - 2);
        dirty.w = std::min(pw, int(std::ceil(x1)) + 2) - dirty.x;
        dirty.h = std::min(ph, int(std::ceil(y1)) + 2) - dirty.y;
        for (ImDrawList* l : ddw->CmdLists)
            for (ImDrawCmd& c : l->CmdBuffer) {  // every command clipped to the area (an empty clip is skipped)
                c.ClipRect.x = std::max(c.ClipRect.x, float(dirty.x));
                c.ClipRect.y = std::max(c.ClipRect.y, float(dirty.y));
                c.ClipRect.z = std::min(c.ClipRect.z, float(dirty.x + dirty.w));
                c.ClipRect.w = std::min(c.ClipRect.w, float(dirty.y + dirty.h));
            }
    }
    SDL_SetRenderClipRect(g_ren, nullptr);
    SDL_SetRenderDrawBlendMode(g_ren, SDL_BLENDMODE_NONE);
    SDL_SetRenderDrawColor(g_ren, 0, 0, 0, 0);
    const SDL_FRect clear{float(dirty.x), float(dirty.y), float(dirty.w), float(dirty.h)};
    SDL_RenderFillRect(g_ren, &clear);
    ImGui_ImplSDLRenderer3_RenderDrawData(ddw, g_ren);
    SDL_FlushRenderer(g_ren);
    last_lists.clear();
    last_order.assign(ddw->CmdLists.Data, ddw->CmdLists.Data + ddw->CmdLists.Size);
    for (int li = 0; li < ddw->CmdLists.Size; ++li) {
        const ImDrawList* l = ddw->CmdLists[li];
        LastList& ll = last_lists[l];
        ll.vtx.assign(l->VtxBuffer.Data, l->VtxBuffer.Data + l->VtxBuffer.Size);
        ll.idx.assign(l->IdxBuffer.Data, l->IdxBuffer.Data + l->IdxBuffer.Size);
        ll.cmds = std::move(cmds_now[size_t(li)]);  // (unclipped)
    }
    std::memcpy(last_geom, geom, sizeof geom);
    ImGui::SetCurrentContext(prev);
    shown_hash = h;
    // To the overlay picture (the changed area): 0xAARRGGBB, alpha either drawn or not (no blending there).
    g_px.resize(size_t(pw) * size_t(ph));
    if (SDL_LockSurface(g_surf)) {
        for (int y = dirty.y; y < dirty.y + dirty.h; ++y) {
            const auto* row = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(g_surf->pixels) + size_t(y) * size_t(g_surf->pitch));
            for (int x = dirty.x; x < dirty.x + dirty.w; ++x) {
                const uint32_t c = row[x];
                g_px[size_t(y) * size_t(pw) + size_t(x)] = (c >> 24) >= 128 ? (c | 0xFF000000u) : 0u;
            }
        }
        SDL_UnlockSurface(g_surf);
    }
    g_img = gpu::dev::OverlayImage{g_x, g_y, pw, ph, g_px.data(), 2, ++g_version};
    g_has_img = true;
}

}  // namespace vc3::pause_menu
