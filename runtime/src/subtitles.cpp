// Translated subtitles (see subtitles.h).
#include "subtitles.h"

#include <imgui.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "gpu/nv2a.h"
#include "i18n.h"
#include "log.h"
#include "vc3/recomp.h"

namespace vc3::subtitles {
namespace {

#include "font_sub.inc"  // (kSubtitleFont: third_party/fonts/NotoSans-subtitles.ttf, embedded by CMake)

// Line ID as the game keeps it: 'N' << 24 | 10 << 16 | 0 for N010_000.
std::unordered_map<uint32_t, std::string> g_lines;  // (read-only once loaded)
std::string g_lang;

bool parse_id(const std::string& s, uint32_t& id) {
    if (s.size() != 8 || s[0] < 'A' || s[0] > 'Z' || s[4] != '_') return false;
    for (int i : {1, 2, 3, 5, 6, 7})
        if (s[size_t(i)] < '0' || s[size_t(i)] > '9') return false;
    const uint32_t scene = uint32_t(std::atoi(s.substr(1, 3).c_str())), line = uint32_t(std::atoi(s.substr(5, 3).c_str()));
    id = uint32_t(uint8_t(s[0])) << 24 | scene << 16 | line;
    return true;
}
std::string id_name(uint32_t id) {
    char b[16];
    std::snprintf(b, sizeof b, "%c%03u_%03u", char(id >> 24), (id >> 16) & 0xFF, id & 0xFFFF);
    return b;
}
std::string trim(std::string s) {
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.pop_back();
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
    return s.substr(i);
}

// What the game shows now (game thread -> renderer and window loop).
std::atomic<uint32_t> g_cur_id{0};        // the translated line's ID (0: none)
std::atomic<uint32_t> g_cur_tex{0};       // its picture's RAM address
std::atomic<uint64_t> g_cur_ns{0};        // when the game last drew it
constexpr uint64_t kStaleNs = 150'000'000;  // not drawn for this long: gone (the game draws it each frame)

// The picture to draw (pause menu's way).
ImGuiContext* g_ctx = nullptr;
std::mutex g_ui_m;
std::shared_ptr<const gpu::dev::UiDraw> g_ui;
std::map<int, std::shared_ptr<const gpu::dev::UiTexture>> g_textures;
int g_next_tex = 1 << 20;  // (ids apart from the pause menu's)
uint64_t g_ui_version = 0;
void publish(std::shared_ptr<const gpu::dev::UiDraw> d) {
    std::lock_guard lk(g_ui_m);
    g_ui = std::move(d);
}

}  // namespace

void load() {
    g_lines.clear();
    const char* env = std::getenv("VC3_GAME_TEXT");
    g_lang = env && *env ? env : i18n::code();
    if (g_lang == "off" || g_lang == "en") return;
    const std::string path = "translations/" + g_lang + ".txt";
    std::ifstream f(path, std::ios::binary);
    if (!f) return;
    std::string line;
    int n = 0, bad = 0;
    while (std::getline(f, line)) {
        if (n == 0 && line.size() >= 3 && !std::memcmp(line.data(), "\xEF\xBB\xBF", 3)) line.erase(0, 3);  // (UTF-8 mark)
        ++n;
        if (const size_t c = line.find("    #"); c != std::string::npos) line.erase(c);  // (a note after the text)
        const std::string t = trim(line);
        if (t.empty() || t[0] == '#') continue;
        const size_t eq = t.find('=');
        uint32_t id = 0;
        if (eq == std::string::npos || !parse_id(trim(t.substr(0, eq)), id)) { ++bad; continue; }
        std::string text = trim(t.substr(eq + 1)), out;
        for (size_t i = 0; i < text.size(); ++i) {
            if (text[i] == '\\' && i + 1 < text.size() && text[i + 1] == 'n') out += '\n', ++i;
            else out += text[i];
        }
        if (!out.empty()) g_lines[id] = std::move(out);
    }
    std::fprintf(stderr, "[subtitles] %s: %zu translated lines%s\n", path.c_str(), g_lines.size(),
                 bad ? (" (" + std::to_string(bad) + " lines not understood)").c_str() : "");
}

void guest_draw(Cpu& c) {
    // The subtitle object ([esp+4]): +0 flags (1 on, 4 shown), +0x0C delay, +0x14 line ID (or index below the count
    // at +0x24 into the entries at +0x28: 16 bytes, ID at +4), +0x30 its pictures' D3D textures (a list; the first one's data at +4).
    // The game draws it only when on and shown, past its delay, with a picture.
    const uint32_t obj = rd<uint32_t>(c.esp + 4);
    const uint32_t flags = rd<uint32_t>(obj), list = rd<uint32_t>(obj + 0x30);
    if (!(flags & 1) || !(flags & 4) || int32_t(rd<uint32_t>(obj + 0x0C)) > 0 || !list) return;
    const uint32_t tex = rd<uint32_t>(list);
    uint32_t id = rd<uint32_t>(obj + 0x14);
    if (id < rd<uint32_t>(obj + 0x24)) id = rd<uint32_t>(rd<uint32_t>(obj + 0x28) + id * 16 + 4);
    if (id == 0xFFFFFFFFu) return;  // (none: between two lines)
    const uint32_t data = rd<uint32_t>(tex + 4) & 0x07FFFFFF;
    static const bool trace = std::getenv("VC3_TRACE_SUBTITLES") != nullptr;
    static uint32_t last = 0;
    if (trace && id != last)
        std::fprintf(stderr, "[subtitles] %.2f s: %s (picture at %08x)%s\n", log::uptime(), id_name(id).c_str(), data,
                     g_lines.count(id) ? " translated" : "");
    last = id;
    if (!g_lines.count(id)) return;
    g_cur_id.store(id, std::memory_order_relaxed);
    g_cur_tex.store(data, std::memory_order_relaxed);
    g_cur_ns.store(SDL_GetTicksNS(), std::memory_order_release);
}

bool hide_texture(uint32_t base) {
    if (!base || (base & 0x07FFFFFF) != g_cur_tex.load(std::memory_order_relaxed)) return false;
    return SDL_GetTicksNS() - g_cur_ns.load(std::memory_order_acquire) < kStaleNs;
}

void frame(SDL_Window* win) {
    const uint64_t at = g_cur_ns.load(std::memory_order_acquire);
    const uint32_t id = g_cur_id.load(std::memory_order_relaxed);
    static uint32_t shown_id = 0;
    static int shown_w = 0, shown_h = 0;
    if (!id || SDL_GetTicksNS() - at >= kStaleNs) {
        if (shown_id) publish(nullptr), shown_id = 0;
        return;
    }
    int ww = 0, wh = 0;
    SDL_GetWindowSizeInPixels(win, &ww, &wh);
    if (ww <= 0 || wh <= 0) return;
    if (id == shown_id && ww == shown_w && wh == shown_h) return;  // (the same picture: kept)
    const auto it = g_lines.find(id);
    if (it == g_lines.end()) return;

    ImGuiContext* prev = ImGui::GetCurrentContext();
    if (!g_ctx) {
        g_ctx = ImGui::CreateContext();
        ImGui::SetCurrentContext(g_ctx);
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures | ImGuiBackendFlags_RendererHasVtxOffset;
        io.BackendRendererName = "vc3";
        if (sizeof kSubtitleFont > 16) {  // (first: the font everything uses; the menus' Japanese merged into it)
            ImFontConfig cfg;
            cfg.FontDataOwnedByAtlas = false;  // (ours: static)
            std::snprintf(cfg.Name, sizeof cfg.Name, "Noto Sans Bold (subset)");
            io.Fonts->AddFontFromMemoryTTF(const_cast<unsigned char*>(kSubtitleFont), int(sizeof kSubtitleFont), 0.0f, &cfg);
        }
    }
    ImGui::SetCurrentContext(g_ctx);
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(float(ww), float(wh));
    io.DeltaTime = 1.0f / 60.0f;
    i18n::prepare_font();
    ImGui::NewFrame();

    // Where the game's 640x480 screen is in the window; the game centres its subtitle pictures at (320, 384).
    float gx, gy, gw, gh;
    gpu::game_rect_px(gx, gy, gw, gh);
    const float s = gh / 480.0f;
    const float size = 26.0f * s, wrap = 600.0f * s, outline = std::max(1.0f, 1.6f * s);
    ImFont* font = ImGui::GetFont();
    ImDrawList* dl = ImGui::GetForegroundDrawList();
    std::vector<std::string> rows;  // (each paragraph word-wrapped to the width)
    const std::string& text = it->second;
    for (size_t p = 0; p <= text.size();) {
        size_t e = text.find('\n', p);
        if (e == std::string::npos) e = text.size();
        const char* b = text.data() + p;
        const char* end = text.data() + e;
        if (b == end) rows.emplace_back();
        while (b < end) {
            const char* w = font->CalcWordWrapPosition(size, b, end, wrap);
            if (w == b) w = b + 1;
            rows.emplace_back(b, w);
            b = w;
            while (b < end && *b == ' ') ++b;
        }
        p = e + 1;
    }
    const float line_h = size * 1.15f;
    float y = gy + 384.0f * s - line_h * float(rows.size()) / 2;
    for (const std::string& r : rows) {
        const ImVec2 ts = font->CalcTextSizeA(size, FLT_MAX, 0.0f, r.c_str());
        const float x = gx + gw / 2 - ts.x / 2;
        for (int k = 0; k < 8; ++k) {  // the dark outline, as the game's own pictures have
            static const float dx[8] = {-1, 0, 1, -1, 1, -1, 0, 1}, dy[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
            dl->AddText(font, size, ImVec2(x + dx[k] * outline, y + dy[k] * outline), IM_COL32(0, 0, 0, 230), r.c_str());
        }
        dl->AddText(font, size, ImVec2(x, y), IM_COL32(255, 255, 255, 255), r.c_str());
        y += line_h;
    }
    ImGui::Render();

    for (ImTextureData* t : ImGui::GetPlatformIO().Textures) {  // (the font atlas, under our own ids)
        if (t->Status == ImTextureStatus_WantCreate || t->Status == ImTextureStatus_WantUpdates) {
            if (t->Status == ImTextureStatus_WantCreate) t->SetTexID(ImTextureID(g_next_tex++));
            auto tex = std::make_shared<gpu::dev::UiTexture>();
            tex->id = int(t->TexID);
            tex->w = t->Width;
            tex->h = t->Height;
            tex->px.resize(size_t(t->Width) * size_t(t->Height));
            const unsigned char* src = static_cast<const unsigned char*>(t->GetPixels());
            if (t->Format == ImTextureFormat_Alpha8)
                for (size_t i = 0; i < tex->px.size(); ++i) tex->px[i] = uint32_t(src[i]) << 24 | 0x00FFFFFFu;
            else
                std::memcpy(tex->px.data(), src, tex->px.size() * 4);
            static uint64_t tex_version = 1ull << 40;
            tex->version = ++tex_version;
            g_textures[tex->id] = std::move(tex);
            t->SetStatus(ImTextureStatus_OK);
        } else if (t->Status == ImTextureStatus_WantDestroy && t->UnusedFrames > 0) {
            g_textures.erase(int(t->TexID));
            t->SetTexID(ImTextureID_Invalid);
            t->SetStatus(ImTextureStatus_Destroyed);
        }
    }
    const ImDrawData* dd = ImGui::GetDrawData();
    auto d = std::make_shared<gpu::dev::UiDraw>();
    static_assert(sizeof(ImDrawVert) == sizeof(gpu::dev::UiVert) && sizeof(ImDrawIdx) == sizeof(uint16_t));
    for (const ImDrawList* l : dd->CmdLists) {
        const uint32_t vbase = uint32_t(d->vtx.size()), ibase = uint32_t(d->idx.size());
        d->vtx.resize(vbase + size_t(l->VtxBuffer.Size));
        std::memcpy(d->vtx.data() + vbase, l->VtxBuffer.Data, size_t(l->VtxBuffer.Size) * sizeof(ImDrawVert));
        d->idx.insert(d->idx.end(), l->IdxBuffer.Data, l->IdxBuffer.Data + l->IdxBuffer.Size);
        for (const ImDrawCmd& cmd : l->CmdBuffer) {
            if (cmd.UserCallback || !cmd.ElemCount) continue;
            gpu::dev::UiCmd uc{};
            uc.clip[0] = cmd.ClipRect.x, uc.clip[1] = cmd.ClipRect.y, uc.clip[2] = cmd.ClipRect.z, uc.clip[3] = cmd.ClipRect.w;
            uc.tex = int(cmd.GetTexID());
            uc.idx_off = ibase + cmd.IdxOffset;
            uc.idx_count = cmd.ElemCount;
            uc.vtx_off = vbase + cmd.VtxOffset;
            d->cmds.push_back(uc);
        }
    }
    for (const auto& [tid, t] : g_textures) d->textures.push_back(t);
    d->version = (1ull << 40) + ++g_ui_version;
    ImGui::SetCurrentContext(prev);
    publish(std::move(d));
    // VC3_TRACE_SUBTITLES=shot (testing): the window as shown, a moment after each translated line first comes up,
    // saved to work/captures/subtitle_<ID>.ppm.
    if (static const char* t = std::getenv("VC3_TRACE_SUBTITLES"); t && !std::strcmp(t, "shot") && id != shown_id) {
        static std::map<uint32_t, bool> shot;
        if (!shot[id]) {
            shot[id] = true;
            std::filesystem::create_directories("work/captures");
            gpu::request_window_shot("work/captures/subtitle_" + id_name(id) + ".ppm");
        }
    }
    shown_id = id, shown_w = ww, shown_h = wh;
}

std::shared_ptr<const gpu::dev::UiDraw> ui() {
    std::lock_guard lk(g_ui_m);
    return g_ui;
}

}  // namespace vc3::subtitles
