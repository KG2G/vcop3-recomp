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

#define STBTT_STATIC
#define STB_TRUETYPE_IMPLEMENTATION
#include "stb_truetype.h"

namespace vc3::subtitles {
namespace {

#include "font_sub.inc"  // (kSubtitleFont: third_party/fonts/NotoSans-subtitles.ttf, embedded by CMake)

// Line ID as the game keeps it: 'N' << 24 | 10 << 16 | 0 for N010_000.
std::unordered_map<uint32_t, std::string> g_lines;  // (read-only once loaded)
std::map<std::string, std::string> g_words;          // words in the game's pictures, by name (RELOAD, ...)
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
    g_words.clear();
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
        const std::string key = eq == std::string::npos ? "" : trim(t.substr(0, eq));
        const bool named = !key.empty() && key.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") == std::string::npos &&
                           !parse_id(key, id);  // (a word in the game's pictures: RELOAD, ...)
        if (eq == std::string::npos || (!named && !parse_id(key, id))) { ++bad; continue; }
        std::string text = trim(t.substr(eq + 1)), out;
        for (size_t i = 0; i < text.size(); ++i) {
            if (text[i] == '\\' && i + 1 < text.size() && text[i + 1] == 'n') out += '\n', ++i;
            else out += text[i];
        }
        if (out.empty()) continue;
        if (named) g_words[key] = std::move(out);
        else g_lines[id] = std::move(out);
    }
    std::fprintf(stderr, "[subtitles] %s: %zu translated lines, %zu words%s\n", path.c_str(), g_lines.size(), g_words.size(),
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

// ---------------------------------------------------------------- words in the game's own pictures
// A texture holding a word with a translation is repainted as the renderer loads it (from game memory, once): the
// word's place in it is cleared and the translation drawn there in the subtitles' font, in the original's style.
// The game draws it as always (its blinking, colours, place); only the picture changes. Textures are found by the
// renderer's content hash. Their rows are as in memory: the game shows them upside down.
namespace {

constexpr uint64_t kReloadAtlas = 0xaeb26f85c618aaefull;  // spr_common: OPERATION, GAME OVER, ..., RELOAD (two styles)

std::vector<uint32_t> codepoints(const std::string& s) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < s.size();) {
        const uint8_t c = uint8_t(s[i]);
        const int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        uint32_t cp = n == 1 ? c : n == 2 ? c & 0x1F : n == 3 ? c & 0x0F : c & 0x07;
        for (int k = 1; k < n && i + size_t(k) < s.size(); ++k) cp = cp << 6 | (uint8_t(s[i + size_t(k)]) & 0x3F);
        out.push_back(cp);
        i += size_t(n);
    }
    return out;
}

// The word's coverage (0..255), w x h, upright rows (top first): its ink fitted to the box (squeezed sideways when
// long), slanted by `slant` (pixels sideways per row, like the game's italic words). Empty if the font lacks a letter.
std::vector<uint8_t> word_mask(const std::string& text, int w, int h, float slant) {
    static stbtt_fontinfo font;
    static const bool ok = sizeof kSubtitleFont > 16 && stbtt_InitFont(&font, kSubtitleFont, 0);
    if (!ok || w <= 0 || h <= 0) return {};
    const std::vector<uint32_t> cps = codepoints(text);
    std::vector<int> glyphs;
    float pen = 0;
    int ix0 = 1 << 30, iy0 = 1 << 30, ix1 = -(1 << 30), iy1 = -(1 << 30);  // the ink's box (font units, y up)
    std::vector<float> at;
    for (size_t i = 0; i < cps.size(); ++i) {
        const int g = stbtt_FindGlyphIndex(&font, int(cps[i]));
        if (!g && cps[i] != ' ') return {};
        int adv, lsb, x0, y0, x1, y1;
        stbtt_GetGlyphHMetrics(&font, g, &adv, &lsb);
        if (stbtt_GetGlyphBox(&font, g, &x0, &y0, &x1, &y1)) {
            ix0 = std::min(ix0, int(pen) + x0), ix1 = std::max(ix1, int(pen) + x1);
            iy0 = std::min(iy0, y0), iy1 = std::max(iy1, y1);
        }
        glyphs.push_back(g);
        at.push_back(pen);
        pen += float(adv);
        if (i + 1 < cps.size()) pen += float(stbtt_GetGlyphKernAdvance(&font, g, stbtt_FindGlyphIndex(&font, int(cps[i + 1]))));
    }
    if (ix1 <= ix0 || iy1 <= iy0) return {};
    const float avail = float(w) - slant * float(h - 1);  // (the slant takes some of the width)
    const float sy = float(h) / float(iy1 - iy0), sx = std::min(sy, avail / float(ix1 - ix0));
    const float ox = (avail - float(ix1 - ix0) * sx) / 2 - float(ix0) * sx, base = float(iy1) * sy;
    std::vector<uint8_t> up(size_t(w) * size_t(h), 0), tmp;
    for (size_t i = 0; i < glyphs.size(); ++i) {
        const float gx = ox + at[i] * sx;
        const float shift = gx - std::floor(gx);
        int bx0, by0, bx1, by1;
        stbtt_GetGlyphBitmapBoxSubpixel(&font, glyphs[i], sx, sy, shift, 0, &bx0, &by0, &bx1, &by1);
        const int gw = bx1 - bx0, gh = by1 - by0;
        if (gw <= 0 || gh <= 0) continue;
        tmp.assign(size_t(gw) * size_t(gh), 0);
        stbtt_MakeGlyphBitmapSubpixel(&font, tmp.data(), gw, gh, gw, sx, sy, shift, 0, glyphs[i]);
        for (int y = 0; y < gh; ++y)
            for (int x = 0; x < gw; ++x) {
                const int px = int(std::floor(gx)) + bx0 + x, py = int(std::lround(base)) + by0 + y;
                if (px < 0 || py < 0 || px >= w || py >= h) continue;
                uint8_t& d = up[size_t(py) * size_t(w) + size_t(px)];
                d = std::max(d, tmp[size_t(y) * size_t(gw) + size_t(x)]);
            }
    }
    if (slant <= 0) return up;
    std::vector<uint8_t> out(up.size(), 0);  // (each row moved right by its height above the bottom: linear between pixels)
    for (int y = 0; y < h; ++y) {
        const float sh = slant * float(h - 1 - y);
        const int si = int(sh);
        const float f = sh - float(si);
        for (int x = 0; x < w; ++x) {
            const int a = x - si, b = a - 1;
            const float va = a >= 0 && a < w ? up[size_t(y) * size_t(w) + size_t(a)] : 0;
            const float vb = b >= 0 && b < w ? up[size_t(y) * size_t(w) + size_t(b)] : 0;
            out[size_t(y) * size_t(w) + size_t(x)] = uint8_t(va * (1 - f) + vb * f + 0.5f);
        }
    }
    return out;
}

// Straight-alpha "over" for 0xAARRGGBB.
uint32_t over(uint32_t dst, uint32_t rgb, float a) {
    if (a <= 0) return dst;
    const float da = float(dst >> 24) / 255.0f, oa = a + da * (1 - a);
    auto ch = [&](int sh) {
        const float s = float((rgb >> sh) & 0xFF), d = float((dst >> sh) & 0xFF);
        return uint32_t(std::lround((s * a + d * da * (1 - a)) / std::max(oa, 1e-6f))) & 0xFF;
    };
    return uint32_t(std::lround(oa * 255)) << 24 | ch(16) << 16 | ch(8) << 8 | ch(0);
}

// RELOAD: a solid white word (rows 7..30) and the same word hollow (rows 43..70: a red edge with a thin white rim
// round a dark inside, 2 pixels wider all round), at x 267..509 -- drawn one over the other.
void patch_reload(uint32_t* px, uint32_t tw, uint32_t th, const std::string& word) {
    constexpr int kX = 268, kW = 241, kH = 24, kSolidBottom = 30, kHollowBottom = 70;
    if (tw != 512 || th != 512) return;
    const std::vector<uint8_t> m = word_mask(word, kW, kH, 0.28f);
    if (m.empty()) return;
    for (int y = 2; y <= 75; ++y)  // (the two words' places, cleared)
        for (int x = 258; x < 512; ++x) px[size_t(y) * tw + size_t(x)] = 0;
    for (int y = 0; y < kH; ++y)
        for (int x = 0; x < kW; ++x)
            if (const uint8_t a = m[size_t(y) * kW + size_t(x)])
                px[size_t(kSolidBottom - y) * tw + size_t(kX + x)] = uint32_t(a) << 24 | 0x00FFFFFFu;
    const int gw = kW + 4, gh = kH + 4;  // the hollow one: the mask grown by 1 (red) and by 2 (white rim)
    auto at = [&](int x, int y) { return x < 2 || y < 2 || x >= kW + 2 || y >= kH + 2 ? 0 : m[size_t(y - 2) * kW + size_t(x - 2)]; };
    auto grown = [&](int x, int y, int r) {
        int v = 0;
        for (int dy = -r; dy <= r; ++dy)
            for (int dx = -r; dx <= r; ++dx)
                if (dx * dx + dy * dy <= r * r + r) v = std::max(v, int(at(x + dx, y + dy)));
        return v;
    };
    for (int y = 0; y < gh; ++y)
        for (int x = 0; x < gw; ++x) {
            uint32_t c = 0;
            c = over(c, 0xFFFFFF, float(grown(x, y, 2)) / 255.0f);
            c = over(c, 0xD81818, float(grown(x, y, 1)) / 255.0f);
            c = over(c, 0x505058, 0.75f * float(at(x, y)) / 255.0f);
            px[size_t(kHollowBottom - y) * tw + size_t(kX - 2 + x)] = c;
        }
}

}  // namespace

bool patches(uint64_t hash) { return hash == kReloadAtlas && g_words.count("RELOAD"); }

void patch(uint64_t hash, uint32_t w, uint32_t h, uint32_t* px) {
    if (hash == kReloadAtlas)
        if (const auto it = g_words.find("RELOAD"); it != g_words.end()) patch_reload(px, w, h, it->second);
    if (std::getenv("VC3_TRACE_SUBTITLES")) {  // (testing) the repainted picture, the right way up, on grey
        char name[96];
        std::snprintf(name, sizeof name, "work/captures/word_%016llx.ppm", (unsigned long long)hash);
        std::filesystem::create_directories("work/captures");
        if (std::FILE* f = std::fopen(name, "wb")) {
            std::fprintf(f, "P6\n%u %u\n255\n", w, h);
            for (uint32_t y = h; y-- > 0;)
                for (uint32_t x = 0; x < w; ++x) {
                    const uint32_t c = px[size_t(y) * w + x];
                    const float a = float(c >> 24) / 255.0f;
                    const uint8_t rgb[3] = {uint8_t(float((c >> 16) & 0xFF) * a + 64 * (1 - a)),
                                            uint8_t(float((c >> 8) & 0xFF) * a + 64 * (1 - a)), uint8_t(float(c & 0xFF) * a + 64 * (1 - a))};
                    std::fwrite(rgb, 1, 3, f);
                }
            std::fclose(f);
        }
    }
}

}  // namespace vc3::subtitles
