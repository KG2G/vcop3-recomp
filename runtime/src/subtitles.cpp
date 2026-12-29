// Translated subtitles (see subtitles.h).
#include "subtitles.h"

#include <imgui.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string_view>
#include <thread>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "gpu/nv2a.h"
#include "i18n.h"
#include "install.h"
#include "netplay.h"
#include "updater.h"
#include "log.h"
#include "vc3/recomp.h"

#define STBTT_STATIC
#define STB_TRUETYPE_IMPLEMENTATION
#include "stb_truetype.h"

namespace vc3::subtitles {
namespace {

#include "font_sub.inc"   // (kSubtitleFont: third_party/fonts/NotoSans-subtitles.ttf, embedded by CMake)
#include "font_subr.inc"  // (kSubtitleFontRegular: NotoSans-subtitles-regular.ttf)
#include "font_disp.inc"  // (kDisplayFont: RussoOne-Regular.ttf, OFL: the display words, Latin and Cyrillic)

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

// Chinese (and Japanese) text has no spaces: the places a line may break there get a zero-width space (U+200B), which
// the layouts below break at without putting a space in. Not before closing punctuation, not after opening.
constexpr uint32_t kBreak = 0x200B;
constexpr const char* kBreakUtf8 = "\xE2\x80\x8B";
bool ideograph(uint32_t c) { return (c >= 0x3040 && c <= 0x30FF) || (c >= 0x3400 && c <= 0x9FFF) || (c >= 0xF900 && c <= 0xFAFF); }
bool closing(uint32_t c) {
    for (const char32_t k : std::u32string_view(U"\uFF0C\u3002\uFF01\uFF1F\u3001\uFF1A\uFF1B\uFF09\u300D\u300F\u201D\u2019\u2026\uFF05\u00B7,.!?:;)%"))
        if (c == uint32_t(k)) return true;
    return false;
}
bool opening(uint32_t c) {
    for (const char32_t k : std::u32string_view(U"\uFF08\u300C\u300E\u201C\u2018("))
        if (c == uint32_t(k)) return true;
    return false;
}
std::string with_breaks(const std::string& s) {
    std::string out;
    uint32_t prev = 0;
    for (size_t i = 0; i < s.size();) {
        const uint8_t c = uint8_t(s[i]);
        const size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        uint32_t cp = n == 1 ? c : n == 2 ? c & 0x1F : n == 3 ? c & 0x0F : c & 0x07;
        for (size_t k = 1; k < n && i + k < s.size(); ++k) cp = cp << 6 | (uint8_t(s[i + k]) & 0x3F);
        if (prev && (ideograph(prev) || closing(prev)) && (ideograph(cp) || opening(cp)) && !closing(cp) && !opening(prev) &&
            (ideograph(prev) || ideograph(cp)))
            out += kBreakUtf8;
        out.append(s, i, n);
        prev = cp;
        i += n;
    }
    return out;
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
void prepare_prints();  // (below: the printed phrases' font cells)
uint32_t g_saved_spacing = 0;  // (game thread) the letter spacing a strip phrase set aside
bool g_spacing_saved = false;
struct PrintText;
void publish(std::shared_ptr<const gpu::dev::UiDraw> d) {
    std::lock_guard lk(g_ui_m);
    g_ui = std::move(d);
}

}  // namespace

// ---- Translation packs: downloaded from the translations repository's subtitles/<code>.txt (VC3_TRANSLATIONS_URL: another
// https folder, testing) into <install folder>/translations/, checked (a translation file: enough "ID = text" lines) first.
namespace {
constexpr const char* kPackUrl = "https://raw.githubusercontent.com/KG2G/vcop3-recomp-translations/main/subtitles/";
std::atomic<int> g_pack_state{0};
std::mutex g_check_m;
std::map<std::string, int> g_check;  // per language: pack_check_state()
std::filesystem::path pack_path(const std::string& code) {  // (the folder's name is UTF-8: on Windows not the ANSI page)
    const std::string loc = install::location();
    return std::filesystem::path(std::u8string(loc.begin(), loc.end())) / "translations" / (code + ".txt");
}
std::filesystem::path suffixed(std::filesystem::path p, const char* ext) { return p += ext; }  // (no narrow round trip)
// A finished download in place of the old file (Windows: a rename onto an existing file can fail, so that goes first).
bool replace_file(const std::filesystem::path& from, const std::filesystem::path& to) {
    std::error_code ec;
    std::filesystem::rename(from, to, ec);
    if (!ec) return true;
    std::filesystem::remove(to, ec);
    std::filesystem::rename(from, to, ec);
    return !ec;
}
}  // namespace

bool pack_exists(const std::string& code) {
    for (const char* c : {"de", "fr", "es", "it", "ja", "ko", "ru", "zh"})
        if (code == c) return true;
    return false;
}
bool pack_installed(const std::string& code) {
    std::error_code ec;
    return pack_exists(code) && std::filesystem::is_regular_file(pack_path(code), ec);
}
int pack_state() { return g_pack_state.load(); }
void remove_pack(const std::string& code) {
    std::error_code ec;
    if (pack_exists(code)) {
        std::filesystem::remove(pack_path(code), ec);
        std::filesystem::remove(suffixed(pack_path(code), ".new"), ec);
    }
    g_pack_state = 0;
    std::lock_guard lk(g_check_m);
    g_check.erase(code);
}
namespace {
// The repository's version of a pack into `to` (true: a translation file, not an error page).
bool fetch_pack(const std::string& code, const std::filesystem::path& to) {
    const char* base = std::getenv("VC3_TRANSLATIONS_URL");
    const std::string url = std::string(base && *base ? base : kPackUrl) + code + ".txt";
    std::error_code ec;
    std::filesystem::create_directories(to.parent_path(), ec);
    if (!updater::download(url, to)) return false;
    std::ifstream f(to, std::ios::binary);
    std::string line;
    int texts = 0;
    while (std::getline(f, line)) {
        const size_t eq = line.find(" = ");
        if (eq != std::string::npos && line[0] != '#' && line.size() > eq + 3) ++texts;
    }
    return texts >= 5;  // (the Japanese pack: only a few words)
}
std::string file_text(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}
}  // namespace

void start_pack_check(const std::string& code) {
    if (!pack_installed(code)) return;
    {
        std::lock_guard lk(g_check_m);
        if (g_check[code] != 0) return;  // (once per launcher run)
        g_check[code] = 1;
    }
    std::thread([code] {
        const std::filesystem::path to = pack_path(code), fresh = suffixed(to, ".new");
        int st = 4;
        if (fetch_pack(code, fresh)) st = file_text(fresh) == file_text(to) ? 2 : 3;
        std::error_code ec;
        if (st != 3) std::filesystem::remove(fresh, ec);
        std::fprintf(stderr, "[subtitles] translation pack %s: %s\n", code.c_str(),
                     st == 2 ? "up to date" : st == 3 ? "update available" : "update check failed");
        std::lock_guard lk(g_check_m);
        g_check[code] = st;
    }).detach();
}
int pack_check_state(const std::string& code) {
    std::lock_guard lk(g_check_m);
    const auto it = g_check.find(code);
    return it == g_check.end() ? 0 : it->second;
}
void apply_pack_update(const std::string& code) {
    const std::filesystem::path to = pack_path(code), fresh = suffixed(to, ".new");
    if (!replace_file(fresh, to)) return start_pack_download(code);
    std::lock_guard lk(g_check_m);
    g_check[code] = 2;
}

void start_pack_download(const std::string& code) {
    if (!pack_exists(code) || g_pack_state == 1) return;
    g_pack_state = 1;
    std::thread([code] {
        const std::filesystem::path to = pack_path(code), part = suffixed(to, ".part");
        std::error_code ec;
        bool ok = fetch_pack(code, part);
        if (ok) ok = replace_file(part, to);
        if (ok) {
            std::lock_guard lk(g_check_m);
            g_check[code] = 2;  // (just downloaded: the newest)
        }
        if (!ok) std::filesystem::remove(part, ec);
        std::fprintf(stderr, "[subtitles] translation pack %s: %s\n", code.c_str(), ok ? "installed" : "download failed");
        g_pack_state = ok ? 2 : 3;
    }).detach();
}

void load() {
    g_lines.clear();
    g_words.clear();
    const char* env = std::getenv("VC3_GAME_TEXT");
    g_lang = env && *env && std::strcmp(env, "auto") ? env : i18n::code();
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
        out = with_breaks(out);
        if (named) g_words[key] = std::move(out);
        else g_lines[id] = std::move(out);
    }
    prepare_prints();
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
    static double since = 0;
    if (id != last) since = log::uptime();
    last = id;
    // The Japanese subtitles (+0x1C: 1) number one stretch differently: their N120_050 is a line of their own
    // (translated as N120_045), their N120_060/061 are the English N120_050/060.
    if (rd<uint32_t>(obj + 0x1C) == 1) {
        auto nid = [](uint32_t n) { return uint32_t('N') << 24 | 120u << 16 | n; };
        if (id == nid(50)) id = nid(45);
        else if (id == nid(60)) id = nid(50);
        else if (id == nid(61)) id = nid(60);
    }
    if (!g_lines.count(id)) {
        // VC3_TRACE_SUBTITLES=shot (testing): an untranslated line's window picture too, 0.3 s in
        // (work/captures/subtitle_<ID>_original.ppm: to compare the game's look with ours).
        static std::map<uint32_t, bool> shot;
        if (static const char* t = std::getenv("VC3_TRACE_SUBTITLES"); t && !std::strcmp(t, "shot") && !shot[id] &&
            log::uptime() - since > 0.3) {
            shot[id] = true;
            std::filesystem::create_directories("work/captures");
            gpu::request_window_shot("work/captures/subtitle_" + id_name(id) + "_original.ppm");
        }
        return;
    }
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
        if (sizeof kSubtitleFontRegular > 16) {  // (first: the font everything uses; the menus' Japanese merged into it)
            ImFontConfig cfg;
            cfg.FontDataOwnedByAtlas = false;  // (ours: static)
            std::snprintf(cfg.Name, sizeof cfg.Name, "Noto Sans Regular (subset)");
            io.Fonts->AddFontFromMemoryTTF(const_cast<unsigned char*>(kSubtitleFontRegular), int(sizeof kSubtitleFontRegular), 0.0f, &cfg);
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
    // Laid out and rasterized in the game's own 640x480 pixels, then stretched to the window like the game's pictures
    // (filtered: as soft as they look), not drawn sharp at the window's size.
    const float s = 1.0f, scale = gh / 480.0f;
    // The game's look (its pictures, measured on screen at 640x480): a regular sans, light grey (204), a thin black
    // outline, wide and a little heavy (Noto Sans stretched 1.22 times, 1.3 pixels more between letters, strokes
    // thickened by drawing twice 0.35 pixels apart), 22.5 pixels to the em, lines 32 apart.
    float stretch = 1.22f, track = 1.3f * s;
    const float size = 30.6f * s, outline = std::max(1.0f, 1.1f * s), bold = 0.35f * s;
    const float wrap = 600.0f * s, line_h = 32.0f * s;
    ImFont* font = ImGui::GetFont();
    ImFontBaked* baked = font->GetFontBaked(size);
    ImDrawList* dl = ImGui::GetForegroundDrawList();
    const int v_first = dl->VtxBuffer.Size;
    auto chars = [](const std::string& r) {
        std::vector<std::pair<unsigned, std::string>> out;  // (code point, its UTF-8)
        for (size_t i = 0; i < r.size();) {
            const uint8_t b = uint8_t(r[i]);
            const size_t n = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 1;
            unsigned c = n == 1 ? b : n == 2 ? b & 0x1Fu : n == 3 ? b & 0x0Fu : b & 0x07u;
            for (size_t k = 1; k < n && i + k < r.size(); ++k) c = c << 6 | (uint8_t(r[i + k]) & 0x3Fu);
            out.emplace_back(c, r.substr(i, n));
            i += n;
        }
        return out;
    };
    auto width = [&](const std::string& r) {  // on screen
        float w = 0;
        const auto cs = chars(r);
        for (const auto& [c, u] : cs) w += baked->GetCharAdvance(ImWchar(c)) * stretch;
        return w + track * float(cs.size() > 0 ? cs.size() - 1 : 0);
    };
    // A line too long for two rows is drawn narrower first (as the game does with its own longest lines), down to
    // plain Noto Sans; only then a third row.
    std::vector<std::string> rows;  // (each paragraph word-wrapped to the width)
    const std::string& text = it->second;
    static const float kNarrow[][2] = {{1.22f, 1.3f}, {1.16f, 1.0f}, {1.10f, 0.6f}, {1.04f, 0.3f}, {1.0f, 0.0f}};
    for (const auto& n : kNarrow) {
    stretch = n[0], track = n[1] * s;
    rows.clear();
    for (size_t p = 0; p <= text.size();) {
        size_t e = text.find('\n', p);
        if (e == std::string::npos) e = text.size();
        std::string row, word;
        bool sep = true;  // (a space before the word: false after a kBreak)
        auto put = [&] {
            if (word.empty()) return;
            const std::string t = row.empty() ? word : row + (sep ? " " : "") + word;
            if (!row.empty() && width(t) > wrap) rows.push_back(row), row = word;
            else row = t;
            word.clear();
        };
        for (size_t i = p; i < e; ++i)
            if (text[i] == ' ') put(), sep = true;
            else if (!text.compare(i, 3, kBreakUtf8)) put(), sep = false, i += 2;
            else word += text[i];
        put();
        rows.push_back(row);
        p = e + 1;
    }
    if (rows.size() <= 2) break;
    }
    float y = 384.0f - line_h * float(rows.size()) / 2 + (line_h - size) / 2;
    for (const std::string& r : rows) {
        const auto cs = chars(r);
        const float x0 = 320.0f - width(r) / 2;
        auto layer = [&](float dx, float dy, ImU32 col) {  // the row drawn once, stretched sideways about its start
            const int v0 = dl->VtxBuffer.Size;
            float pen = x0 + dx;
            for (const auto& [c, u] : cs) {
                dl->AddText(font, size, ImVec2(pen, y + dy), col, u.c_str());
                pen += baked->GetCharAdvance(ImWchar(c)) + track / stretch;
            }
            for (int v = v0; v < dl->VtxBuffer.Size; ++v) dl->VtxBuffer[v].pos.x = x0 + dx + (dl->VtxBuffer[v].pos.x - x0 - dx) * stretch;
        };
        static const float ox[8] = {-1, 0, 1, -1, 1, -1, 0, 1}, oy[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
        for (int k = 0; k < 8; ++k) layer(ox[k] * outline + (ox[k] > 0 ? bold : 0), oy[k] * outline, IM_COL32(0, 0, 0, 255));
        layer(0, 0, IM_COL32(204, 204, 204, 255));
        layer(bold, 0, IM_COL32(204, 204, 204, 255));
        y += line_h;
    }
    for (int v = v_first; v < dl->VtxBuffer.Size; ++v) {  // (game pixels -> window)
        ImVec2& q = dl->VtxBuffer[v].pos;
        q = ImVec2(gx + q.x * scale, gy + q.y * scale);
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
// display: in the display font (the game's wide, squared words) when it has every letter, else in Noto Sans Bold.
// heavier: in Noto (no display letters for this script) the strokes thickened, to the display letters' weight.
// top_room: in the display letters, rows above the capitals left for accents (the capitals fill the rest; else the
// whole ink fits the box).
std::vector<uint8_t> word_mask(const std::string& text, int w, int h, float slant, float max_widen = 1.0f, bool display = false,
                               bool heavier = false, int top_room = 0) {
    static stbtt_fontinfo bold, disp;
    static const bool ok = sizeof kSubtitleFont > 16 && stbtt_InitFont(&bold, kSubtitleFont, 0);
    static const bool ok_disp = sizeof kDisplayFont > 16 && stbtt_InitFont(&disp, kDisplayFont, 0);
    if (!ok || w <= 0 || h <= 0) return {};
    std::vector<uint32_t> cps = codepoints(text);
    cps.erase(std::remove(cps.begin(), cps.end(), kBreak), cps.end());  // (line-break marks: not letters)
    bool use_disp = display && ok_disp;
    for (const uint32_t c : cps)
        if (use_disp && c != ' ' && !stbtt_FindGlyphIndex(&disp, int(c))) use_disp = false;
    stbtt_fontinfo& font = use_disp ? disp : bold;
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
    float sy = float(h) / float(iy1 - iy0), base = float(iy1) * sy;
    if (top_room > 0 && use_disp) {  // (capitals to the box's top less top_room: accents above them)
        int cx0, cy0, cx1, cy1;
        if (stbtt_GetCodepointBox(&font, 'H', &cx0, &cy0, &cx1, &cy1) && cy1 > iy0) {
            const int top = std::max(cy1, 1);
            sy = float(h - top_room) / float(top - iy0);
            base = float(top) * sy + float(top_room);
            if (float(iy1) * sy > base) sy = std::min(sy, base / float(iy1)), base = std::max(base, float(iy1) * sy);  // (no clipping)
        }
    }
    const float sx = std::min(sy * max_widen, avail / float(ix1 - ix0));
    const float ox = (avail - float(ix1 - ix0) * sx) / 2 - float(ix0) * sx;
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
    if (heavier && !use_disp) {  // (each pixel: the most of its neighbours within about a pixel)
        std::vector<uint8_t> t(up);
        const float r = std::max(1.0f, float(h) / 40.0f);
        const int ri = int(std::ceil(r));
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                float v = 0;
                for (int dy = -ri; dy <= ri; ++dy)
                    for (int dx = -ri; dx <= ri; ++dx) {
                        const int xx = x + dx, yy = y + dy;
                        if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                        const float k = std::clamp(r + 0.5f - std::sqrt(float(dx * dx + dy * dy)), 0.0f, 1.0f);
                        v = std::max(v, k * float(t[size_t(yy) * size_t(w) + size_t(xx)]));
                    }
                up[size_t(y) * size_t(w) + size_t(x)] = uint8_t(v + 0.5f);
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

// A text's ink width over its height (as word_mask draws it, unstretched): 0 if the font lacks a letter.
float ink_ratio(const std::string& text, bool display) {
    static stbtt_fontinfo bold, disp;
    static const bool ok = sizeof kSubtitleFont > 16 && stbtt_InitFont(&bold, kSubtitleFont, 0);
    static const bool ok_disp = sizeof kDisplayFont > 16 && stbtt_InitFont(&disp, kDisplayFont, 0);
    if (!ok) return 0;
    std::vector<uint32_t> cps = codepoints(text);
    cps.erase(std::remove(cps.begin(), cps.end(), kBreak), cps.end());  // (line-break marks: not letters)
    bool use_disp = display && ok_disp;
    for (const uint32_t c : cps)
        if (use_disp && c != ' ' && !stbtt_FindGlyphIndex(&disp, int(c))) use_disp = false;
    stbtt_fontinfo& font = use_disp ? disp : bold;
    float pen = 0;
    int ix0 = 1 << 30, iy0 = 1 << 30, ix1 = -(1 << 30), iy1 = -(1 << 30);
    for (size_t i = 0; i < cps.size(); ++i) {
        const int g = stbtt_FindGlyphIndex(&font, int(cps[i]));
        if (!g && cps[i] != ' ') return 0;
        int adv, lsb, x0, y0, x1, y1;
        stbtt_GetGlyphHMetrics(&font, g, &adv, &lsb);
        if (stbtt_GetGlyphBox(&font, g, &x0, &y0, &x1, &y1))
            ix0 = std::min(ix0, int(pen) + x0), ix1 = std::max(ix1, int(pen) + x1), iy0 = std::min(iy0, y0), iy1 = std::max(iy1, y1);
        pen += float(adv);
        if (i + 1 < cps.size()) pen += float(stbtt_GetGlyphKernAdvance(&font, g, stbtt_FindGlyphIndex(&font, int(cps[i + 1]))));
    }
    return ix1 > ix0 && iy1 > iy0 ? float(ix1 - ix0) / float(iy1 - iy0) : 0;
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
    const std::vector<uint8_t> m = word_mask(word, kW, kH, 0.28f, 1.0f, true, true);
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

// The red "neon" words of the same atlas (OPERATION, GAME OVER, CONTINUE?): red letters (each row its own shade: their
// stripes and texture) inside a white rim, a red glow round them, sometimes red speed lines through. The old word's place
// is cleared, the speed lines carried on through it from the margin, and the new word drawn the same way, its fill
// each row's colour as the old letters had it there. Boxes in upright rows (top first).
struct Neon {
    uint64_t hash;               // the picture
    const char* key;
    const char* english;         // the word drawn there (its letters' proportions are kept for the new word)
    int y0, y1, x0, x1;          // the word's band (cleared)
    int ly0, ly1, lx0, lx1;      // its letters
    float slant;
    bool lines;                  // speed lines at the left margin, carried through
    int plate;                   // > 0: the letters are white outlines on one red slab, the word grown by this much
    bool texture;                // the fill keeps the old letters' texture (specks) where they were
};
const Neon kNeons[] = {
    {0xaeb26f85c618aaefull, "OPERATION", "OPERATION", 2, 63, 0, 512, 12, 58, 57, 457, 0.42f, true, 0, false},
    {0xaeb26f85c618aaefull, "GAME_OVER", "GAME OVER", 64, 124, 0, 512, 72, 121, 37, 471, 0.42f, true, 2, true},
    {0xaeb26f85c618aaefull, "CONTINUE", "CONTINUE?", 130, 172, 0, 373, 137, 167, 4, 365, 0.40f, false, 0, false},
    // spr_common tex5: the mission result's word (red, blue, yellow)
    {0x6d6b0f9730361773ull, "EXCELLENT", "EXCELLENT", 0, 41, 0, 512, 6, 34, 64, 461, 0.42f, true, 0, false},
    {0x6d6b0f9730361773ull, "GOOD", "GOOD", 41, 81, 0, 360, 46, 74, 123, 303, 0.42f, true, 0, false},
    {0x6d6b0f9730361773ull, "FAILED", "FAILED", 81, 122, 0, 340, 87, 115, 58, 292, 0.42f, true, 0, false},
};
void patch_neon(uint32_t* px, uint32_t tw, uint32_t th, const Neon& n, const std::string& word) {
    if (tw != 512 || th != 512) return;
    auto at = [&](int x, int y) -> uint32_t& { return px[size_t(th - 1 - uint32_t(y)) * tw + size_t(x)]; };
    auto ch = [](uint32_t c, int sh) { return int((c >> sh) & 0xFF); };
    auto white = [&](uint32_t c) { return (c >> 24) > 200 && std::min({ch(c, 16), ch(c, 8), ch(c, 0)}) > 190; };
    auto filled = [&](uint32_t c) {  // (the letters' colour: saturated, any hue; some are see-through)
        return (c >> 24) > 120 && std::max({ch(c, 16), ch(c, 8), ch(c, 0)}) - std::min({ch(c, 16), ch(c, 8), ch(c, 0)}) > 50 && !white(c);
    };
    const int lw = n.lx1 - n.lx0 + 1, lh = n.ly1 - n.ly0 + 1;
    // The old letters' look, kept for the new ones: the fill as a texture over the letters' box (the letters' own
    // pixels; between them each row's nearest), the rim's colour, the glow's colour.
    std::vector<uint32_t> tex(size_t(lw) * size_t(lh), 0);  // (each row: the median of the old letters' fill there)
    for (int y = 0; y < lh; ++y) {
        std::vector<int> r, g, b, a;
        for (int x = 0; x < lw; ++x)
            if (const uint32_t c = at(n.lx0 + x, n.ly0 + y); filled(c))
                r.push_back(ch(c, 16)), g.push_back(ch(c, 8)), b.push_back(ch(c, 0)), a.push_back(int(c >> 24));
        if (r.size() < 3) continue;
        auto med = [](std::vector<int>& v) { std::nth_element(v.begin(), v.begin() + long(v.size() / 2), v.end()); return uint32_t(v[v.size() / 2]); };
        const uint32_t c = med(a) << 24 | med(r) << 16 | med(g) << 8 | med(b);
        for (int x = 0; x < lw; ++x) {  // (the old fill itself where it was: its texture; elsewhere the row's shade)
            const uint32_t o = at(n.lx0 + x, n.ly0 + y);
            tex[size_t(y * lw + x)] = n.texture && filled(o) ? o : c;
        }
    }
    for (int y = 0; y < lh; ++y)  // (rows without any: the nearest row's)
        if (!tex[size_t(y * lw)])
            for (int d = 1; d < lh; ++d) {
                const int src = y - d >= 0 && tex[size_t((y - d) * lw)] ? y - d : y + d < lh && tex[size_t((y + d) * lw)] ? y + d : -1;
                if (src >= 0) { std::copy_n(&tex[size_t(src * lw)], size_t(lw), &tex[size_t(y * lw)]); break; }
            }
    double rs = 0, gs = 0, bs = 0, gr = 0, gg = 0, gb = 0, ga = 0;
    int rn = 0, gn = 0;
    for (int y = n.y0; y < n.y1; ++y)
        for (int x = std::max(n.x0, n.lx0 - 10); x < std::min(n.x1, n.lx1 + 10); ++x) {
            const uint32_t c = at(x, y);
            const bool inside = y >= n.ly0 && y <= n.ly1 && x >= n.lx0 && x <= n.lx1;
            if (white(c)) rs += ch(c, 16), gs += ch(c, 8), bs += ch(c, 0), ++rn;
            else if (!inside && (c >> 24) > 25 && (c >> 24) < 200 && std::min({ch(c, 16), ch(c, 8), ch(c, 0)}) < 170)  // (not the rim's edge)
                gr += ch(c, 16), gg += ch(c, 8), gb += ch(c, 0), ga += (c >> 24), ++gn;
        }
    const uint32_t rim_c = rn ? uint32_t(rs / rn) << 16 | uint32_t(gs / rn) << 8 | uint32_t(bs / rn) : 0xFFFFFF;
    const uint32_t glow_c = gn ? uint32_t(gr / gn) << 16 | uint32_t(gg / gn) << 8 | uint32_t(gb / gn) : 0xFF2020;
    const float glow_a = gn ? float(ga / gn / 255.0) : 0.4f;
    // How thick the old rim was: its white run across the letters' edges (the median of the runs).
    std::vector<int> runs;
    for (int y = n.ly0; y <= n.ly1; y += 2)
        for (int x = n.lx0, r = 0; x <= n.lx1 + 1; ++x) {
            if (x <= n.lx1 && white(at(x, y))) ++r;
            else if (r) runs.push_back(r), r = 0;
        }
    std::sort(runs.begin(), runs.end());
    const float rim_w = runs.empty() ? 2.0f : std::clamp(float(runs[runs.size() / 2]), 1.0f, 3.0f);
    // The old word's place (letters, rim, glow) cleared; the speed lines carried on through it, each row's line as at
    // the margin (its dashes repeated).
    const int cx0 = std::max(n.x0, n.lx0 - 10), cx1 = std::min(n.x1, n.lx1 + 11);
    const int margin = std::max(8, n.lx0 - 12);
    std::vector<uint32_t> keep(size_t(n.x1) * size_t(n.y1 - n.y0));
    for (int y = n.y0; y < n.y1; ++y)
        for (int x = 0; x < n.x1; ++x) keep[size_t((y - n.y0) * n.x1 + x)] = at(x, y);
    for (int y = n.y0; y < n.y1; ++y)
        for (int x = cx0; x < cx1; ++x) {
            uint32_t v = 0;
            if (n.lines) {  // (a stretch from just before the old glow, where the lines are running, repeated)
                const int period = 24, from = std::max(0, margin - period);
                v = keep[size_t((y - n.y0) * n.x1 + from + (x % period))];
                if ((v >> 24) < 20 || white(v) || filled(v)) v = 0;
            }
            at(x, y) = v;
        }
    // The new word: its letters as wide for their height as the old ones (the English word's stretch in this font),
    // centred where it was; a longer one may take the band's room on both sides, then it's squeezed.
    const float en = ink_ratio(n.english, true);
    const float widen = en > 0 ? std::max(1.0f, (float(lw) - n.slant * float(lh - 1)) / (en * float(lh))) : 1.0f;
    const int centre = (n.lx0 + n.lx1 + 1) / 2;
    const int ww = std::max(lw, 2 * std::min(centre - n.x0 - 9, n.x1 - 9 - centre));
    const int tr = std::min(8, n.ly0 - n.y0), mh = lh + tr;  // (rows above the capitals for accents)
    const std::vector<uint8_t> m = word_mask(word, ww, mh, n.slant, widen, true, true, tr);
    if (m.empty()) return;
    const int ox = centre - ww / 2 - n.lx0;  // (the mask's left, from the old letters' left)
    auto cov = [&](int x, int y) {
        x -= ox, y += tr;
        return x < 0 || y < 0 || x >= ww || y >= mh ? 0 : int(m[size_t(y) * size_t(ww) + size_t(x)]);
    };
    // The shape the fill and rim go round: the letters, or (a slab) the letters grown by `plate`.
    const int P = n.plate, R = 7;
    std::vector<uint8_t> shape(m);  // (over the mask's box: x from ox)
    if (P > 0)
        for (int y = -tr; y < lh; ++y)
            for (int x = 0; x < ww; ++x) {
                int v = 0;
                for (int dy = -P; dy <= P && v < 255; ++dy)
                    for (int dx = -P; dx <= P; ++dx)
                        if (dx * dx + dy * dy <= P * P) v = std::max(v, cov(ox + x + dx, y + dy));
                shape[size_t((y + tr) * ww + x)] = uint8_t(v);
            }
    auto sh = [&](int x, int y) {
        x -= ox, y += tr;
        return x < 0 || y < 0 || x >= ww || y >= mh ? 0 : int(shape[size_t(y) * size_t(ww) + size_t(x)]);
    };
    const float rr = rim_w + 1.0f;
    for (int y = -tr - R; y < lh + R; ++y)
        for (int x = ox - R; x < ox + ww + R; ++x) {
            const int ux = n.lx0 + x, uy = n.ly0 + y;
            if (ux < n.x0 || ux >= n.x1 || uy < n.y0 || uy >= n.y1) continue;
            float rim = 0, glow = 0, edge = 0;
            for (int dy = -R; dy <= R; ++dy)
                for (int dx = -R; dx <= R; ++dx) {
                    const float d = std::sqrt(float(dx * dx + dy * dy));
                    if (const int v = sh(x + dx, y + dy)) {
                        if (d <= rr) rim = std::max(rim, float(v) / 255.0f * std::clamp(rr + 0.5f - d, 0.0f, 1.0f));
                        glow = std::max(glow, float(v) / 255.0f * std::max(0.0f, 1.0f - d / float(R + 1)));
                    }
                    if (P > 0 && d <= rr)
                        if (const int v = cov(x + dx, y + dy)) edge = std::max(edge, float(v) / 255.0f * std::clamp(rr + 0.5f - d, 0.0f, 1.0f));
                }
            if (rim <= 0 && glow <= 0) continue;
            uint32_t& d = at(ux, uy);
            const uint32_t t = tex[size_t(std::clamp(y, 0, lh - 1) * lw + std::clamp(x, 0, lw - 1))];
            const uint32_t f = t & 0xFFFFFF;
            const float fa = float(t >> 24) / 255.0f;  // (the fill's own opacity)
            d = over(d, glow_c, std::min(1.0f, glow_a * 1.6f) * glow);
            d = over(d, rim_c, rim * (1.0f - float(sh(x, y)) / 255.0f));  // (round the letters, not under their see-through fill)
            d = over(d, f, fa * float(sh(x, y)) / 255.0f);
            if (P > 0) {  // (the letters: white outlines on the slab, the slab's red inside them)
                d = over(d, rim_c, edge * (1.0f - float(cov(x, y)) / 255.0f));
                d = over(d, f, fa * float(cov(x, y)) / 255.0f);
            }
        }
}


// --- The credits picture (PRESS START BUTTON, INSERT COIN(S), ...): in the game's own font (from its spr_font), accented capitals painted in ---
constexpr uint64_t kCreditsTex = 0x99d5c96c163bab0cull;  // spr_common: PRESS START BUTTON, INSERT COIN(S), CREDIT(S), FREEPLAY
struct FontTex { uint64_t hash; int cw, ch; };  // spr_font textures (cells cw x ch from ' ', 16 to a row)
const FontTex kFontTexs[] = {{0x2d19bb0999480be7ull, 16, 12}, {0x036c40758a50879bull, 14, 14}};

// An accented letter: its base letter and mark (u umlaut, a acute, g grave, c circumflex, t tilde, d cedilla,
// i: the base turned upside down, for the Spanish opening marks).
struct Accent { uint32_t cp; char base; char mark; };
const Accent kAccents[] = {
    {0xC4, 'A', 'u'}, {0xD6, 'O', 'u'}, {0xDC, 'U', 'u'}, {0xCB, 'E', 'u'}, {0xCF, 'I', 'u'},
    {0xC1, 'A', 'a'}, {0xC9, 'E', 'a'}, {0xCD, 'I', 'a'}, {0xD3, 'O', 'a'}, {0xDA, 'U', 'a'},
    {0xC0, 'A', 'g'}, {0xC8, 'E', 'g'}, {0xCC, 'I', 'g'}, {0xD2, 'O', 'g'}, {0xD9, 'U', 'g'},
    {0xC2, 'A', 'c'}, {0xCA, 'E', 'c'}, {0xCE, 'I', 'c'}, {0xD4, 'O', 'c'}, {0xDB, 'U', 'c'},
    {0xD1, 'N', 't'}, {0xC3, 'A', 't'}, {0xD5, 'O', 't'}, {0xC7, 'C', 'd'}, {0xA1, '!', 'i'}, {0xBF, '?', 'i'}};
const Accent* accent(uint32_t cp) {
    if (cp >= 0xE0 && cp <= 0xFE && cp != 0xF7) cp -= 0x20;  // (the font has capitals only in this style: lower -> upper)
    for (const Accent& a : kAccents)
        if (a.cp == cp) return &a;
    return nullptr;
}

// One accented letter painted into its slot's cell: the base letter's cell, squeezed to make room for the mark
// (above it; the cedilla below), the mark in the letter's own fill colour with its outline colour round it.
void paint_slot(uint32_t* px, uint32_t tw, uint32_t th, const FontTex& f, char slot, const Accent& a) {
    auto cell = [&](char ch, int x, int y) -> uint32_t& {  // (upright, x y inside the cell)
        const int i = ch - ' ', cx = (i & 15) * f.cw, cy = (i >> 4) * f.ch;
        return px[size_t(th - 1 - uint32_t(cy + y)) * tw + size_t(cx + x)];
    };
    if ((slot - ' ' >> 4) * f.ch + f.ch > int(th) || 16 * f.cw > int(tw)) return;
    std::vector<uint32_t> base(size_t(f.cw) * size_t(f.ch));
    for (int y = 0; y < f.ch; ++y)
        for (int x = 0; x < f.cw; ++x) base[size_t(y * f.cw + x)] = cell(a.base, x, y);
    auto at = [&](int x, int y) { return base[size_t(y * f.cw + x)]; };
    int top = f.ch, bot = -1, left = f.cw, right = -1;
    uint32_t fill = 0, outline = 0;
    int fill_l = -1, out_l = 1000;
    for (int y = 0; y < f.ch; ++y)
        for (int x = 0; x < f.cw; ++x) {
            const uint32_t c = at(x, y);
            if ((c >> 24) < 100) continue;
            top = std::min(top, y), bot = std::max(bot, y), left = std::min(left, x), right = std::max(right, x);
            const int l = int((c >> 16) & 0xFF) + int((c >> 8) & 0xFF) + int(c & 0xFF);
            if (l > fill_l) fill_l = l, fill = c;
            if (l < out_l) out_l = l, outline = c;
        }
    std::vector<uint32_t> out(base.size(), 0);
    if (bot < 0) return;
    if (a.mark == 'i') {  // (turned over)
        for (int y = 0; y < f.ch; ++y)
            for (int x = 0; x < f.cw; ++x) out[size_t(y * f.cw + x)] = at(f.cw - 1 - x, top + bot - y >= 0 && top + bot - y < f.ch ? top + bot - y : 0);
    } else {
        // The mark's rows: in a 14-row font two, with an outline above and below; in a smaller one a single row at the
        // cell's edge, its outline shared with the letter's (so the letter loses only one row).
        const bool small = f.ch < 14;
        const int k = small ? 2 : 4;  // (small: the mark, then a row of outline between it and the letter)
        const bool below = a.mark == 'd';
        // The letter's rows [top, bot] go to [t2, b2], leaving k rows for the mark.
        const int t2 = below ? top : std::max(top, k), b2 = below ? std::min(bot, f.ch - 1 - k) : bot;
        for (int y = t2; y <= b2; ++y) {
            const int sy = top + (b2 > t2 ? (y - t2) * (bot - top) / (b2 - t2) : 0);
            for (int x = 0; x < f.cw; ++x) out[size_t(y * f.cw + x)] = at(x, sy);
        }
        std::vector<uint8_t> m(size_t(f.cw) * size_t(f.ch), 0);  // the mark's pixels
        const int band = below ? b2 + 1 : t2 - k, mid = left + right + 1 >> 1, inner = small ? 1 : k - 2;
        auto set = [&](int x, int r) {  // r: 0 = the mark's top inner row
            const int y = band + (small ? 0 : 1) + r;
            if (x >= 0 && x < f.cw && y >= 0 && y < f.ch) m[size_t(y * f.cw + x)] = 1;
        };
        const int q = std::max(1, (right - left + 1) / 4);
        for (int r = 0; r < inner; ++r) {
            const int lo = inner - 1 - r;  // (rows up from the mark's bottom)
            switch (a.mark) {
                case 'u': set(mid - q - 1, r), set(mid - q, r), set(mid + q - 1, r), set(mid + q, r); break;
                case 'a': set(mid - 1 + r + (inner == 1), r), set(mid + r + (inner == 1), r); break;
                case 'g': set(mid - r - (inner == 1), r), set(mid - 1 - r - (inner == 1) + 1, r); break;
                case 'c': if (inner == 1) set(mid - 1, r), set(mid + 1, r); else if (r == 0) set(mid, r); else set(mid - lo - 1, r), set(mid + lo + 1, r); break;
                case 't': for (int x = mid - 2; x <= mid + 1; ++x) if (inner == 1 || (r == 0) == (x == mid - 1 || x == mid + 1)) set(x, r); break;
                case 'd': if (r == 0) set(mid, r); else set(mid - 1, r), set(mid, r); break;
            }
        }
        for (int y = 0; y < f.ch; ++y)
            for (int x = 0; x < f.cw; ++x) {
                if (m[size_t(y * f.cw + x)]) { out[size_t(y * f.cw + x)] = fill; continue; }
                bool near = false;
                for (int dy = -1; dy <= 1 && !near; ++dy)
                    for (int dx = -1; dx <= 1 && !near; ++dx) {
                        const int xx = x + dx, yy = y + dy;
                        near = xx >= 0 && yy >= 0 && xx < f.cw && yy < f.ch && m[size_t(yy * f.cw + xx)];
                    }
                if (near && (out[size_t(y * f.cw + x)] >> 24) < 100) out[size_t(y * f.cw + x)] = outline;
            }
    }
    for (int y = 0; y < f.ch; ++y)
        for (int x = 0; x < f.cw; ++x) cell(slot, x, y) = out[size_t(y * f.cw + x)];
}

// A texture of the game's own files (media/<name>), level 0 as 0xAARRGGBB, rows as in memory: the texture-th one
// of an XPR bundle, if it is uncompressed 32-bit (A8R8G8B8, swizzled). Empty otherwise.
std::vector<uint32_t> game_texture(const char* name, int index, uint32_t& w, uint32_t& h) {
    const char* root = std::getenv("VC3_GAME_DIR");
    std::ifstream f(std::filesystem::path(root ? root : "work/fs") / "media" / name, std::ios::binary);
    std::vector<uint8_t> d((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t x = 0;
    while (x + 4 <= d.size() && std::memcmp(&d[x], "XPR0", 4)) ++x;
    if (x + 12 > d.size()) return {};
    auto u32 = [&](size_t o) { uint32_t v = 0; if (o + 4 <= d.size()) std::memcpy(&v, &d[o], 4); return v; };
    const uint32_t hdr = u32(x + 8);
    int n = 0;
    for (uint32_t o = 12; o + 20 <= hdr; o += 20) {
        const uint32_t common = u32(x + o), data = u32(x + o + 4), fmt = u32(x + o + 12);
        if (common == 0xFFFFFFFFu) break;
        if ((common & 0x00070000u) != 0x00040000u) continue;  // (textures only)
        if (n++ != index) continue;
        if (((fmt >> 8) & 0xFF) != 0x06) return {};
        w = 1u << ((fmt >> 20) & 15), h = 1u << ((fmt >> 24) & 15);
        const size_t base = x + hdr + data;
        if (base + size_t(w) * h * 4 > d.size()) return {};
        std::vector<uint32_t> out(size_t(w) * h);
        for (uint32_t i = 0; i < w * h; ++i) {  // (swizzled: the bits of x and y interleaved, x first)
            uint32_t xx = 0, yy = 0, j = i, sx = 0, sy = 0, mw = w, mh = h;
            while (mw > 1 || mh > 1) {
                if (mw > 1) xx |= (j & 1) << sx++, j >>= 1, mw >>= 1;
                if (mh > 1) yy |= (j & 1) << sy++, j >>= 1, mh >>= 1;
            }
            std::memcpy(&out[size_t(yy) * w + xx], &d[base + size_t(i) * 4], 4);
        }
        return out;
    }
    return {};
}


// A word in one of the game's bitmap fonts, packed tight as the game's own pictures of its words are (each letter's
// ink, outlines touching; a space 5), upright rows (top first), w x h: the font's cells are h rows. Accented letters as the slots.
// narrow: the share of each letter's columns left out (repeated ones, from the middle out: strokes keep their width,
// the insides get narrower, as the game's own narrower pictures of this font are drawn).
std::vector<uint32_t> font_word(const std::string& text, const FontTex& f, std::vector<uint32_t> atlas, uint32_t tw,
                                uint32_t th, int& w, float narrow = 0) {
    std::vector<std::pair<int, int>> cols;  // per letter: the cell's index and the ink's left..right
    std::vector<char> chars;
    char spare = '\\';
    for (uint32_t cp : codepoints(text)) {
        char ch = cp >= 0x20 && cp < 0x7F ? char(cp) : '?';
        if (cp == 0xDF || cp == 0x1E9E) { chars.push_back('S'); ch = 'S'; }
        else if (const Accent* a = cp >= 0x80 ? accent(cp) : nullptr) {
            paint_slot(atlas.data(), tw, th, f, spare, *a);
            ch = spare;
            spare = spare == '\\' ? '^' : spare == '^' ? '_' : spare == '_' ? '`' : spare == '`' ? '{' : spare == '{' ? '|' : spare == '|' ? '}' : '~';
        }
        chars.push_back(ch);
    }
    auto cell = [&](char ch, int x, int y) {
        const int i = ch - ' ', cx = (i & 15) * f.cw, cy = (i >> 4) * f.ch;
        return atlas[size_t(th - 1 - uint32_t(cy + y)) * tw + size_t(cx + x)];
    };
    // Each letter: the columns of its ink kept (upright rows), after leaving out repeated ones.
    std::vector<std::vector<int>> keep;
    w = 0;
    for (char ch : chars) {
        int l = f.cw, r = -1;
        if (ch != ' ')
            for (int y = 0; y < f.ch; ++y)
                for (int x = 0; x < f.cw; ++x)
                    if ((cell(ch, x, y) >> 24) > 40) l = std::min(l, x), r = std::max(r, x);
        std::vector<int> cols;
        for (int x = l; x <= r; ++x) cols.push_back(x);
        int drop = int(std::lround(narrow * float(cols.size())));
        auto same = [&](int a, int b) {
            for (int y = 0; y < f.ch; ++y) {
                const uint32_t p = cell(ch, a, y), q = cell(ch, b, y);
                if (((p >> 24) > 40) != ((q >> 24) > 40) || std::abs(int(p & 0xFF) - int(q & 0xFF)) > 40) return false;
            }
            return true;
        };
        while (drop > 0 && cols.size() > 3) {
            const int mid = int(cols.size()) / 2;
            int best = -1;
            for (int d = 0; d < int(cols.size()) && best < 0; ++d)
                for (const int i : {mid - d, mid + d})
                    if (i >= 2 && i < int(cols.size()) && same(cols[size_t(i)], cols[size_t(i - 1)]) &&
                        same(cols[size_t(i)], cols[size_t(i - 2)])) { best = i; break; }  // (runs of 3 or more: small details stay)
            if (best < 0) break;
            cols.erase(cols.begin() + best);
            --drop;
        }
        w += cols.empty() ? 5 : int(cols.size());
        keep.push_back(std::move(cols));
    }
    if (w <= 0) return {};
    std::vector<uint32_t> out(size_t(w) * size_t(f.ch), 0);
    int pen = 0;
    for (size_t i = 0; i < chars.size(); ++i) {
        if (keep[i].empty()) { pen += 5; continue; }
        for (int y = 0; y < f.ch; ++y)
            for (size_t k = 0; k < keep[i].size(); ++k)
                if (const uint32_t c = cell(chars[i], keep[i][k], y); (c >> 24) > 0) out[size_t(y) * size_t(w) + size_t(pen) + k] = c;
        pen += int(keep[i].size());
    }
    return out;
}

// The credits picture's lines, each 11 rows: the game's own blocky capitals (its 16x12 font), slanted, light grey
// with a black outline -- built from that font, so it looks as the game wrote it.
struct CreditLine { const char* key; int y0, max_w; };  // (rows y0..y0+10, x 0..max_w: the original's extent)
const CreditLine kCreditLines[] = {{"FREE_PLAY", 5, 120}, {"CREDITS", 17, 110}, {"INSERT_MORE_COINS", 29, 201},
                                   {"INSERT_COINS", 41, 146}, {"PRESS_START_BUTTON", 53, 214}};

void patch_credit_line(uint32_t* px, uint32_t tw, uint32_t th, const CreditLine& line, const std::string& word) {
    const int kY0 = line.y0, kY1 = line.y0 + 11, kMaxW = line.max_w;
    if (tw != 256 || th != 64) return;
    bool latin = true;  // (letters the game's font has, or can have with a mark painted on)
    for (const uint32_t cp : codepoints(word))
        if (cp != kBreak && !(cp >= 0x20 && cp < 0x7F) && cp != 0xDF && !(cp >= 0x80 && accent(cp))) latin = false;
    if (!latin) {  // Other scripts: our display letters in the same light grey, black outline and slant.
        const int h = kY1 - kY0, ih = h - 2;
        const float slant = 0.17f;
        const std::vector<uint8_t> m = word_mask(word, kMaxW - 2, ih, slant, 1.0f, true);
        if (m.empty()) return;
        for (int y = kY0 - 1; y < kY1; ++y)
            for (int x = 0; x < int(tw); ++x) px[size_t(y) * tw + size_t(x)] = 0;
        const int mw = kMaxW - 2;
        auto cov = [&](int x, int y) { return x < 0 || y < 0 || x >= mw || y >= ih ? 0 : int(m[size_t(y) * size_t(mw) + size_t(x)]); };
        for (int y = -1; y <= ih; ++y)
            for (int x = -1; x <= mw; ++x) {
                int edge = 0;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) edge = std::max(edge, cov(x + dx, y + dy));
                if (!edge) continue;
                uint32_t& d = px[size_t(kY0 + 1 + y) * tw + size_t(1 + x)];  // (top row first: this picture's lines are stored so)
                d = over(d, 0x000000, float(edge) / 255.0f);
                d = over(d, 0xE0E0E0, float(cov(x, y)) / 255.0f);
            }
        return;
    }
    uint32_t fw = 0, fh = 0;
    const std::vector<uint32_t> atlas = game_texture("spr_font.xts", 1, fw, fh);
    if (atlas.empty() || fw != 256 || fh != 128) return;
    const FontTex& f = kFontTexs[0];
    int w = 0;
    const std::vector<uint32_t> g = font_word(word, f, atlas, fw, fh, w, 0.22f);
    if (g.empty()) return;
    // The credits' letters are the font's, a row shorter (11 rows, outlines included: one row below the middle left
    // out), brighter (their light grey is 224 where the font's is 192) and slanted.
    const int h = kY1 - kY0, drop = f.ch / 2;
    const float slant = 0.17f;  // (as little as theirs: about 2 pixels over the height)
    const int lean = int(std::lround(slant * float(h - 1)));
    const float sx = std::min(1.0f, float(kMaxW - lean) / float(w));  // (squeezed only if too long)
    const int x0 = 1 + (kMaxW - lean - int(float(w) * sx)) / 2;  // (centred where the original was)
    for (int y = kY0 - 1; y < kY1; ++y)
        for (int x = 0; x < int(tw); ++x) px[size_t(y) * tw + size_t(x)] = 0;
    for (int y = 0; y < h; ++y) {
        const int sy = std::min(f.ch - 1, y < drop ? y : y + 1);
        const int shift = int(std::lround(slant * float(h - 1 - y)));
        for (int x = 0; x < int(float(w) * sx); ++x) {
            const uint32_t c = g[size_t(sy) * size_t(w) + size_t(std::min(w - 1, int(float(x) / sx)))];
            if (!(c >> 24)) continue;
            const int l = (int((c >> 16) & 0xFF) + int((c >> 8) & 0xFF) + int(c & 0xFF)) / 3;
            const int v = l >= 120 ? 224 : l < 60 ? 0 : (l - 60) * 224 / 60;  // (solid, as theirs: the font's soft edges firmed up)
            const int ox = x0 + x + shift;
            if (ox < int(tw)) px[size_t(kY1 - 1 - y) * tw + size_t(ox)] = std::min(c >> 24, 240u) << 24 | uint32_t(v) * 0x010101u;
        }
    }
}


// --- Phrases the game prints with its bitmap fonts: HOLD YOUR FIRE, PRESS START TO SKIP, the small PRESS START BUTTON and
// CONTINUE? lines. The fonts (spr_font tex1 slanted 16x12 cells, tex3 14x14) hold ASCII only and print each character
// one fixed cell further on, so a translation prints as font cells the game never uses (lowercase but x, a few
// symbols), painted in: Latin letters as the font's own (accented ones: the letter with its mark painted on), other
// scripts as the phrase drawn in the font's grey with its outline and cut into cell-wide strips.
struct PrintText { const char* english; const char* key; bool prefix; int font; };  // (font: kFontTexs' it's printed in)
const PrintText kPrintTexts[] = {{"HOLD YOUR FIRE", "HOLD_YOUR_FIRE", false, 1},
                                 {"PRESS START TO SKIP", "PRESS_START_TO_SKIP", false, 1},
                                 {"PRESS START BUTTON", "PRESS_START_BUTTON", false, 0},
                                 {"CONTINUE?", "CONTINUE", true, 0},  // (followed by the countdown)
                                 {"CREDIT(S)", "CREDITS", true, 0},   // (followed by the count)
                                 {"FREEPLAY", "FREE_PLAY", false, 0},
                                 {"INSERT COIN(S)", "INSERT_COINS", false, 0},
                                 {"INSERT MORE COIN(S)", "INSERT_MORE_COINS", false, 0}};
// (in runs side by side in the font picture: a phrase's cells in one run join without a seam when the picture is
// filtered; the single ones for accented letters)
const char* const kFreeRuns[] = {"`abcdefghijklmno", "pqrstuvw", "yz{|}~", "#$%&", ";<=>", "\\", "^"};
const int kFontIndex[2] = {1, 3};           // (kFontTexs' textures in spr_font.xts)
const float kFontSlant[2] = {0.15f, 0.0f};
std::map<std::string, std::string> g_print;                         // key -> the bytes printed instead
std::map<std::string, bool> g_print_strip;                          // key -> drawn as strips (one picture over its cells)
std::map<uint64_t, std::map<char, std::vector<uint32_t>>> g_cells;  // font -> cell -> its pixels (upright, cw x ch)

void prepare_prints() {
    g_print.clear();
    g_print_strip.clear();
    g_cells.clear();
    std::vector<uint32_t> atlas[2];
    uint32_t aw[2], ah[2];
    for (int i = 0; i < 2; ++i) {
        atlas[i] = game_texture("spr_font.xts", kFontIndex[i], aw[i], ah[i]);
        if (atlas[i].empty()) return;
    }
    auto cellpx = [&](int i, char chr, int x, int y) -> uint32_t& {
        const FontTex& f = kFontTexs[i];
        const int k = chr - ' ', cx = (k & 15) * f.cw, cy = (k >> 4) * f.ch;
        return atlas[i][size_t(ah[i] - 1 - uint32_t(cy + y)) * aw[i] + size_t(cx + x)];
    };
    auto keep_cell = [&](int i, char chr) {
        const FontTex& f = kFontTexs[i];
        std::vector<uint32_t>& c = g_cells[f.hash][chr];
        c.resize(size_t(f.cw) * size_t(f.ch));
        for (int y = 0; y < f.ch; ++y)
            for (int x = 0; x < f.cw; ++x) c[size_t(y * f.cw + x)] = cellpx(i, chr, x, y);
    };
    // Each font its own cells (its own picture): a phrase takes them in the font it's printed in.
    std::vector<std::string> pools[2] = {{std::begin(kFreeRuns), std::end(kFreeRuns)}, {std::begin(kFreeRuns), std::end(kFreeRuns)}};
    std::vector<std::string>* cur = nullptr;
    auto take = [&](size_t n) {  // (the smallest run it fits in; else across runs, the longest first)
        std::vector<std::string>& runs = *cur;
        std::string* best = nullptr;
        for (std::string& r : runs)
            if (r.size() >= n && (!best || r.size() < best->size())) best = &r;
        std::string out;
        if (best) {
            out = best->substr(0, n);
            best->erase(0, n);
            return out;
        }
        size_t left = 0;
        for (const std::string& r : runs) left += r.size();
        if (left < n) return out;
        std::sort(runs.begin(), runs.end(), [](const std::string& a, const std::string& b) { return a.size() > b.size(); });
        for (std::string& r : runs) {
            const size_t k = std::min(r.size(), n - out.size());
            out += r.substr(0, k);
            r.erase(0, k);
            if (out.size() == n) break;
        }
        return out;
    };
    std::map<uint32_t, char> accent_cell[2];
    for (const PrintText& t : kPrintTexts) {
        const auto it = g_words.find(t.key);
        if (it == g_words.end()) continue;
        cur = &pools[t.font];
        std::vector<uint32_t> cps = codepoints(it->second);
        cps.erase(std::remove(cps.begin(), cps.end(), kBreak), cps.end());
        bool latin = true;
        for (uint32_t& cp : cps) {
            if (cp >= 'a' && cp <= 'z') cp -= 32;
            if (!(cp >= 0x20 && cp < 0x7F) && cp != 0xDF && !(cp >= 0x80 && accent(cp))) latin = false;
        }
        std::string bytes;
        if (latin) {
            for (const uint32_t cp : cps) {
                if (cp < 0x7F) { bytes += char(cp); continue; }
                if (cp == 0xDF) { bytes += "SS"; continue; }
                const Accent* a = accent(cp);
                auto c = accent_cell[t.font].find(a->cp);
                if (c == accent_cell[t.font].end()) {
                    const std::string cell = take(1);
                    if (cell.empty()) { bytes.clear(); break; }
                    paint_slot(atlas[t.font].data(), aw[t.font], ah[t.font], kFontTexs[t.font], cell[0], *a);
                    keep_cell(t.font, cell[0]);
                    c = accent_cell[t.font].emplace(a->cp, cell[0]).first;
                }
                bytes += c->second;
            }
        } else {
            std::string text;
            for (const uint32_t cp : cps) {  // (back to UTF-8)
                if (cp < 0x80) text += char(cp);
                else if (cp < 0x800) text += char(0xC0 | cp >> 6), text += char(0x80 | (cp & 0x3F));
                else if (cp < 0x10000) text += char(0xE0 | cp >> 12), text += char(0x80 | (cp >> 6 & 0x3F)), text += char(0x80 | (cp & 0x3F));
                else text += char(0xF0 | cp >> 18), text += char(0x80 | (cp >> 12 & 0x3F)), text += char(0x80 | (cp >> 6 & 0x3F)), text += char(0x80 | (cp & 0x3F));
            }
            const float r = ink_ratio(text, true);
            if (r <= 0) continue;
            const FontTex& tf = kFontTexs[t.font];
            const float need = r * float(tf.ch - 2) + kFontSlant[t.font] * float(tf.ch - 2) + 3;
            size_t n = size_t(std::ceil(need / float(tf.cw)));
            {  // (no run that long: the longest one if the phrase squeezed by at most 15 % fits it -- no seam)
                size_t longest = 0;
                for (const std::string& r2 : *cur) longest = std::max(longest, r2.size());
                if (longest < n && float(longest) * float(tf.cw) >= need * 0.85f) n = longest;
            }
            const std::string cells = take(n);
            if (cells.empty()) continue;
            for (int i = t.font; i == t.font; ++i) {
                const FontTex& f = kFontTexs[i];
                // The font's own colours: its letters' fill (the brightest) and outline (the darkest), from its A.
                uint32_t fill = 0xFFFFFFFF, outline = 0xFF000000;
                int hi = -1, lo = 1000;
                for (int y = 0; y < f.ch; ++y)
                    for (int x = 0; x < f.cw; ++x) {
                        const uint32_t c = cellpx(i, 'A', x, y);
                        if ((c >> 24) < 200) continue;
                        const int l = int(c >> 16 & 0xFF) + int(c >> 8 & 0xFF) + int(c & 0xFF);
                        if (l > hi) hi = l, fill = c;
                        if (l < lo) lo = l, outline = c;
                    }
                const int sw = int(n) * f.cw, mw = sw - 2, mh = f.ch - 2;
                const std::vector<uint8_t> m = word_mask(text, mw, mh, kFontSlant[i], 1.0f, true);
                if (m.empty()) continue;
                auto cov = [&](int x, int y) { return x < 0 || y < 0 || x >= mw || y >= mh ? 0 : int(m[size_t(y) * size_t(mw) + size_t(x)]); };
                for (size_t k = 0; k < n; ++k) {
                    std::vector<uint32_t>& c = g_cells[f.hash][cells[k]];
                    c.assign(size_t(f.cw) * size_t(f.ch), 0);
                    for (int y = 0; y < f.ch; ++y)
                        for (int x = 0; x < f.cw; ++x) {
                            const int sx = int(k) * f.cw + x - 1, sy = y - 1;
                            int e = 0;
                            for (int dy = -1; dy <= 1; ++dy)
                                for (int dx = -1; dx <= 1; ++dx) e = std::max(e, cov(sx + dx, sy + dy));
                            if (!e) continue;
                            uint32_t d = over(0, outline & 0xFFFFFF, float(e) / 255.0f);
                            d = over(d, fill & 0xFFFFFF, float(cov(sx, sy)) / 255.0f);
                            c[size_t(y * f.cw + x)] = d;
                        }
                }
            }
            bytes = cells;
            g_print_strip[t.key] = true;
        }
        if (!bytes.empty()) g_print[t.key] = bytes;
        if (std::getenv("VC3_TRACE_PRINT"))
            std::fprintf(stderr, "[print] %s: %s\n", t.key, bytes.empty() ? "stays English (no room or no letters)" : (std::to_string(bytes.size()) + " cells").c_str());
    }
}

// Red panels with yellow text (the tutorial's, the reload hint): the text (yellow, its dark outline and shadow: on the
// panel everything else is full red) is painted over with the panel's own pattern from the same row (the grid repeats
// every 8 pixels), then the translation is written there, wrapped and as large as fits, yellow with a dark outline.
struct Panel {
    uint64_t hash;
    const char* key;
    int x0, y0, x1, y1;  // the panel's inside (texture rows as in memory)
    int max_px;          // the text's largest size
};
const Panel kPanels[] = {
    {0xfc3f0382ec427d0aull, "TUTORIAL_FIRE", 44, 6, 468, 58, 22},    // spr_tutorial_e: There's a dangerous threat...
    {0xccdf399ac44f10cbull, "TUTORIAL_FIRE", 44, 6, 468, 58, 22},    // spr_tutorial (Japanese)
    {0x5f779664e3c1b298ull, "TUTORIAL_PEDAL", 85, 12, 427, 52, 32},  // spr_tutorial_e: Step on the pedal!
    {0xfae4e3399d189caeull, "TUTORIAL_PEDAL", 85, 12, 427, 52, 32},  // spr_tutorial (Japanese)
    {0xc36861451039660dull, "RELOAD_HINT", 8, 5, 236, 35, 16},       // spr_common: Point the gun away from the screen!
    {0xc36861451039660dull, "RELOAD_HINT", 8, 48, 236, 79, 18},      // ... (Japanese, same texture)
};

void erase_text(uint32_t* px, uint32_t tw, const Panel& p) {
    const int w = p.x1 - p.x0, h = p.y1 - p.y0;
    std::vector<uint8_t> text(size_t(w) * size_t(h), 0), grown(text.size(), 0);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const uint32_t c = px[size_t(p.y0 + y) * tw + size_t(p.x0 + x)];
            const uint32_t a = c >> 24, r = (c >> 16) & 0xFF, g = (c >> 8) & 0xFF, b = c & 0xFF;
            // (the panel: full red, partly see-through, with lighter grid lines; borders pink but nearly opaque. Its faint
            // pinkish compression noise is no text: the letters' soft edge is caught by growing the text 2 pixels below)
            text[size_t(y) * size_t(w) + size_t(x)] = a > 100 && (r < 240 || (g > 100 && b < 100));
        }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const uint32_t c = px[size_t(p.y0 + y) * tw + size_t(p.x0 + x)];
            if (!text[size_t(y) * size_t(w) + size_t(x)] && ((c >> 8) & 0xFF) > 150 && (c & 0xFF) > 150) continue;  // (the pink border line stays)
            for (int dy = -2; dy <= 2; ++dy)
                for (int dx = -2; dx <= 2; ++dx) {
                    const int xx = x + dx, yy = y + dy;
                    if (xx >= 0 && yy >= 0 && xx < w && yy < h && text[size_t(yy) * size_t(w) + size_t(xx)]) grown[size_t(y) * size_t(w) + size_t(x)] = 1;
                }
        }
    // The panel's background repeats every 8 pixels both ways (its grid): one 8x8 tile, each place the median of the
    // panel's clean pixels there (only plain panel red: no letter edges, no compression noise), fills the text.
    std::array<uint32_t, 64> tile{};
    std::array<bool, 64> have{};
    for (int t = 0; t < 64; ++t) {
        std::vector<uint32_t> ch[4];
        for (int y = t / 8; y < h; y += 8) {
            const uint32_t* row = px + size_t(p.y0 + y) * tw + size_t(p.x0);
            for (int x = t % 8; x < w; x += 8)
                if (!grown[size_t(y) * size_t(w) + size_t(x)] && ((row[x] >> 8) & 0xFF) < 90 && ((row[x] >> 16) & 0xFF) > 150)
                    for (int k = 0; k < 4; ++k) ch[k].push_back((row[x] >> (8 * k)) & 0xFF);
        }
        if (ch[0].empty()) continue;
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            std::nth_element(ch[k].begin(), ch[k].begin() + long(ch[k].size() / 2), ch[k].end());
            v |= ch[k][ch[k].size() / 2] << (8 * k);
        }
        tile[size_t(t)] = v;
        have[size_t(t)] = true;
    }
    for (int y = 0; y < h; ++y) {
        uint32_t* row = px + size_t(p.y0 + y) * tw + size_t(p.x0);
        for (int x = 0; x < w; ++x)
            if (grown[size_t(y) * size_t(w) + size_t(x)]) {
                int t = (y % 8) * 8 + x % 8;
                if (!have[size_t(t)]) t = (y % 8) * 8 + (x + 1) % 8;  // (a place never seen clean: its neighbour)
                if (have[size_t(t)]) row[x] = tile[size_t(t)];
            }
    }
}

// Text laid out in a w x h box (upright rows): word-wrapped, centred, at the largest size up to max_px that fits
// (squeezed sideways at the smallest if still too wide). Empty if the font lacks a letter.
std::vector<uint8_t> text_block(const std::string& text, int w, int h, int max_px) {
    static stbtt_fontinfo font;
    static const bool ok = sizeof kSubtitleFont > 16 && stbtt_InitFont(&font, kSubtitleFont, 0);
    if (!ok || w <= 0 || h <= 0) return {};
    const std::vector<uint32_t> cps = codepoints(text);
    for (const uint32_t c : cps)
        if (c != ' ' && c != '\n' && c != kBreak && !stbtt_FindGlyphIndex(&font, int(c))) return {};
    int asc, desc, gap;
    stbtt_GetFontVMetrics(&font, &asc, &desc, &gap);
    auto width = [&](const std::vector<uint32_t>& l, float sc) {
        float v = 0;
        for (size_t i = 0; i < l.size(); ++i) {
            int adv, lsb;
            const int g = stbtt_FindGlyphIndex(&font, int(l[i]));
            stbtt_GetGlyphHMetrics(&font, g, &adv, &lsb);
            v += float(adv);
            if (i + 1 < l.size()) v += float(stbtt_GetGlyphKernAdvance(&font, g, stbtt_FindGlyphIndex(&font, int(l[i + 1]))));
        }
        return v * sc;
    };
    auto wrap = [&](float sc, float limit) {  // words onto lines of at most `limit` pixels (a long word stays whole)
        std::vector<std::vector<uint32_t>> lines(1);
        std::vector<uint32_t> word;
        bool sep = true;
        auto put = [&] {
            if (word.empty()) return;
            std::vector<uint32_t> t = lines.back();
            if (!t.empty() && sep) t.push_back(' ');
            t.insert(t.end(), word.begin(), word.end());
            if (!lines.back().empty() && width(t, sc) > limit) lines.push_back(word);
            else lines.back() = t;
            word.clear();
        };
        for (const uint32_t c : cps) {
            if (c == ' ') put(), sep = true;
            else if (c == kBreak) put(), sep = false;
            else if (c == '\n') put(), sep = true, lines.emplace_back();
            else word.push_back(c);
        }
        put();
        return lines;
    };
    float sc = 0, sx = 0;
    std::vector<std::vector<uint32_t>> lines;
    for (int px = max_px; px >= 8; --px) {
        sc = stbtt_ScaleForPixelHeight(&font, float(px));
        lines = wrap(sc, float(w));
        float widest = 0;
        for (const auto& l : lines) widest = std::max(widest, width(l, sc));
        const float lh = float(asc - desc) * sc;
        sx = sc;
        if (lh * float(lines.size()) <= float(h) && widest <= float(w)) break;
        if (px == 8) sx = sc * std::min(1.0f, float(w) / std::max(widest, 1.0f));
    }
    const float lh = float(asc - desc) * sc;
    std::vector<uint8_t> out(size_t(w) * size_t(h), 0), tmp;
    float top = (float(h) - lh * float(lines.size())) / 2;
    for (const auto& l : lines) {
        float pen = (float(w) - width(l, sx)) / 2;
        const float base = top + float(asc) * sc;
        for (size_t i = 0; i < l.size(); ++i) {
            const int g = stbtt_FindGlyphIndex(&font, int(l[i]));
            const float shift = pen - std::floor(pen);
            int bx0, by0, bx1, by1;
            stbtt_GetGlyphBitmapBoxSubpixel(&font, g, sx, sc, shift, 0, &bx0, &by0, &bx1, &by1);
            const int gw = bx1 - bx0, gh = by1 - by0;
            if (gw > 0 && gh > 0) {
                tmp.assign(size_t(gw) * size_t(gh), 0);
                stbtt_MakeGlyphBitmapSubpixel(&font, tmp.data(), gw, gh, gw, sx, sc, shift, 0, g);
                for (int y = 0; y < gh; ++y)
                    for (int x = 0; x < gw; ++x) {
                        const int X = int(std::floor(pen)) + bx0 + x, Y = int(std::lround(base)) + by0 + y;
                        if (X < 0 || Y < 0 || X >= w || Y >= h) continue;
                        uint8_t& d = out[size_t(Y) * size_t(w) + size_t(X)];
                        d = std::max(d, tmp[size_t(y) * size_t(gw) + size_t(x)]);
                    }
            }
            int adv, lsb;
            stbtt_GetGlyphHMetrics(&font, g, &adv, &lsb);
            pen += float(adv) * sx;
            if (i + 1 < l.size()) pen += float(stbtt_GetGlyphKernAdvance(&font, g, stbtt_FindGlyphIndex(&font, int(l[i + 1])))) * sx;
        }
        top += lh;
    }
    return out;
}

void patch_panel(uint32_t* px, uint32_t tw, uint32_t th, const Panel& p, const std::string& text) {
    if (p.x1 > int(tw) || p.y1 > int(th)) return;
    const int w = p.x1 - p.x0, h = p.y1 - p.y0, edge = p.max_px >= 24 ? 2 : 1;
    const std::vector<uint8_t> m = text_block(text, w - 2 * edge - 4, h - 2 * edge, p.max_px);
    if (m.empty()) return;
    erase_text(px, tw, p);
    const int mw = w - 2 * edge - 4, mh = h - 2 * edge;
    auto at = [&](int x, int y) { return x < 0 || y < 0 || x >= mw || y >= mh ? 0 : int(m[size_t(y) * size_t(mw) + size_t(x)]); };
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const int mx = x - edge - 2, my = y - edge;
            int o = 0;
            for (int dy = -edge; dy <= edge; ++dy)
                for (int dx = -edge; dx <= edge; ++dx) o = std::max(o, at(mx + dx, my + dy));
            if (!o) continue;
            uint32_t& d = px[size_t(p.y1 - 1 - y) * tw + size_t(p.x0 + x)];  // (upside down, as stored)
            d = over(d, 0x180400, float(o) / 255.0f);
            d = over(d, 0xFFFA00, float(at(mx, my)) / 255.0f);
        }
}

// --- Pictures with lines of text (how to play, ...): the text wiped off its panel and the translation laid out
// in the original's look. In a translation, {...} marks the words the original shows highlighted (in red).

// The panel under the text: its background repeats every pw x ph pixels (a grid), slowly getting lighter or
// darker from row to row. Each place of that tile takes the median of the box's pixels there (the text covers
// less than half of each), each row its own shift from the tile (from its pixels away from the text); pixels
// unlike the tile (the text and its soft edge: more opaque than `opaque`, or a colour further off than `thr`)
// are replaced. Box in upright pixels [x0, x1) x [y0, y1).
void erase_grid(uint32_t* px, uint32_t tw, uint32_t th, int x0, int y0, int x1, int y1, int pw, int ph, int thr, int opaque) {
    x0 = std::max(x0, 0), y0 = std::max(y0, 0), x1 = std::min(x1, int(tw)), y1 = std::min(y1, int(th));
    const int w = x1 - x0, h = y1 - y0;
    if (w <= 2 * pw || h <= 2 * ph) return;
    auto at = [&](int x, int y) -> uint32_t& { return px[size_t(int(th) - 1 - (y0 + y)) * tw + size_t(x0 + x)]; };
    auto chan = [](uint32_t c, int k) { return int((c >> (8 * k)) & 0xFF); };
    std::vector<std::array<int, 4>> tile(size_t(pw) * size_t(ph));
    std::vector<int> v;
    std::vector<uint8_t> text(size_t(w) * size_t(h), 0), grown(text.size(), 0);
    auto bg = [&](int x, int y, int k) { return tile[size_t(y % ph) * size_t(pw) + size_t(x % pw)][size_t(k)]; };
    // (twice: dense text can tip the first medians; the second takes only the pixels the first found to be panel)
    for (int pass = 0; pass < 2; ++pass) {
        for (int ty = 0; ty < ph; ++ty)
            for (int tx = 0; tx < pw; ++tx)
                for (int k = 0; k < 4; ++k) {
                    v.clear();
                    for (int y = ty; y < h; y += ph)
                        for (int x = tx; x < w; x += pw)
                            if (!pass || !text[size_t(y) * size_t(w) + size_t(x)]) v.push_back(chan(at(x, y), k));
                    if (v.empty()) continue;
                    std::nth_element(v.begin(), v.begin() + long(v.size() / 2), v.end());
                    tile[size_t(ty) * size_t(pw) + size_t(tx)][size_t(k)] = v[v.size() / 2];
                }
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const uint32_t c = at(x, y);
                int d = 0;
                for (int k = 0; k < 3; ++k) d = std::max(d, std::abs(chan(c, k) - bg(x, y, k)));
                text[size_t(y) * size_t(w) + size_t(x)] = d > thr || chan(c, 3) > opaque;
            }
    }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (text[size_t(y) * size_t(w) + size_t(x)])
                for (int dy = -2; dy <= 2; ++dy)
                    for (int dx = -2; dx <= 2; ++dx) {
                        const int xx = x + dx, yy = y + dy;
                        if (xx >= 0 && yy >= 0 && xx < w && yy < h) grown[size_t(yy) * size_t(w) + size_t(xx)] = 1;
                    }
    for (int y = 0; y < h; ++y) {
        int shift[4] = {0, 0, 0, 0};
        for (int k = 0; k < 4; ++k) {
            v.clear();
            for (int x = 0; x < w; ++x)
                if (!grown[size_t(y) * size_t(w) + size_t(x)]) v.push_back(chan(at(x, y), k) - bg(x, y, k));
            if (v.size() > 8) {
                std::nth_element(v.begin(), v.begin() + long(v.size() / 2), v.end());
                shift[k] = v[v.size() / 2];
            }
        }
        for (int x = 0; x < w; ++x)
            if (grown[size_t(y) * size_t(w) + size_t(x)]) {
                uint32_t c = 0;
                for (int k = 0; k < 4; ++k) c |= uint32_t(std::clamp(bg(x, y, k) + shift[k], 0, 255)) << (8 * k);
                at(x, y) = c;
            }
    }
}

struct TextLook {
    bool bold_font;     // Noto Sans Bold (else Regular)
    float px, pitch;    // letter size (pixels per em) and line distance, at most (smaller when the text needs it)
    float stretch;      // letters this much wider than the font's
    float track;        // extra pixels between letters
    float embolden;     // letters drawn this many pixels wider (thicker strokes)
    int align;          // 0: the lines start together, the block centred; 1: each line centred; 2: from the left
};

// Text laid out in w x h (upright): coverage, and which of it is highlighted. Lines break at \n and where
// too wide; the text shrinks (down to 70 %, then squeezed sideways) until it fits.
struct Ink { std::vector<uint8_t> cov, hi; };
Ink lay_out(const std::string& text, int w, int h, const TextLook& L) {
    static stbtt_fontinfo regular, bold;
    static const bool ok_r = sizeof kSubtitleFontRegular > 16 && stbtt_InitFont(&regular, kSubtitleFontRegular, 0);
    static const bool ok_b = sizeof kSubtitleFont > 16 && stbtt_InitFont(&bold, kSubtitleFont, 0);
    stbtt_fontinfo& font = L.bold_font ? bold : regular;
    if (!(L.bold_font ? ok_b : ok_r) || w <= 0 || h <= 0) return {};
    struct Ch { uint32_t cp; bool hi; };
    std::vector<std::vector<Ch>> paras(1);
    bool hi = false;
    for (const uint32_t c : codepoints(text)) {
        if (c == '{') hi = true;
        else if (c == '}') hi = false;
        else if (c == '\n') paras.emplace_back();
        else {
            if (c != ' ' && c != kBreak && !stbtt_FindGlyphIndex(&font, int(c))) return {};
            paras.back().push_back({c, hi});
        }
    }
    int asc, desc, gap, cx0, cy0, cx1, cy1;
    stbtt_GetFontVMetrics(&font, &asc, &desc, &gap);
    if (!stbtt_GetCodepointBox(&font, 'H', &cx0, &cy0, &cx1, &cy1)) cy1 = asc * 7 / 10;
    auto width = [&](const std::vector<Ch>& l, float sc, float sx) {
        float v = 0;
        for (size_t i = 0; i < l.size(); ++i) {
            int adv, lsb;
            const int g = stbtt_FindGlyphIndex(&font, int(l[i].cp));
            stbtt_GetGlyphHMetrics(&font, g, &adv, &lsb);
            v += float(adv) * sc * sx + L.track;
            if (i + 1 < l.size()) v += float(stbtt_GetGlyphKernAdvance(&font, g, stbtt_FindGlyphIndex(&font, int(l[i + 1].cp)))) * sc * sx;
        }
        return l.empty() ? 0.0f : v - L.track + L.embolden;
    };
    auto wrap = [&](float sc, float sx, bool breaks) {
        std::vector<std::vector<Ch>> lines;
        if (!breaks) {  // (as written: without the break marks)
            for (const auto& para : paras) {
                lines.emplace_back();
                for (const Ch& c : para)
                    if (c.cp != kBreak) lines.back().push_back(c);
            }
            return lines;
        }
        for (const auto& para : paras) {
            lines.emplace_back();
            std::vector<Ch> word;
            bool sep = true;
            auto put = [&] {
                if (word.empty()) return;
                std::vector<Ch> t = lines.back();
                if (!t.empty() && sep) t.push_back({' ', false});
                t.insert(t.end(), word.begin(), word.end());
                if (!lines.back().empty() && width(t, sc, sx) > float(w)) lines.push_back(word);
                else lines.back() = t;
                word.clear();
            };
            for (const Ch& c : para) {
                if (c.cp == ' ') put(), sep = true;
                else if (c.cp == kBreak) put(), sep = false;
                else word.push_back(c);
            }
            put();
        }
        return lines;
    };
    // (first the lines as written, a little smaller if needed; then with more breaks, down to 70 %; then squeezed)
    float scale = 1, sx = L.stretch, sc = 0;  // (px: the em, as font sizes go)
    std::vector<std::vector<Ch>> lines;
    for (bool breaks = false;; scale -= 0.03f) {
        if (!breaks && scale < 0.88f) breaks = true, scale = 1;
        sc = stbtt_ScaleForMappingEmToPixels(&font, L.px * scale);
        lines = wrap(sc, sx, breaks);
        float widest = 0;
        for (const auto& l : lines) widest = std::max(widest, width(l, sc, sx));
        const float tall = L.pitch * scale * float(lines.size() - 1) + float(cy1 - desc) * sc;
        if ((widest <= float(w) && tall <= float(h)) || scale < 0.72f) {
            if (widest > float(w)) {  // (still too wide: squeezed sideways)
                sx *= float(w) / widest;
                lines = wrap(sc, sx, breaks);
            }
            break;
        }
    }
    Ink ink{std::vector<uint8_t>(size_t(w) * size_t(h), 0), std::vector<uint8_t>(size_t(w) * size_t(h), 0)};
    const float pitch = L.pitch * scale, cap = float(cy1) * sc;
    float widest = 0;
    for (const auto& l : lines) widest = std::max(widest, width(l, sc, sx));
    // (centred on the capitals' height: from the first line's capital tops to the last line's baseline)
    float base = (float(h) - (pitch * float(lines.size() - 1) + cap)) / 2 + cap;
    std::vector<uint8_t> tmp;
    for (const auto& l : lines) {
        float pen = L.align == 1 ? (float(w) - width(l, sc, sx)) / 2 : L.align == 2 ? 0.0f : (float(w) - widest) / 2;
        for (size_t i = 0; i < l.size(); ++i) {
            const int g = stbtt_FindGlyphIndex(&font, int(l[i].cp));
            for (float e = 0; e <= L.embolden + 0.01f; e += 0.5f) {
                const float gx = pen + e, shift = gx - std::floor(gx);
                int bx0, by0, bx1, by1;
                stbtt_GetGlyphBitmapBoxSubpixel(&font, g, sc * sx, sc, shift, 0, &bx0, &by0, &bx1, &by1);
                const int gw = bx1 - bx0, gh = by1 - by0;
                if (gw <= 0 || gh <= 0) break;
                tmp.assign(size_t(gw) * size_t(gh), 0);
                stbtt_MakeGlyphBitmapSubpixel(&font, tmp.data(), gw, gh, gw, sc * sx, sc, shift, 0, g);
                for (int y = 0; y < gh; ++y)
                    for (int x = 0; x < gw; ++x) {
                        const int X = int(std::floor(gx)) + bx0 + x, Y = int(std::lround(base)) + by0 + y;
                        if (X < 0 || Y < 0 || X >= w || Y >= h) continue;
                        const uint8_t a = tmp[size_t(y) * size_t(gw) + size_t(x)];
                        uint8_t& d = ink.cov[size_t(Y) * size_t(w) + size_t(X)];
                        d = std::max(d, a);
                        if (l[i].hi && a) ink.hi[size_t(Y) * size_t(w) + size_t(X)] = 255;
                    }
            }
            int adv, lsb;
            stbtt_GetGlyphHMetrics(&font, g, &adv, &lsb);
            pen += float(adv) * sc * sx + L.track;
            if (i + 1 < l.size()) pen += float(stbtt_GetGlyphKernAdvance(&font, g, stbtt_FindGlyphIndex(&font, int(l[i + 1].cp)))) * sc * sx;
        }
        base += pitch;
    }
    return ink;
}

// The ink drawn at upright (x0, y0): an outline `edge_r` pixels round it, then the letters (highlighted ones
// in `hi_fill`).
void draw_ink(uint32_t* px, uint32_t tw, uint32_t th, int x0, int y0, int w, int h, const Ink& k, uint32_t fill,
              uint32_t hi_fill, uint32_t edge, int edge_r) {
    if (k.cov.empty()) return;
    auto cov = [&](int x, int y) { return x < 0 || y < 0 || x >= w || y >= h ? 0 : int(k.cov[size_t(y) * size_t(w) + size_t(x)]); };
    for (int y = -edge_r; y < h + edge_r; ++y)
        for (int x = -edge_r; x < w + edge_r; ++x) {
            const int X = x0 + x, Y = y0 + y;
            if (X < 0 || Y < 0 || X >= int(tw) || Y >= int(th)) continue;
            int o = 0;
            for (int dy = -edge_r; dy <= edge_r; ++dy)
                for (int dx = -edge_r; dx <= edge_r; ++dx)
                    if (dx * dx + dy * dy <= edge_r * edge_r + edge_r) o = std::max(o, cov(x + dx, y + dy));
            if (!o) continue;
            uint32_t& d = px[size_t(int(th) - 1 - Y) * tw + size_t(X)];  // (upside down, as stored)
            d = over(d, edge, float(o) / 255.0f);
            const int c = cov(x, y);
            if (c) d = over(d, x >= 0 && y >= 0 && x < w && y < h && k.hi[size_t(y) * size_t(w) + size_t(x)] ? hi_fill : fill, float(c) / 255.0f);
        }
}

// A soft glow round the ink: `colour`, `strength` at the letters fading out over `r` pixels.
void glow_ink(uint32_t* px, uint32_t tw, uint32_t th, int x0, int y0, int w, int h, const Ink& k, uint32_t colour, int r, float strength) {
    if (k.cov.empty()) return;
    auto cov = [&](int x, int y) { return x < 0 || y < 0 || x >= w || y >= h ? 0 : int(k.cov[size_t(y) * size_t(w) + size_t(x)]); };
    for (int y = -r; y < h + r; ++y)
        for (int x = -r; x < w + r; ++x) {
            const int X = x0 + x, Y = y0 + y;
            if (X < 0 || Y < 0 || X >= int(tw) || Y >= int(th)) continue;
            float g = 0;
            for (int dy = -r; dy <= r; ++dy)
                for (int dx = -r; dx <= r; ++dx) {
                    const float d = std::sqrt(float(dx * dx + dy * dy));
                    if (d <= float(r)) g = std::max(g, float(cov(x + dx, y + dy)) / 255.0f * (1 - d / float(r + 1)));
                }
            if (g > 0) {
                uint32_t& d = px[size_t(int(th) - 1 - Y) * tw + size_t(X)];
                d = over(d, colour, g * strength);
            }
        }
}

// Everything in the box made fully see-through (text on nothing: lines of text by themselves).
void clear_box(uint32_t* px, uint32_t tw, uint32_t th, int x0, int y0, int x1, int y1) {
    for (int y = std::max(y0, 0); y < std::min(y1, int(th)); ++y)
        for (int x = std::max(x0, 0); x < std::min(x1, int(tw)); ++x) px[size_t(int(th) - 1 - y) * tw + size_t(x)] = 0;
}

enum class Look { HowTo, HowToTab, Calibration, Strip, SmallLines, QtePanel };
struct Pic {
    uint64_t hash;
    const char* key;
    int x0, y0, x1, y1;  // the text's box, upright
    Look look;
};
// spr_explain_e (how to play): blue panels with white text (some words red) and red title tabs with yellow text.
// (E-S Attack and E-S Mode, the tabs of textures 4 and 12, stay as they are, as in the Japanese version.)
const Pic kPics[] = {
    {0xf6df9c099d0f66beull, "HOWTO_00", 44, 6, 468, 58, Look::HowTo},
    {0x20d99ca48942a165ull, "HOWTO_01", 44, 6, 468, 58, Look::HowTo},
    {0xf4aad0f7f42d59a4ull, "HOWTO_02", 190, 6, 468, 122, Look::HowTo},
    {0x8651b1cb151b93deull, "HOWTO_03", 44, 6, 468, 58, Look::HowTo},
    {0x29e2e9ea9e1990b7ull, "HOWTO_05", 44, 20, 468, 108, Look::HowTo},
    {0x7cace4fab2670910ull, "HOWTO_06", 44, 20, 468, 108, Look::HowTo},
    {0xe7c9f1876cb57604ull, "HOWTO_07", 44, 20, 468, 108, Look::HowTo},
    {0x708d1df02fc89c11ull, "HOWTO_08", 44, 20, 468, 108, Look::HowTo},
    {0xdb570023a4756280ull, "HOWTO_09", 44, 20, 468, 108, Look::HowTo},
    {0x164c2e2778c6e22cull, "HOWTO_10", 44, 20, 468, 108, Look::HowTo},
    {0x5a8e1fb4a5960b30ull, "HOWTO_11", 44, 20, 468, 108, Look::HowTo},
    {0x3a6d1866aeeda824ull, "HOWTO_13", 44, 6, 468, 58, Look::HowTo},
    {0x1b36335069be025dull, "HOWTO_14", 44, 6, 468, 58, Look::HowTo},
    {0x0044a5f2a0d06a8eull, "HOWTO_15", 44, 6, 468, 58, Look::HowTo},
    {0xbfb4ad8244f5fe8aull, "HOWTO_16", 30, 16, 226, 50, Look::HowToTab},
    {0x8935983c526c93baull, "HOWTO_17", 10, 6, 246, 58, Look::HowTo},
    {0x6901de37d49bbce4ull, "HOWTO_18", 10, 6, 246, 58, Look::HowTo},
    {0x1fc9488c0f40acbaull, "HOWTO_19", 10, 6, 246, 58, Look::HowTo},
    {0xebca88825b33497aull, "HOWTO_20", 30, 16, 226, 50, Look::HowToTab},
    {0xb03c3c7bc54903b0ull, "HOWTO_21", 44, 6, 468, 58, Look::HowTo},
    {0x3694f8e16b087d7full, "HOWTO_22", 44, 6, 468, 58, Look::HowTo},
    {0x66af4994c864f01eull, "HOWTO_23", 44, 6, 468, 58, Look::HowTo},
    {0xa2ce26a144945bf0ull, "HOWTO_24", 30, 16, 226, 50, Look::HowToTab},
    {0x878798efa0ff31c4ull, "HOWTO_25", 44, 6, 468, 58, Look::HowTo},
    {0x7ce14a087ebd259full, "HOWTO_26", 44, 6, 468, 58, Look::HowTo},
    {0xd0bf49c533291c9dull, "HOWTO_27", 44, 6, 468, 58, Look::HowTo},
    {0xbe6c2d55d3c5ac91ull, "HOWTO_28", 44, 6, 468, 58, Look::HowTo},
    {0xb14a343834f5e6c4ull, "HOWTO_29", 44, 6, 468, 58, Look::HowTo},
    {0xd741d003b1e86eb6ull, "HOWTO_30", 44, 6, 468, 58, Look::HowTo},
    {0x91c4d4ff8b9d9587ull, "HOWTO_31", 44, 6, 468, 58, Look::HowTo},
    {0xae0a26e56b6e85d7ull, "HOWTO_32", 44, 6, 468, 58, Look::HowTo},
    {0x9358559ebc31eee7ull, "HOWTO_33", 44, 6, 468, 58, Look::HowTo},
    {0x9394485f4c7e4861ull, "HOWTO_34", 30, 16, 226, 50, Look::HowToTab},
    // spr_calibration: the gun calibration screen's panel (title and, below it, CALIB_HINT)
    {0x409ebfb5164c0fcdull, "CALIB_TITLE", 14, 34, 498, 94, Look::Calibration},
    // spr_advertise (attract mode): how to get to the calibration
    {0x20bee3467022dd25ull, "CALIB_ATTRACT", 0, 0, 1024, 32, Look::Strip},
    // spr_ranking (name entry): how to pick the letters (two lines)
    {0xae55f1ca1e23a962ull, "NAME_ENTRY", 0, 0, 512, 28, Look::SmallLines},
    // spr_common: the QTE panel's two red bars (only ever Japanese in the game)
    {0x34723d74c38f4f47ull, "QTE_1", 8, 93, 504, 134, Look::QtePanel},
    {0x34723d74c38f4f47ull, "QTE_2", 8, 145, 504, 185, Look::QtePanel},
};

void patch_pic(uint32_t* px, uint32_t tw, uint32_t th, const Pic& p, const std::string& text) {
    if (p.x1 > int(tw) || p.y1 > int(th)) return;
    const int w = p.x1 - p.x0, h = p.y1 - p.y0;
    switch (p.look) {
    case Look::HowTo: {  // (measured: letters 15 pixels tall, 22 apart, light grey with a 2-pixel black edge)
        const Ink k = lay_out(text, w - 4, h - 4, {false, 19.5f, 22, 1.12f, 1.2f, 0.5f, 0});
        if (k.cov.empty()) return;
        erase_grid(px, tw, th, p.x0, p.y0, p.x1, p.y1, 9, 3, 55, 185);
        draw_ink(px, tw, th, p.x0 + 2, p.y0 + 2, w - 4, h - 4, k, 0xC8C8C8, 0xF00000, 0x000000, 2);
        break;
    }
    case Look::HowToTab: {  // (bold yellow with a dark red edge, on the tab's red grid; its arrows at both ends stay)
        const Ink k = lay_out(text, w - 4, h - 8, {true, 24, 24, 1.0f, 0.5f, 0.0f, 1});
        if (k.cov.empty()) return;
        erase_grid(px, tw, th, p.x0, p.y0, p.x1, p.y1, 9, 3, 50, 256);
        draw_ink(px, tw, th, p.x0 + 2, p.y0 + 4, w - 4, h - 8, k, 0xFFF66A, 0xFFF66A, 0x5A0808, 2);
        break;
    }
    case Look::Calibration: {  // (white on the panel's faint white, a pale yellow glow; below: white with a navy edge)
        const auto hint = g_words.find("CALIB_HINT");
        const Ink t = lay_out(text, w - 12, 30, {true, 25, 26, 0.86f, 0.3f, 0.0f, 1});
        const Ink b = hint == g_words.end() ? Ink{} : lay_out(hint->second, w - 12, 18, {true, 16.5f, 18, 1.0f, 0.6f, 0.0f, 1});
        if (t.cov.empty()) return;
        erase_grid(px, tw, th, p.x0, p.y0, p.x1, p.y1, 1, 1, 6, 67);
        glow_ink(px, tw, th, p.x0 + 6, p.y0 + 6, w - 12, 30, t, 0xFFF8C0, 9, 0.3f);
        draw_ink(px, tw, th, p.x0 + 6, p.y0 + 6, w - 12, 30, t, 0xFFFFFC, 0xFFFFFC, 0xFFFFFC, 0);
        if (!b.cov.empty()) draw_ink(px, tw, th, p.x0 + 6, p.y0 + 38, w - 12, 18, b, 0xE7E9EC, 0xE7E9EC, 0x0E2340, 2);
        break;
    }
    case Look::Strip: {  // (grey letters with a black edge, on nothing)
        const Ink k = lay_out(text, w - 4, h - 4, {false, 21, 22, 0.86f, 0.3f, 0.8f, 1});
        if (k.cov.empty()) return;
        clear_box(px, tw, th, p.x0, p.y0, p.x1, p.y1);
        draw_ink(px, tw, th, p.x0 + 2, p.y0 + 2, w - 4, h - 4, k, 0xC5C6C5, 0xC5C6C5, 0x000000, 2);
        break;
    }
    case Look::SmallLines: {  // (small white lines, from the left, on nothing)
        const Ink k = lay_out(text, w - 2, h, {false, 13.5f, 14, 1.0f, 1.0f, 0.5f, 2});
        if (k.cov.empty()) return;
        clear_box(px, tw, th, p.x0, p.y0, p.x1, p.y1);
        draw_ink(px, tw, th, p.x0 + 1, p.y0, w - 2, h, k, 0xFFFFFF, 0xFFFFFF, 0xFFFFFF, 0);
        break;
    }
    case Look::QtePanel: {  // (big bold yellow with a dark edge, on the bar's red grid)
        const Ink k = lay_out(text, w - 16, h - 4, {true, 30, 30, 1.0f, 0.5f, 0.0f, 1});
        if (k.cov.empty()) return;
        erase_grid(px, tw, th, p.x0, p.y0, p.x1, p.y1, 9, 1, 50, 256);
        draw_ink(px, tw, th, p.x0 + 8, p.y0 + 2, w - 16, h - 4, k, 0xFFFF00, 0xFFFF00, 0x100400, 2);
        break;
    }
    }
}

}  // namespace

void self_test() {
    const char* dir = std::getenv("VC3_PATCH_TEST");
    if (!dir || !*dir) return;
    // (testing) VC3_PATCH_TEST=<folder>: each <hash>.raw there ("w h\n", then the decoded pixels as the renderer
    // has them: 0xAARRGGBB, bottom row first) repainted as the renderer would, written to work/captures/, then exit.
    std::error_code ec;
    int n = 0;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        if (e.path().extension() != ".raw") continue;
        const uint64_t hash = std::strtoull(e.path().stem().string().c_str(), nullptr, 16);
        std::ifstream f(e.path(), std::ios::binary);
        uint32_t w = 0, h = 0;
        f >> w >> h;
        f.get();
        if (!f || !w || !h || w > 4096 || h > 4096) continue;
        std::vector<uint32_t> px(size_t(w) * h);
        f.read(reinterpret_cast<char*>(px.data()), std::streamsize(px.size() * 4));
        if (!f || !patches(hash)) continue;
        patch(hash, w, h, px.data());
        ++n;
    }
    std::fprintf(stderr, "[subtitles] patch test: %d pictures repainted (work/captures/word_*.ppm)\n", n);
    std::exit(0);
}

bool patches(uint64_t hash) {
    if (hash == kReloadAtlas && g_words.count("RELOAD")) return true;
    if (hash == kCreditsTex)
        for (const CreditLine& l : kCreditLines)
            if (g_words.count(l.key)) return true;
    if (const auto it = g_cells.find(hash); it != g_cells.end() && !it->second.empty()) return true;
    for (const Neon& n : kNeons)
        if (hash == n.hash && g_words.count(n.key)) return true;
    for (const Panel& p : kPanels)
        if (p.hash == hash && g_words.count(p.key)) return true;
    for (const Pic& p : kPics)
        if (p.hash == hash && g_words.count(p.key)) return true;
    return false;
}

void patch(uint64_t hash, uint32_t w, uint32_t h, uint32_t* px) {
    if (hash == kReloadAtlas)
        if (const auto it = g_words.find("RELOAD"); it != g_words.end()) patch_reload(px, w, h, it->second);
    if (hash == kCreditsTex)
        for (const CreditLine& l : kCreditLines)
            if (const auto it = g_words.find(l.key); it != g_words.end()) patch_credit_line(px, w, h, l, it->second);
    if (const auto it = g_cells.find(hash); it != g_cells.end())  // (a font: the printed phrases' cells)
        for (const FontTex& f : kFontTexs)
            if (f.hash == hash)
                for (const auto& [chr, c] : it->second) {
                    const int k = chr - ' ', cx = (k & 15) * f.cw, cy = (k >> 4) * f.ch;
                    if (cx + f.cw > int(w) || cy + f.ch > int(h)) continue;
                    for (int y = 0; y < f.ch; ++y)
                        for (int x = 0; x < f.cw; ++x) px[size_t(h - 1 - uint32_t(cy + y)) * w + size_t(cx + x)] = c[size_t(y * f.cw + x)];
                }
    for (const Neon& n : kNeons)
        if (n.hash == hash)
            if (const auto it = g_words.find(n.key); it != g_words.end()) patch_neon(px, w, h, n, it->second);
    for (const Panel& p : kPanels)
        if (p.hash == hash)
            if (const auto it = g_words.find(p.key); it != g_words.end()) patch_panel(px, w, h, p, it->second);
    for (const Pic& p : kPics)
        if (p.hash == hash)
            if (const auto it = g_words.find(p.key); it != g_words.end()) patch_pic(px, w, h, p, it->second);
    if (std::getenv("VC3_TRACE_SUBTITLES") || std::getenv("VC3_PATCH_TEST")) {  // (testing) the repainted picture, the right way up, on grey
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

void guest_print(Cpu& c) {
    // The formatted text: a NUL-ended buffer of 256 bytes at [esp+0x10] (leading bytes below ' ' are colour codes).
    const uint32_t buf = c.esp + 0x10;
    char text[256];
    size_t n = 0;
    for (; n < 255; ++n)
        if (!(text[n] = char(rd<uint8_t>(buf + uint32_t(n))))) break;
    text[n] = 0;
    // VC3_TRACE_PRINT (testing): every new string once, with the font texture in use ([0x52FE28]).
    if (static const bool tr = std::getenv("VC3_TRACE_PRINT") != nullptr; tr) {
        static std::set<std::string> seen;
        if (seen.insert(text).second) {
            std::string shown;
            for (size_t i = 0; i < n; ++i) {
                const uint8_t b = uint8_t(text[i]);
                if (b < 0x20 || b >= 0x7F) { char h[8]; std::snprintf(h, sizeof h, "<%02x>", b); shown += h; }
                else shown += char(b);
            }
            std::fprintf(stderr, "[print] font %08x: \"%s\"\n", rd<uint32_t>(0x0052FE28), shown.c_str());
        }
    }
    // A phrase with a translation: its font cells instead (not in netplay: both games' memory must stay alike).
    if (g_print.empty() || netplay::in_game()) return;
    size_t p = 0;
    while (p < n && uint8_t(text[p]) < 0x20) ++p;
    for (const PrintText& t : kPrintTexts) {
        const size_t len = std::strlen(t.english);
        if (t.prefix ? std::strncmp(text + p, t.english, len) : std::strcmp(text + p, t.english)) continue;
        const auto it = g_print.find(t.key);
        if (it == g_print.end()) return;
        const std::string out = std::string(text, p) + it->second + (t.prefix ? std::string(text + p + len) : std::string());
        const size_t m = std::min<size_t>(out.size(), 255);
        for (size_t i = 0; i < m; ++i) wr<uint8_t>(buf + uint32_t(i), uint8_t(out[i]));
        wr<uint8_t>(buf + uint32_t(m), 0);
        // A strip phrase: no letter spacing between its cells (they're one picture), the start moved right by half the
        // room that saves (the game centred it with the spacing). Back after the print (guest_print_done).
        if (g_print_strip.count(t.key)) {
            constexpr uint32_t kSpacing = 0x0052FE4C, kCursorX = 0x0052FE38;
            const float sp = rd<float>(kSpacing);
            if (sp != 0) {
                g_saved_spacing = rd<uint32_t>(kSpacing);
                g_spacing_saved = true;
                wr<float>(kSpacing, 0.0f);
                const int16_t x = int16_t(rd<uint16_t>(kCursorX));
                wr<uint16_t>(kCursorX, uint16_t(int16_t(x + int(std::lround(sp * float(it->second.size()) / 2)))));
            }
        }
        return;
    }
}

void guest_print_done() {
    if (!g_spacing_saved) return;
    wr<uint32_t>(0x0052FE4C, g_saved_spacing);
    g_spacing_saved = false;
}

}  // namespace vc3::subtitles
