#include "i18n.h"

#include <SDL3/SDL.h>
#include <imgui.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string_view>
#include <unordered_map>

namespace vc3::i18n {

namespace {
struct Entry { const char* en; const char* tr; };
const Entry kDe[] = {
#include "i18n/de.inc"
    {nullptr, nullptr}};
const Entry kFr[] = {
#include "i18n/fr.inc"
    {nullptr, nullptr}};
const Entry kEs[] = {
#include "i18n/es.inc"
    {nullptr, nullptr}};
const Entry kIt[] = {
#include "i18n/it.inc"
    {nullptr, nullptr}};
const Entry kJa[] = {
#include "i18n/ja.inc"
    {nullptr, nullptr}};

Lang g_lang = Lang::kEn;
std::unordered_map<std::string_view, const char*> g_table;  // English -> this language
std::unordered_map<std::string, std::string> g_suffixed;     // "text##id" -> "translation##id" (stable storage)

template <size_t N>
void load(const Entry (&t)[N]) {
    for (const Entry& e : t)
        if (e.en && e.tr && *e.tr) g_table.emplace(e.en, e.tr);
}

Lang system_language() {
    int n = 0;
    Lang l = Lang::kEn;
    if (SDL_Locale** locs = SDL_GetPreferredLocales(&n)) {
        for (int i = 0; i < n && locs[i]; ++i) {
            const char* c = locs[i]->language;
            if (!c) continue;
            if (!std::strcmp(c, "en")) break;
            if (!std::strcmp(c, "de")) { l = Lang::kDe; break; }
            if (!std::strcmp(c, "fr")) { l = Lang::kFr; break; }
            if (!std::strcmp(c, "es")) { l = Lang::kEs; break; }
            if (!std::strcmp(c, "it")) { l = Lang::kIt; break; }
            if (!std::strcmp(c, "ja")) { l = Lang::kJa; break; }
        }
        SDL_free(locs);
    }
    return l;
}
}  // namespace

void set_language(const std::string& c) {
    static std::string last = "\x01";
    if (c == last) return;  // (cheap to call every frame)
    last = c;
    Lang l = Lang::kEn;
    if (c == "de") l = Lang::kDe;
    else if (c == "fr") l = Lang::kFr;
    else if (c == "es") l = Lang::kEs;
    else if (c == "it") l = Lang::kIt;
    else if (c == "ja") l = Lang::kJa;
    else if (c != "en") l = system_language();  // ("auto" or anything else)
    g_lang = l;
    g_table.clear();
    g_suffixed.clear();
    switch (l) {
        case Lang::kDe: load(kDe); break;
        case Lang::kFr: load(kFr); break;
        case Lang::kEs: load(kEs); break;
        case Lang::kIt: load(kIt); break;
        case Lang::kJa: load(kJa); break;
        case Lang::kEn: break;
    }
}

Lang language() { return g_lang; }

const char* code() {
    switch (g_lang) {
        case Lang::kDe: return "de";
        case Lang::kFr: return "fr";
        case Lang::kEs: return "es";
        case Lang::kIt: return "it";
        case Lang::kJa: return "ja";
        case Lang::kEn: break;
    }
    return "en";
}

const char* tr(const char* en) {
    // The language list's 日本語 without a Japanese font (it would show as ???): its English name.
    if (en && !std::strcmp(en, "\u65e5\u672c\u8a9e") && ImGui::GetCurrentContext() && !ImGui::GetIO().Fonts->Fonts.empty() &&
        ImGui::GetIO().Fonts->Fonts[0]->Sources.Size < 2)
        return "Japanese";
    if (!en || !*en || g_lang == Lang::kEn) return en;
    const char* id = std::strstr(en, "##");
    if (!id) {
        const auto it = g_table.find(en);
        return it == g_table.end() ? en : it->second;
    }
    if (id == en) return en;  // (an id alone)
    const auto it = g_table.find(std::string_view(en, size_t(id - en)));
    if (it == g_table.end()) return en;
    std::string& s = g_suffixed[en];
    if (s.empty()) s = std::string(it->second) + id;
    return s.c_str();
}

std::string cjk_font_path() {
    namespace fs = std::filesystem;
    std::error_code ec;
#ifdef _WIN32
    const char* windir = std::getenv("WINDIR");
    const std::string fonts = std::string(windir && *windir ? windir : "C:\\Windows") + "\\Fonts\\";
    for (const char* f : {"YuGothM.ttc", "YuGothR.ttc", "meiryo.ttc", "msgothic.ttc"})
        if (fs::exists(fonts + f, ec)) return fonts + f;
#else
    // fontconfig's pick for Japanese, then the usual places of Noto Sans CJK / Droid Sans Fallback.
    if (std::FILE* p = popen("fc-match -f '%{file}' ':lang=ja' 2>/dev/null", "r")) {
        char buf[1024] = {};
        const size_t n = std::fread(buf, 1, sizeof buf - 1, p);
        pclose(p);
        std::string f(buf, n);
        const auto ext = fs::path(f).extension().string();
        if (!f.empty() && fs::exists(f, ec) && (ext == ".ttf" || ext == ".otf" || ext == ".ttc") &&
            (f.find("CJK") != std::string::npos || f.find("JP") != std::string::npos || f.find("Fallback") != std::string::npos ||
             f.find("Gothic") != std::string::npos || f.find("IPA") != std::string::npos || f.find("Takao") != std::string::npos ||
             f.find("VL-") != std::string::npos || f.find("Sazanami") != std::string::npos))
            return f;
    }
    for (const char* f : {"/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
                          "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                          "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
                          "/usr/share/fonts/noto-cjk/NotoSansCJKjp-Regular.otf",
                          "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
                          "/usr/share/fonts/droid/DroidSansFallbackFull.ttf"})
        if (fs::exists(f, ec)) return f;
#endif
    return "";
}

void prepare_font(bool always) {
    if ((g_lang != Lang::kJa && !always) || !ImGui::GetCurrentContext()) return;
    ImFontAtlas* atlas = ImGui::GetIO().Fonts;
    if (!atlas->Fonts.empty() && atlas->Fonts[0]->Sources.Size > 1) return;  // (merged already)
    static const std::string path = cjk_font_path();
    static bool told = false;
    if (path.empty()) {
        if (!told) told = true, std::fprintf(stderr, "[i18n] no Japanese font found on this system: the menus' Japanese texts can't be shown\n");
        return;
    }
    if (atlas->Fonts.empty()) atlas->AddFontDefault();
    if (atlas->Fonts[0]->Sources.Size > 1) return;
    ImFontConfig cfg;
    cfg.MergeMode = true;
    if (atlas->AddFontFromFileTTF(path.c_str(), 13.0f, &cfg)) std::fprintf(stderr, "[i18n] Japanese font: %s\n", std::filesystem::path(path).filename().string().c_str());
}

}  // namespace vc3::i18n
