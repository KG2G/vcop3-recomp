#include "i18n.h"

#include <SDL3/SDL.h>
#include <imgui.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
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
const Entry kKo[] = {
#include "i18n/ko.inc"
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
            if (!std::strcmp(c, "ko")) { l = Lang::kKo; break; }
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
    else if (c == "ko") l = Lang::kKo;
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
        case Lang::kKo: load(kKo); break;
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
        case Lang::kKo: return "ko";
        case Lang::kEn: break;
    }
    return "en";
}

const char* tr(const char* en) {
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

namespace {
#include "font_jp.inc"  // (kJapaneseFont: third_party/fonts/NotoSansJP-subset.ttf, embedded by CMake)
}

void prepare_font() {
    if (!ImGui::GetCurrentContext()) return;
    ImFontAtlas* atlas = ImGui::GetIO().Fonts;
    if (atlas->Fonts.empty()) atlas->AddFontDefault();
    if (atlas->Fonts[0]->Sources.Size > 1 || sizeof kJapaneseFont < 16) return;  // (merged already / built without it)
    ImFontConfig cfg;
    cfg.MergeMode = true;
    cfg.FontDataOwnedByAtlas = false;  // (ours: static)
    std::snprintf(cfg.Name, sizeof cfg.Name, "Noto Sans CJK JP (subset)");
    atlas->AddFontFromMemoryTTF(const_cast<unsigned char*>(kJapaneseFont), int(sizeof kJapaneseFont), 0.0f, &cfg);
}

}  // namespace vc3::i18n
