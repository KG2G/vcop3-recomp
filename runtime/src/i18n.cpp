#include "i18n.h"

#include <SDL3/SDL.h>
#include <imgui.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <unordered_map>
#include <utility>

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
const Entry kRu[] = {
#include "i18n/ru.inc"
    {nullptr, nullptr}};
const Entry kZh[] = {
#include "i18n/zh.inc"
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
            if (!std::strcmp(c, "ru")) { l = Lang::kRu; break; }
            if (!std::strcmp(c, "zh")) { l = Lang::kZh; break; }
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
    else if (c == "ru") l = Lang::kRu;
    else if (c == "zh") l = Lang::kZh;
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
        case Lang::kRu: load(kRu); break;
        case Lang::kZh: load(kZh); break;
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
        case Lang::kRu: return "ru";
        case Lang::kZh: return "zh";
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
#include "font_sc.inc"  // (kChineseFont: NotoSansSC-subset.ttf, the Chinese menus)
}

void prepare_font() {
    if (!ImGui::GetCurrentContext()) return;
    ImFontAtlas* atlas = ImGui::GetIO().Fonts;
    if (atlas->Fonts.empty()) atlas->AddFontDefault();
    ImFont* font = atlas->Fonts[0];
    auto add = [&](const unsigned char* data, int size, const char* name) {
        if (size < 16) return;
        ImFontConfig cfg;
        cfg.MergeMode = true;
        cfg.FontDataOwnedByAtlas = false;  // (ours: static)
        std::snprintf(cfg.Name, sizeof cfg.Name, "%s", name);
        atlas->AddFontFromMemoryTTF(const_cast<unsigned char*>(data), size, 0.0f, &cfg);
    };
    if (font->Sources.Size == 1) {  // (first call: the two merged in, Japanese then Chinese)
        add(kJapaneseFont, int(sizeof kJapaneseFont), "Noto Sans CJK JP (subset)");
        add(kChineseFont, int(sizeof kChineseFont), "Noto Sans CJK SC (subset)");
    }
    // A character both have is drawn by the first that has it: Chinese menus put the Chinese one first.
    auto named = [&](const char* n) {
        for (int i = 1; i < font->Sources.Size; ++i)
            if (std::strstr(font->Sources[i]->Name, n)) return i;
        return -1;
    };
    const int jp = named("CJK JP"), sc = named("CJK SC");
    if (jp < 0 || sc < 0) return;
    if ((g_lang == Lang::kZh) != (sc < jp)) {
        std::swap(font->Sources[jp], font->Sources[sc]);
        font->ClearOutputData();  // (glyphs baked again, from the new order)
    }
}

}  // namespace vc3::i18n
