// Menu language: the launcher's and pause menu's own texts (not the game's) in English, Deutsch, Français, Español,
// Italiano or 日本語 (setting menu_language; "auto" = the system's language). The tables are in i18n/*.inc, keyed by
// the English text; anything not in a table stays English. tools/i18n.py lists the texts still missing a translation:
// run it after adding or changing a setting or any text the menus show.
#pragma once
#include <string>

namespace vc3::i18n {

enum class Lang { kEn, kDe, kFr, kEs, kIt, kJa };

// From the setting's value ("auto", "en", "de", "fr", "es", "it", "ja").
void set_language(const std::string& code);
Lang language();
// The language's code after resolving "auto" ("en" when the system's language isn't one of ours).
const char* code();
// The text in the current language (the same pointer for English or when not translated). An ImGui id suffix
// ("##id" / "###id") is kept as it is. The pointer stays valid for the program's life.
const char* tr(const char* en);
// A font file with Japanese glyphs on this system ("" if none found): merged into the menu font for 日本語.
std::string cjk_font_path();
// Before ImGui::NewFrame (the launcher's and the pause menu's own ImGui contexts): for 日本語, the system's Japanese
// font is merged into the current context's font once (ImGui loads only the glyphs used).
// always: also in other languages (the launcher: its language list shows 日本語).
void prepare_font(bool always = false);

}  // namespace vc3::i18n

using vc3::i18n::tr;

// A text translated later (where it is shown, through tr()), marked here so tools/i18n.py lists it.
#define N_(s) s
