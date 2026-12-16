#include "game_state.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "io/jvs.h"
#include "log.h"
#include "vc3/memory.h"
#include "vc3/recomp.h"

// Game data (vc3.xbe this build is recompiled from):
//   game state: current [0x3DDC28], next [0x3DDC2C]; their names: a table of string pointers at 0x1E5FE8
//   stage [0x3DDC54] (0-2 the missions, 3 the final stage, 9 the attract demo), frames in the stage [0x3DDC60]
//   player state bytes at 0x3F3F68 + p * 0xB0, lives at 0x3F3F74 + p * 0xB0, weapon type at 0x3DE3D8 + p * 0xD8 + 0x58
//   P1's E.S. data (pointer at 0x3F3FEC): +0x24 section
namespace vc3::game {
namespace {
constexpr uint32_t kState = 0x003DDC28, kNext = 0x003DDC2C, kStateNames = 0x001E5FE8, kStage = 0x003DDC54,
                   kStageFrame = 0x003DDC60, kPlayer = 0x003F3F68, kLives = 0x003F3F74, kStride = 0xB0,
                   kWeapon = 0x003DE3D8 + 0x58, kWeaponStride = 0xD8, kEsPtr = 0x003F3FEC;
constexpr int kStates = 16;

bool ok_ptr(uint32_t p, uint32_t size) { return p >= 0x10000 && p < mem::kRamSize - size; }

long section() {
    const uint32_t es = rd<uint32_t>(kEsPtr);
    return ok_ptr(es, 0x100) ? rd<int32_t>(es + 0x24) : -1;
}

std::string lower(std::string s) {
    for (char& ch : s) ch = char(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}
}  // namespace

std::string mission_name(long stage) {
    switch (stage) {
        case 0: return "Normal mission";
        case 1: return "Simple mission";
        case 2: return "Hard mission";
        case 3: return "Final mission";
        case 9: return "attract demo";
        default: return "stage " + std::to_string(stage);
    }
}

std::string where() {
    long stage = 0, section = 0, frame = 0;
    value("stage", stage);
    value("section", section);
    value("frame", frame);
    char b[160];
    if (section >= 0) std::snprintf(b, sizeof b, "%s, section %ld, stage frame %ld", mission_name(stage).c_str(), section, frame);
    else std::snprintf(b, sizeof b, "%s, stage frame %ld", mission_name(stage).c_str(), frame);
    return b;
}

std::string state_name(int state) {
    if (state < 0 || state >= kStates) return "";
    const uint32_t p = rd<uint32_t>(kStateNames + uint32_t(state) * 4);
    if (!ok_ptr(p, 32)) return "";
    std::string s;
    for (uint32_t i = 0; i < 32; ++i) {
        const char ch = char(rd<uint8_t>(p + i));
        if (!ch) break;
        if (!std::isprint(static_cast<unsigned char>(ch))) return "";
        s += ch;
    }
    return s;
}

bool value(const std::string& key, long& out) {
    const std::string k = lower(key);
    const int p = !k.empty() && k.back() == '2' ? 1 : 0;
    if (k == "state") out = rd<int32_t>(kState);
    else if (k == "next") out = rd<int32_t>(kNext);
    else if (k == "stage") out = rd<int32_t>(kStage);
    else if (k == "frame") out = rd<int32_t>(kStageFrame);
    else if (k == "section") out = section();
    else if (k == "p1" || k == "p2") out = rd<uint8_t>(kPlayer + uint32_t(p) * kStride);
    else if (k == "lives1" || k == "lives2") out = rd<uint8_t>(kLives + uint32_t(p) * kStride);
    else if (k == "weapon1" || k == "weapon2") out = rd<int8_t>(kWeapon + uint32_t(p) * kWeaponStride);
    else return false;
    return true;
}

bool condition(const std::string& cond, std::string* err) {
    static const char* const ops[] = {"!=", ">=", "<=", "=", ">", "<"};
    for (const char* op : ops) {
        const size_t at = cond.find(op);
        if (at == std::string::npos) continue;
        const std::string key = cond.substr(0, at), want = cond.substr(at + std::strlen(op));
        long v = 0, w = 0;
        if (!value(key, v)) {
            if (err) *err = "unknown value '" + key + "'";
            return false;
        }
        char* end = nullptr;
        w = std::strtol(want.c_str(), &end, 0);
        if (end == want.c_str() || *end) {  // a state by name
            if (lower(key) != "state" && lower(key) != "next") {
                if (err) *err = "not a number: '" + want + "'";
                return false;
            }
            const std::string n = lower(want);
            w = -1;
            for (int s = 0; s < kStates; ++s) {
                const std::string sn = lower(state_name(s));
                if (!sn.empty() && (sn == n || sn == "game" + n)) w = s;
            }
            if (w < 0) {
                if (err) *err = "unknown state '" + want + "'";
                return false;
            }
        }
        if (!std::strcmp(op, "!=")) return v != w;
        if (!std::strcmp(op, ">=")) return v >= w;
        if (!std::strcmp(op, "<=")) return v <= w;
        if (!std::strcmp(op, "=")) return v == w;
        if (!std::strcmp(op, ">")) return v > w;
        return v < w;
    }
    if (err) *err = "no comparison in '" + cond + "'";
    return false;
}

void progress_tick(uint64_t vblank) {
    static const bool on = [] {
        const char* e = std::getenv("VC3_PROGRESS");  // (on by default: a few dozen lines a game, for bug reports)
        return !e || std::strcmp(e, "0") != 0;
    }();
    if (!on) return;
    struct Snap {
        long state = -99, stage = -99, section = -99, player[2] = {-99, -99}, lives[2] = {-99, -99};
    };
    static Snap last;
    Snap s;
    value("state", s.state);
    value("stage", s.stage);
    s.section = section();
    for (int p = 0; p < 2; ++p) {
        value(p ? "p2" : "p1", s.player[p]);
        value(p ? "lives2" : "lives1", s.lives[p]);
    }
    const std::string at = where();
    auto line = [&](const char* what) {
        std::fprintf(stderr, "[progress] %.2f s vblank %llu: %s (%s)\n", log::uptime(), (unsigned long long)vblank, what, at.c_str());
    };
    char buf[128];
    if (last.state == -99) {  // the first vblank: where it starts, nothing more
        last = s;
        return;
    }
    const bool playing = s.player[0] == 2 || s.player[0] == 8 || s.player[1] == 2 || s.player[1] == 8;
    if (!playing) s.section = last.section;  // (the attract demo's sections: not logged)
    if (s.state != last.state) {
        const std::string n = state_name(int(s.state));
        std::snprintf(buf, sizeof buf, "state %ld %s", s.state, n.c_str());
        line(buf);
    }
    if (s.stage != last.stage) std::snprintf(buf, sizeof buf, "%s", mission_name(s.stage).c_str()), line(buf);
    if (s.section != last.section) {
        std::snprintf(buf, sizeof buf, "section %ld", s.section), line(buf);
        // VC3_SECTION_SHOTS=1 (testing): a picture at each new section (work/checks/sSTAGE_SECTION.ppm), for naming them.
        static const bool shots = std::getenv("VC3_SECTION_SHOTS") != nullptr;
        if (shots && s.section >= 0 && playing) io::request_shot("s" + std::to_string(s.stage) + "_" + std::to_string(s.section));
    }
    for (int p = 0; p < 2; ++p) {
        if (s.player[p] != last.player[p]) {
            const long v = s.player[p];
            const char* n = v == 0 ? "not playing" : v == 2 ? "playing" : v == 8 ? "continue" : v == 16 ? "game over"
                          : v == 128 ? "attract demo" : "?";
            std::snprintf(buf, sizeof buf, "P%d %s (%ld)", p + 1, n, v);
            line(buf);
        }
        if (last.lives[p] != -99 && s.lives[p] < last.lives[p] && (s.player[p] == 2 || s.player[p] == 8)) {  // (not refills)
            std::snprintf(buf, sizeof buf, "P%d hit: lives %ld -> %ld", p + 1, last.lives[p], s.lives[p]);
            line(buf);
        }
    }
    last = s;
}

}  // namespace vc3::game
