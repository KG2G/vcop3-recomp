#include "io/input.h"
#include "netplay.h"

#include <algorithm>
#include <chrono>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
extern "C" __declspec(dllimport) BOOLEAN __stdcall HidD_GetProductString(HANDLE, PVOID, ULONG);  // hid.dll
#endif
#ifdef __linux__
#include <cerrno>
#include <dirent.h>
#include <fcntl.h>
#include <linux/input.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <unistd.h>
#endif

#include "gpu/nv2a.h"
#include "io/jvs.h"
#include "platform.h"
#include "settings.h"
#include "pause.h"

namespace vc3::io::input {

const char* const kActions[kActionCount] = {"trigger", "reload", "pedal", "change", "start", "coin",
                                            "up",      "down",   "left",  "right",  "rapid", "recenter"};
const char* const kActionLabels[kActionCount] = {"Trigger", "Reload", "Pedal (E.S. slow motion)", "Change weapon", "Start",
                                                 "Insert coin", "Aim up", "Aim down", "Aim left", "Aim right",
                                                 "Turbo button", "Recenter (gyro)"};
constexpr int kRapid = 10, kRecenter = 11;
constexpr int kButtons = 6;  // actions 0-5 are cabinet buttons; 6-9 move the aim

std::string default_binding(int player, const char* action) {
    const std::string a = action;
    if (player == 0) {
        if (a == "trigger") return "mouse:left,pad:righttrigger";
        if (a == "reload") return "mouse:right,pad:lefttrigger";
        if (a == "pedal") return "key:Space,pad:a";
        if (a == "change") return "mouse:middle,key:E,pad:x";
        if (a == "start") return "key:1,pad:start,mouse:plus";
        if (a == "coin") return "key:5,pad:back,mouse:minus";
        if (a == "up") return "key:Up,pad:dpup";
        if (a == "down") return "key:Down,pad:dpdown";
        if (a == "left") return "key:Left,pad:dpleft";
        if (a == "right") return "key:Right,pad:dpright";
        if (a == "rapid") return "pad:rightshoulder";
        if (a == "recenter") return "pad:rightstick";
    } else {
        if (a == "trigger") return "mouse:left,pad:righttrigger";
        if (a == "reload") return "mouse:right,pad:lefttrigger";
        if (a == "pedal") return "pad:a";
        if (a == "change") return "mouse:middle,pad:x";
        if (a == "start") return "key:2,pad:start,mouse:plus";
        if (a == "coin") return "key:6,pad:back,mouse:minus";
        if (a == "up") return "pad:dpup";
        if (a == "down") return "pad:dpdown";
        if (a == "left") return "pad:dpleft";
        if (a == "right") return "pad:dpright";
        if (a == "rapid") return "pad:rightshoulder";
        if (a == "recenter") return "pad:rightstick";
    }
    return "";
}

namespace {

// ---------------------------------------------------------------- raw mice / lightguns
// Linux: each device read from its evdev node on a thread of its own, grabbed (so the
// system cursor doesn't also move with it). Relative mice drive a virtual crosshair;
// absolute devices (lightguns, tablets) point at a place in the window.
struct RawState {
    std::string name;
    std::atomic<float> x{320}, y{240};  // game pixels
    std::atomic<unsigned> buttons{0};   // bit 0 left, 1 right, 2 middle, 3 x1, 4 x2 (kDevButtons)
    std::atomic<int> presses[32] = {};  // per button: presses since update() last took them
    std::atomic<int> cap_presses[32] = {};  // the same, for the launcher's binding capture (raw_device_press)
    std::atomic<float> sens{1.0f};      // mouse sensitivity of the player aiming with it (update())
};
// Wiimote extras in the button bits (after the remote's own 0-10; names in kDevButtons): the Nunchuk's C and Z and
// its stick as four directions.
constexpr int kWiiC = 11, kWiiZ = 12, kWiiStickUp = 13, kWiiStickDown = 14, kWiiStickLeft = 15, kWiiStickRight = 16;
std::mutex g_raw_m;
std::map<std::string, RawState*> g_raw;  // by name ("Name" or "Name #2")

#ifdef __linux__
struct EvDev {
    std::string path, name;
    bool rel = false, abs = false;
    uint16_t vendor = 0, product = 0;  // USB ids (EVIOCGID)
};
bool test_bit(const unsigned long* bits, int b) { return (bits[b / (8 * sizeof(long))] >> (b % (8 * sizeof(long)))) & 1; }

// A device node this program may not open: whether it's one players aim with (a mouse, lightgun or Wiimote),
// from sysfs (readable without access), and its name. Capability files: hex words, most significant first.
std::vector<std::string> g_denied;  // names, set by scan_evdev
std::mutex g_denied_m;
bool sys_bit(const std::string& node, const char* cap, int bit) {
    FILE* f = std::fopen(("/sys/class/input/" + node + "/device/capabilities/" + cap).c_str(), "r");
    if (!f) return false;
    char line[1024] = "";
    const bool got = std::fgets(line, sizeof line, f) != nullptr;
    std::fclose(f);
    if (!got) return false;
    std::vector<unsigned long long> words;
    for (char* t = std::strtok(line, " \n"); t; t = std::strtok(nullptr, " \n")) words.push_back(std::strtoull(t, nullptr, 16));
    const size_t w = size_t(bit) / 64;
    return w < words.size() && (words[words.size() - 1 - w] >> (bit % 64)) & 1;
}
std::string denied_aim_device(const std::string& node) {
    char name[256] = "";
    if (FILE* f = std::fopen(("/sys/class/input/" + node + "/device/name").c_str(), "r")) {
        if (std::fgets(name, sizeof name, f)) name[std::strcspn(name, "\n")] = 0;
        std::fclose(f);
    }
    if (!*name) return "";
    if (!std::strncmp(name, "Nintendo Wii Remote", 19)) return name;
    if (sys_bit(node, "key", BTN_TOOL_FINGER)) return "";  // a touchpad (e.g. a DualSense's): not for aiming
    const bool button = sys_bit(node, "key", BTN_LEFT);
    const bool rel = sys_bit(node, "rel", REL_X) && sys_bit(node, "rel", REL_Y);
    const bool ab = sys_bit(node, "abs", ABS_X) && sys_bit(node, "abs", ABS_Y);
    return button && (rel || ab) ? name : "";
}

std::vector<EvDev> scan_evdev(bool* access_ok) {
    std::vector<EvDev> out;
    std::vector<std::string> denied;
    bool any_denied = false, any_ok = false;
    DIR* d = opendir("/dev/input");
    if (!d) {
        if (access_ok) *access_ok = false;
        return out;
    }
    std::vector<std::string> nodes;
    while (dirent* e = readdir(d))
        if (!std::strncmp(e->d_name, "event", 5)) nodes.push_back(std::string("/dev/input/") + e->d_name);
    closedir(d);
    std::sort(nodes.begin(), nodes.end(), [](const std::string& a, const std::string& b) {
        return std::atoi(a.c_str() + 16) < std::atoi(b.c_str() + 16);
    });
    std::map<std::string, int> seen;
    for (const std::string& p : nodes) {
        const int fd = open(p.c_str(), O_RDONLY | O_NONBLOCK);
        if (fd < 0) {
            any_denied = true;
            if (errno == EACCES || errno == EPERM)
                if (std::string n = denied_aim_device(p.substr(11)); !n.empty() && std::find(denied.begin(), denied.end(), n) == denied.end())
                    denied.push_back(n);
            continue;
        }
        any_ok = true;
        char name[256] = "?";
        ioctl(fd, EVIOCGNAME(sizeof name), name);
        unsigned long ev[(EV_MAX + 63) / 64] = {}, key[(KEY_MAX + 63) / 64] = {}, rel[(REL_MAX + 63) / 64] = {},
                      ab[(ABS_MAX + 63) / 64] = {};
        ioctl(fd, EVIOCGBIT(0, sizeof ev), ev);
        ioctl(fd, EVIOCGBIT(EV_KEY, sizeof key), key);
        ioctl(fd, EVIOCGBIT(EV_REL, sizeof rel), rel);
        ioctl(fd, EVIOCGBIT(EV_ABS, sizeof ab), ab);
        const bool button = test_bit(ev, EV_KEY) && test_bit(key, BTN_LEFT);
        EvDev dv{p, name};
        if (input_id id{}; ioctl(fd, EVIOCGID, &id) == 0) dv.vendor = id.vendor, dv.product = id.product;
        close(fd);
        dv.rel = test_bit(ev, EV_REL) && test_bit(rel, REL_X) && test_bit(rel, REL_Y);
        dv.abs = test_bit(ev, EV_ABS) && test_bit(ab, ABS_X) && test_bit(ab, ABS_Y);
        if (!button || !(dv.rel || dv.abs)) continue;
        if (dv.name.rfind("Nintendo Wii Remote", 0) == 0) continue;  // listed as Wiimotes
        const int n = ++seen[dv.name];
        if (n > 1) dv.name += " #" + std::to_string(n);
        out.push_back(dv);
    }
    if (access_ok) *access_ok = any_ok || !any_denied;
    {
        std::lock_guard lk(g_denied_m);
        g_denied = denied;
    }
    return out;
}

void run_evdev(EvDev dev, RawState* st) {
    const int fd = open(dev.path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "[input] can't open %s (%s): add yourself to the 'input' group\n", dev.path.c_str(), dev.name.c_str());
        return;
    }
    if (ioctl(fd, EVIOCGRAB, 1) != 0)
        std::fprintf(stderr, "[input] %s: not grabbed (the system cursor moves with it too)\n", dev.name.c_str());
    input_absinfo ax{}, ay{};
    if (dev.abs) {
        ioctl(fd, EVIOCGABS(ABS_X), &ax);
        ioctl(fd, EVIOCGABS(ABS_Y), &ay);
    }
    std::fprintf(stderr, "[input] reading %s (%s, %s)\n", dev.name.c_str(), dev.path.c_str(), dev.abs ? "absolute" : "relative");
    float ax_v = 0.5f, ay_v = 0.5f;
    for (;;) {
        input_event ev[64];
        const ssize_t n = read(fd, ev, sizeof ev);
        if (n <= 0) {
            std::fprintf(stderr, "[input] %s disconnected\n", dev.name.c_str());
            break;
        }
        for (ssize_t i = 0; i < n / ssize_t(sizeof(input_event)); ++i) {
            const input_event& e = ev[i];
            if (e.type == EV_REL && (e.code == REL_X || e.code == REL_Y)) {
                constexpr float kScale = 0.4f;  // game pixels per count (a mouse sweep ~1600 counts)
                auto& c = e.code == REL_X ? st->x : st->y;
                const float lim = e.code == REL_X ? 640.0f : 480.0f, side = e.code == REL_X ? io::aim_extent() : 0.0f;
                c = std::clamp(c.load() + float(e.value) * kScale * st->sens.load(), -32.0f - side, lim + 32.0f + side);
            } else if (e.type == EV_ABS && (e.code == ABS_X || e.code == ABS_Y)) {
                const input_absinfo& a = e.code == ABS_X ? ax : ay;
                const float v = a.maximum > a.minimum ? float(e.value - a.minimum) / float(a.maximum - a.minimum) : 0.5f;
                (e.code == ABS_X ? ax_v : ay_v) = v;
                float gx, gy;
                gpu::window_to_game(ax_v, ay_v, gx, gy);
                st->x = gx;
                st->y = gy;
            } else if (e.type == EV_KEY) {
                int bit = -1;
                switch (e.code) {
                    case BTN_LEFT: case BTN_TRIGGER: bit = 0; break;
                    case BTN_RIGHT: bit = 1; break;
                    case BTN_MIDDLE: bit = 2; break;
                    case BTN_SIDE: bit = 3; break;
                    case BTN_EXTRA: bit = 4; break;
                    default: break;
                }
                if (bit >= 0) {
                    if (e.value) {
                        st->buttons |= 1u << bit;
                        ++st->presses[bit];
                    } else {
                        st->buttons &= ~(1u << bit);
                    }
                }
            }
        }
    }
    close(fd);
}

// Wiimotes (Linux hid-wiimote): a core device (buttons) and an IR device (the sensor bar's
// dots, ABS_HAT0X..HAT3Y, 1023 = not seen), matched by their Bluetooth address (uniq) -- or, where a kernel leaves
// that empty on one of them, by their physical path, or (one remote) the only IR device with the only core device.
// A Wii Remote Plus (RVL-CNT-01-TR, the Pro Controller's product id) wasn't listed at all on one system (issue #32):
// the devices seen are logged once (VC3: "[input] Wii remote devices: ...") so a report shows why.
// A Nunchuk gets its own device ("Nintendo Wii Remote Nunchuk": BTN_C / BTN_Z, the stick on ABS_HAT0X/Y, -120..120,
// up positive), paired like the IR one; it comes and goes with the plug, so run_wii looks for it again now and then.
struct WiiDev { std::string core, ir, nunchuk, name; };
std::vector<WiiDev> scan_wii() {
    std::vector<WiiDev> out;
    DIR* d = opendir("/dev/input");
    if (!d) return out;
    struct Node { std::string path, name, uniq, phys; };
    std::vector<Node> cores, irs, nunchuks;
    std::string seen_list;
    while (dirent* e = readdir(d)) {
        if (std::strncmp(e->d_name, "event", 5)) continue;
        const std::string p = std::string("/dev/input/") + e->d_name;
        const int fd = open(p.c_str(), O_RDONLY | O_NONBLOCK);
        if (fd < 0) {  // no access: its name from sysfs, so the log can say so
            char sysname[256] = "";
            if (FILE* f = std::fopen((std::string("/sys/class/input/") + e->d_name + "/device/name").c_str(), "r")) {
                if (std::fgets(sysname, sizeof sysname, f)) sysname[std::strcspn(sysname, "\n")] = 0;
                std::fclose(f);
            }
            if (!std::strncmp(sysname, "Nintendo Wii Remote", 19))
                seen_list += (seen_list.empty() ? "" : ", ") + std::string(sysname) + " [" + e->d_name + " NO ACCESS]";
            continue;
        }
        char name[256] = "", uniq[64] = "", phys[128] = "";
        ioctl(fd, EVIOCGNAME(sizeof name), name);
        ioctl(fd, EVIOCGUNIQ(sizeof uniq), uniq);
        ioctl(fd, EVIOCGPHYS(sizeof phys), phys);
        close(fd);
        const std::string n = name;
        if (n.rfind("Nintendo Wii Remote", 0) != 0) continue;
        seen_list += (seen_list.empty() ? "" : ", ") + n + " [" + e->d_name + (*uniq ? std::string(" uniq ") + uniq : std::string(" no uniq")) +
                     (*phys ? std::string(" phys ") + phys : std::string()) + "]";
        // (the physical path without its last part: the subdevices of one remote share the rest)
        std::string ph = phys;
        if (const size_t sl = ph.rfind('/'); sl != std::string::npos) ph.resize(sl);
        Node nd{p, n, uniq, ph};
        if (n == "Nintendo Wii Remote IR") {
            irs.push_back(nd);
        } else if (n == "Nintendo Wii Remote Nunchuk") {
            nunchuks.push_back(nd);
        } else {
            static const char* const kNotCore[] = {"Accelerometer", "Motion Plus", "Nunchuk", "Classic Controller",
                                                   "Balance Board", "Guitar", "Drums", "Turntable"};
            bool core = true;
            for (const char* k : kNotCore) core = core && n.find(k) == std::string::npos;
            if (core) cores.push_back(nd);
        }
    }
    closedir(d);
    static bool logged = false;
    if (!logged && !seen_list.empty()) {
        logged = true;
        std::fprintf(stderr, "[input] Wii remote devices: %s\n", seen_list.c_str());
    }
    std::sort(irs.begin(), irs.end(), [](const Node& a, const Node& b) { return a.path < b.path; });
    std::vector<bool> used(cores.size(), false);
    auto same_remote = [](const Node& a, const Node& b) {
        if (!a.uniq.empty() && !b.uniq.empty()) return a.uniq == b.uniq;
        return !a.phys.empty() && a.phys == b.phys;
    };
    std::vector<std::pair<const Node*, int>> pairs;  // IR -> core index (-1: none yet)
    for (const Node& ir : irs) {
        int found = -1;
        for (size_t c = 0; c < cores.size() && found < 0; ++c)
            if (!used[c] && same_remote(ir, cores[c])) found = int(c);
        // (prefer the plain "Nintendo Wii Remote" core when several match)
        if (found >= 0) used[size_t(found)] = true;
        pairs.push_back({&ir, found});
    }
    // One remote whose subdevices didn't match by address or path: its only IR device with its only core device.
    int free_core = -1, free_cores = 0, free_irs = 0;
    for (size_t c = 0; c < cores.size(); ++c)
        if (!used[c]) ++free_cores, free_core = int(c);
    for (const auto& pr : pairs) free_irs += pr.second < 0;
    if (free_cores == 1 && free_irs == 1)
        for (auto& pr : pairs)
            if (pr.second < 0) pr.second = free_core, used[size_t(free_core)] = true;
    int paired = 0;
    for (const auto& pr : pairs) paired += pr.second >= 0;
    for (const auto& [ir, c] : pairs) {
        if (c < 0) continue;
        WiiDev w{cores[size_t(c)].path, ir->path, "", "Wiimote " + std::to_string(out.size() + 1)};
        for (const Node& nc : nunchuks)
            if (same_remote(nc, cores[size_t(c)])) w.nunchuk = nc.path;
        if (w.nunchuk.empty() && paired == 1 && nunchuks.size() == 1) w.nunchuk = nunchuks[0].path;  // (one remote)
        out.push_back(w);
    }
    return out;
}

void run_wii(WiiDev w, RawState* st) {
    int fds[3] = {open(w.core.c_str(), O_RDONLY), open(w.ir.c_str(), O_RDONLY), -1};
    if (fds[0] < 0 || fds[1] < 0) {
        std::fprintf(stderr, "[input] can't open %s: add yourself to the 'input' group\n", w.name.c_str());
        if (fds[0] >= 0) close(fds[0]);
        if (fds[1] >= 0) close(fds[1]);
        return;
    }
    ioctl(fds[0], EVIOCGRAB, 1);
    std::fprintf(stderr, "[input] reading %s (%s + %s)\n", w.name.c_str(), w.core.c_str(), w.ir.c_str());
    auto open_nunchuk = [&](const std::string& path) {
        if (path.empty() || (fds[2] = open(path.c_str(), O_RDONLY)) < 0) return;
        ioctl(fds[2], EVIOCGRAB, 1);
        std::fprintf(stderr, "[input] %s: Nunchuk (%s)\n", w.name.c_str(), path.c_str());
    };
    open_nunchuk(w.nunchuk);
    int dot[4][2];
    for (auto& d : dot) d[0] = d[1] = 1023;
    float mx = 512, my = 384;
    int stick[2] = {0, 0};  // the Nunchuk's stick (x right, y up; -120..120)
    auto set_bit = [&](int bit, bool on) {
        const unsigned m = 1u << bit;
        if (on && !(st->buttons & m)) ++st->presses[bit], ++st->cap_presses[bit];
        if (on) st->buttons |= m;
        else st->buttons &= ~m;
    };
    auto stick_bits = [&] {  // the stick as four buttons (past about half way)
        constexpr int kOn = 55;
        set_bit(kWiiStickUp, stick[1] > kOn);
        set_bit(kWiiStickDown, stick[1] < -kOn);
        set_bit(kWiiStickLeft, stick[0] < -kOn);
        set_bit(kWiiStickRight, stick[0] > kOn);
    };
    auto drop_nunchuk = [&] {
        close(fds[2]);
        fds[2] = -1;
        stick[0] = stick[1] = 0;
        set_bit(kWiiC, false), set_bit(kWiiZ, false), stick_bits();
        std::fprintf(stderr, "[input] %s: Nunchuk unplugged\n", w.name.c_str());
    };
    Uint64 next_look = SDL_GetTicks() + 2000;
    for (;;) {
        pollfd pf[3] = {{fds[0], POLLIN, 0}, {fds[1], POLLIN, 0}, {fds[2], POLLIN, 0}};
        if (poll(pf, fds[2] >= 0 ? 3 : 2, 1000) < 0) break;
        if (fds[2] < 0 && SDL_GetTicks() >= next_look) {  // a Nunchuk plugged in since?
            next_look = SDL_GetTicks() + 2000;
            for (const WiiDev& o : scan_wii())
                if (o.core == w.core) open_nunchuk(o.nunchuk);
            continue;
        }
        for (int k = 0; k < 3; ++k) {
            if (fds[k] < 0 || !(pf[k].revents & (POLLIN | POLLERR | POLLHUP))) continue;
            input_event ev[64];
            const ssize_t n = read(fds[k], ev, sizeof ev);
            if (n <= 0 && k == 2) {
                drop_nunchuk();
                continue;
            }
            if (n <= 0) {
                std::fprintf(stderr, "[input] %s disconnected\n", w.name.c_str());
                for (const int f : fds)
                    if (f >= 0) close(f);
                return;
            }
            for (ssize_t i = 0; i < n / ssize_t(sizeof(input_event)); ++i) {
                const input_event& e = ev[i];
                if (k == 2) {
                    if (e.type == EV_KEY && e.code == BTN_C) set_bit(kWiiC, e.value != 0);
                    else if (e.type == EV_KEY && e.code == BTN_Z) set_bit(kWiiZ, e.value != 0);
                    else if (e.type == EV_ABS && (e.code == ABS_HAT0X || e.code == ABS_HAT0Y))
                        stick[e.code == ABS_HAT0Y] = e.value, stick_bits();
                } else if (k == 1 && e.type == EV_ABS && e.code >= ABS_HAT0X && e.code <= ABS_HAT3Y) {
                    const int idx = (e.code - ABS_HAT0X) / 2;
                    dot[idx][(e.code - ABS_HAT0X) & 1] = e.value;
                } else if (k == 1 && e.type == EV_SYN) {
                    // The sensor bar: the midpoint of the (first two) visible dots.
                    float sx = 0, sy = 0;
                    int seen = 0;
                    for (auto& d : dot)
                        if (d[0] < 1023 && d[1] < 1023 && seen < 2) {
                            sx += float(d[0]);
                            sy += float(d[1]);
                            ++seen;
                        }
                    if (seen) {
                        mx = sx / float(seen);
                        my = sy / float(seen);
                        // Camera image -> pointing direction (mirrored), with some gain: the
                        // dots cover only part of the camera's view across a screen.
                        constexpr float kGain = 1.4f;
                        const float nx = 0.5f + (0.5f - mx / 1024.0f) * kGain, ny = 0.5f + (my / 768.0f - 0.5f) * kGain;
                        float gx, gy;
                        gpu::window_to_game(nx, ny, gx, gy);
                        st->x = gx;
                        st->y = gy;
                    }
                } else if (k == 0 && e.type == EV_KEY) {
                    int bit = -1;
                    switch (e.code) {
                        case BTN_B: bit = 0; break;
                        case BTN_A: bit = 1; break;
                        case BTN_MODE: bit = 2; break;
                        case BTN_1: bit = 3; break;
                        case BTN_2: bit = 4; break;
                        case KEY_NEXT: bit = 5; break;
                        case KEY_PREVIOUS: bit = 6; break;
                        case KEY_UP: bit = 7; break;
                        case KEY_DOWN: bit = 8; break;
                        case KEY_LEFT: bit = 9; break;
                        case KEY_RIGHT: bit = 10; break;
                        default: break;
                    }
                    if (bit >= 0) set_bit(bit, e.value != 0);
                }
            }
        }
    }
}
#endif  // __linux__ (evdev mice / lightguns, Wiimotes)

#ifdef _WIN32
// ---- Windows: mice / lightguns through Raw Input, Wiimotes over HID (SDL's hidapi).
// Raw Input says which device every movement and click came from, so each player's mouse or
// lightgun drives their own crosshair. Windows can't grab a device the way Linux does: every
// mouse still moves the system cursor too (the cursor is kept inside the game window while a
// separate device is in use, so a gun pointed elsewhere can't click on other windows).
// Devices are named by their product name ("Name #2" for a second one), like on Linux.
std::string utf8(const wchar_t* w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s(n > 0 ? size_t(n - 1) : 0, '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
}

struct WinMouse { HANDLE h; std::string name, path; };
std::vector<WinMouse> scan_rawinput() {
    std::vector<WinMouse> out;
    UINT n = 0;
    if (GetRawInputDeviceList(nullptr, &n, sizeof(RAWINPUTDEVICELIST)) != 0 || !n) return out;
    std::vector<RAWINPUTDEVICELIST> list(n);
    n = GetRawInputDeviceList(list.data(), &n, sizeof(RAWINPUTDEVICELIST));
    if (n == UINT(-1)) return out;
    for (UINT i = 0; i < n; ++i) {
        if (list[i].dwType != RIM_TYPEMOUSE) continue;
        wchar_t path[512];
        UINT len = UINT(std::size(path));
        if (GetRawInputDeviceInfoW(list[i].hDevice, RIDI_DEVICENAME, path, &len) == UINT(-1)) continue;
        const std::string p = utf8(path);
        std::string up = p;
        for (char& c : up) c = char(std::toupper((unsigned char)c));
        if (up.find("RDP_MOU") != std::string::npos || up.find("#ROOT#") != std::string::npos ||
            up.find("\\ROOT#") != std::string::npos)
            continue;  // remote-desktop / virtual mice
        std::string name;
        HANDLE f = CreateFileW(path, 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
        if (f != INVALID_HANDLE_VALUE) {
            wchar_t prod[128] = {};
            if (HidD_GetProductString(f, prod, sizeof prod) && prod[0]) name = utf8(prod);
            CloseHandle(f);
        }
        if (name.empty()) {  // no product string: "Mouse (VID_xxxx&PID_yyyy)"
            const size_t v = up.find("VID_");
            name = v != std::string::npos && v + 17 <= up.size() ? "Mouse (" + up.substr(v, 17) + ")" : "Mouse";
        }
        while (!name.empty() && name.back() == ' ') name.pop_back();
        out.push_back({list[i].hDevice, name, p});
    }
    std::sort(out.begin(), out.end(), [](const WinMouse& a, const WinMouse& b) { return a.path < b.path; });
    std::map<std::string, int> seen;
    for (WinMouse& m : out)
        if (const int k = ++seen[m.name]; k > 1) m.name += " #" + std::to_string(k);
    return out;
}

std::mutex g_win_m;
std::map<std::string, RawState*> g_win_claimed;  // device name -> the player's state
std::map<HANDLE, RawState*> g_win_by_handle;      // resolved devices (nullptr: not used by a player)
std::atomic<HWND> g_game_hwnd{nullptr};
std::atomic<bool> g_win_uses_raw{false};

RawState* win_state_for(HANDLE h) {
    std::lock_guard lk(g_win_m);
    if (auto it = g_win_by_handle.find(h); it != g_win_by_handle.end()) return it->second;
    RawState* st = nullptr;
    for (const WinMouse& m : scan_rawinput())
        if (m.h == h) {
            if (auto c = g_win_claimed.find(m.name); c != g_win_claimed.end()) {
                st = c->second;
                std::fprintf(stderr, "[input] reading %s (Raw Input)\n", m.name.c_str());
            }
            break;
        }
    g_win_by_handle[h] = st;
    return st;
}

void win_mouse(HANDLE h, const RAWMOUSE& m) {
    RawState* st = win_state_for(h);
    if (!st) return;
    // For bug reports (issue #31, a lightgun that "doesn't work"): what a player's device sends -- its first few
    // packets, then a count once a minute -- so a log shows absolute or relative coordinates and button changes.
    {
        static std::map<HANDLE, int> logged;
        static std::map<HANDLE, std::array<unsigned long, 3>> counts;  // moves, button changes, absolute packets
        static auto last = std::chrono::steady_clock::now();
        auto& c = counts[h];
        if (m.lLastX || m.lLastY) ++c[0];
        if (m.usButtonFlags & 0x03FF) ++c[1];
        if (m.usFlags & MOUSE_MOVE_ABSOLUTE) ++c[2];
        if (int& n = logged[h]; n < 6) {
            ++n;
            std::fprintf(stderr, "[input] raw packet from a player's device: flags %#x (%s) x %ld y %ld buttons %#x\n", unsigned(m.usFlags),
                         (m.usFlags & MOUSE_MOVE_ABSOLUTE) ? "absolute" : "relative", m.lLastX, m.lLastY, unsigned(m.usButtonFlags));
        }
        if (std::chrono::steady_clock::now() - last > std::chrono::seconds(60)) {
            last = std::chrono::steady_clock::now();
            for (auto& [dev, k] : counts)
                std::fprintf(stderr, "[input] raw device last minute: %lu moves (%lu absolute packets), %lu button changes\n", k[0], k[2], k[1]);
            counts.clear();
        }
    }
    if (m.usFlags & MOUSE_MOVE_ABSOLUTE) {  // lightguns, tablets: a place on the screen
        const bool virt = m.usFlags & MOUSE_VIRTUAL_DESKTOP;
        const int ox = virt ? GetSystemMetrics(SM_XVIRTUALSCREEN) : 0, oy = virt ? GetSystemMetrics(SM_YVIRTUALSCREEN) : 0;
        const int w = GetSystemMetrics(virt ? SM_CXVIRTUALSCREEN : SM_CXSCREEN), hh = GetSystemMetrics(virt ? SM_CYVIRTUALSCREEN : SM_CYSCREEN);
        const float px = float(ox) + float(m.lLastX) / 65535.0f * float(w), py = float(oy) + float(m.lLastY) / 65535.0f * float(hh);
        float nx = w > 0 ? (px - float(ox)) / float(w) : 0.5f, ny = hh > 0 ? (py - float(oy)) / float(hh) : 0.5f;
        if (HWND gw = g_game_hwnd.load()) {  // the game window's client area, in screen pixels
            RECT r;
            POINT tl{0, 0};
            if (GetClientRect(gw, &r) && ClientToScreen(gw, &tl) && r.right > 0 && r.bottom > 0) {
                nx = (px - float(tl.x)) / float(r.right);
                ny = (py - float(tl.y)) / float(r.bottom);
            }
        }
        float gx, gy;
        gpu::window_to_game(nx, ny, gx, gy);
        st->x = gx;
        st->y = gy;
    } else if (m.lLastX || m.lLastY) {  // mice: a crosshair of their own
        constexpr float kScale = 0.4f;  // game pixels per count, as on Linux
        const float sens = st->sens.load();
        st->x = std::clamp(st->x.load() + float(m.lLastX) * kScale * sens, -32.0f - io::aim_extent(), 640.0f + 32.0f + io::aim_extent());
        st->y = std::clamp(st->y.load() + float(m.lLastY) * kScale * sens, -32.0f, 480.0f + 32.0f);
    }
    static constexpr USHORT kDown[5] = {RI_MOUSE_BUTTON_1_DOWN, RI_MOUSE_BUTTON_2_DOWN, RI_MOUSE_BUTTON_3_DOWN,
                                        RI_MOUSE_BUTTON_4_DOWN, RI_MOUSE_BUTTON_5_DOWN};
    static constexpr USHORT kUp[5] = {RI_MOUSE_BUTTON_1_UP, RI_MOUSE_BUTTON_2_UP, RI_MOUSE_BUTTON_3_UP,
                                      RI_MOUSE_BUTTON_4_UP, RI_MOUSE_BUTTON_5_UP};
    for (int b = 0; b < 5; ++b) {  // left, right, middle, x1, x2
        if (m.usButtonFlags & kDown[b]) {
            st->buttons |= 1u << b;
            ++st->presses[b];
        }
        if (m.usButtonFlags & kUp[b]) st->buttons &= ~(1u << b);
    }
}

LRESULT CALLBACK raw_wndproc(HWND hw, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_INPUT) {
        alignas(8) BYTE buf[256];
        UINT sz = sizeof buf;
        if (GetRawInputData(HRAWINPUT(lp), RID_INPUT, buf, &sz, sizeof(RAWINPUTHEADER)) != UINT(-1)) {
            const RAWINPUT* ri = reinterpret_cast<const RAWINPUT*>(buf);
            if (ri->header.dwType == RIM_TYPEMOUSE) win_mouse(ri->header.hDevice, ri->data.mouse);
        }
    } else if (msg == WM_INPUT_DEVICE_CHANGE) {  // plugged in or out: resolve devices again
        std::lock_guard lk(g_win_m);
        g_win_by_handle.clear();
    }
    return DefWindowProcW(hw, msg, wp, lp);
}

void raw_thread() {
    WNDCLASSW wc{};
    wc.lpfnWndProc = raw_wndproc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = L"vc3_rawinput";
    RegisterClassW(&wc);
    HWND hw = CreateWindowExW(0, wc.lpszClassName, L"", 0, 0, 0, 0, 0, HWND_MESSAGE, nullptr, wc.hInstance, nullptr);
    // Mice (generic desktop page, usage 2), also while the game window isn't focused. SDL only
    // registers raw mouse input in relative mouse mode, which the game doesn't use.
    RAWINPUTDEVICE rid{0x01, 0x02, RIDEV_INPUTSINK | RIDEV_DEVNOTIFY, hw};
    if (!hw || !RegisterRawInputDevices(&rid, 1, sizeof rid)) {
        std::fprintf(stderr, "[input] Raw Input unavailable (error %lu): separate mice / lightguns won't work\n", GetLastError());
        return;
    }
    MSG m;
    while (GetMessageW(&m, nullptr, 0, 0) > 0) DispatchMessageW(&m);
}

// Wiimotes: Nintendo RVL-CNT-01 (and -TR), paired with Windows over Bluetooth. Set up the IR
// camera and read the buttons + IR dots (report 0x33); the pointer math is the Linux one.
struct WinWii { std::string path, name; };
std::vector<WinWii> scan_wii_win() {
    std::vector<WinWii> out;
    if (SDL_hid_init() != 0) return out;
    for (const unsigned short pid : {0x0306, 0x0330}) {
        SDL_hid_device_info* list = SDL_hid_enumerate(0x057E, pid);
        for (SDL_hid_device_info* d = list; d; d = d->next)
            if (d->path) out.push_back({d->path, ""});
        SDL_hid_free_enumeration(list);
    }
    std::sort(out.begin(), out.end(), [](const WinWii& a, const WinWii& b) { return a.path < b.path; });
    out.erase(std::unique(out.begin(), out.end(), [](const WinWii& a, const WinWii& b) { return a.path == b.path; }), out.end());
    for (size_t i = 0; i < out.size(); ++i) out[i].name = "Wiimote " + std::to_string(i + 1);
    return out;
}

void run_wii_win(WinWii w, RawState* st, int led) {
    SDL_hid_device* d = SDL_hid_open_path(w.path.c_str());
    if (!d) {
        std::fprintf(stderr, "[input] can't open %s (pair it with Windows over Bluetooth first)\n", w.name.c_str());
        return;
    }
    auto send = [&](std::initializer_list<unsigned char> bytes) {
        unsigned char b[22] = {};  // (hidapi pads to the report length the device declares)
        size_t n = 0;
        for (const unsigned char c : bytes) b[n++] = c;
        SDL_hid_write(d, b, n);
        SDL_Delay(30);
    };
    auto write_reg = [&](unsigned addr, std::initializer_list<unsigned char> data) {  // 0x16: write registers
        unsigned char b[22] = {0x16, 0x04, (unsigned char)(addr >> 16), (unsigned char)(addr >> 8), (unsigned char)addr,
                               (unsigned char)data.size()};
        size_t n = 6;
        for (const unsigned char c : data) b[n++] = c;
        SDL_hid_write(d, b, 22);
        SDL_Delay(50);
    };
    // A Nunchuk (an extension: the status report says when one is plugged or pulled) needs report 0x37 -- buttons,
    // accelerometer, the IR dots in the 10-byte basic format and 6 extension bytes -- instead of 0x33 (12-byte extended
    // IR dots). The extension is set up unencrypted (0x55 to 0xA400F0, 0x00 to 0xA400FB).
    bool ext = false;
    auto report_mode = [&] { send({0x12, 0x00, (unsigned char)(ext ? 0x37 : 0x33)}); };
    auto setup = [&] {
        send({0x11, (unsigned char)(0x10 << (led & 3))});  // player LED
        send({0x13, 0x04});                                 // IR camera on
        send({0x1A, 0x04});
        write_reg(0xB00030, {0x08});
        write_reg(0xB00000, {0x02, 0x00, 0x00, 0x71, 0x01, 0x00, 0xAA, 0x00, 0x64});  // sensitivity
        write_reg(0xB0001A, {0x63, 0x03});
        write_reg(0xB00033, {(unsigned char)(ext ? 0x01 : 0x03)});  // basic (x, y per dot) / extended (+ size)
        write_reg(0xB00030, {0x08});
        report_mode();
    };
    setup();
    send({0x15, 0x00});  // a status report: is a Nunchuk plugged in already?
    std::fprintf(stderr, "[input] reading %s (HID)\n", w.name.c_str());
    // Report bytes 1-2 -> the Linux button bits: 0 B, 1 A, 2 Home, 3 one, 4 two, 5 plus, 6 minus,
    // 7 up, 8 down, 9 left, 10 right.
    auto bits = [](unsigned char b1, unsigned char b2) {
        unsigned v = 0;
        if (b2 & 0x04) v |= 1u << 0;
        if (b2 & 0x08) v |= 1u << 1;
        if (b2 & 0x80) v |= 1u << 2;
        if (b2 & 0x02) v |= 1u << 3;
        if (b2 & 0x01) v |= 1u << 4;
        if (b1 & 0x10) v |= 1u << 5;
        if (b2 & 0x10) v |= 1u << 6;
        if (b1 & 0x08) v |= 1u << 7;
        if (b1 & 0x04) v |= 1u << 8;
        if (b1 & 0x01) v |= 1u << 9;
        if (b1 & 0x02) v |= 1u << 10;
        return v;
    };
    // The Nunchuk's 6 bytes -> its bits: stick x / y (about 0x80 centre, up = larger), byte 5 bit 0 Z, bit 1 C (0 = down).
    auto nunchuk_bits = [](const unsigned char* e) {
        unsigned v = 0;
        if (e[0] == 0xFF && e[1] == 0xFF && e[5] == 0xFF) return v;  // (not set up yet: all 0xFF)
        constexpr int kOn = 55;
        const int x = int(e[0]) - 128, y = int(e[1]) - 128;
        if (!(e[5] & 0x02)) v |= 1u << kWiiC;
        if (!(e[5] & 0x01)) v |= 1u << kWiiZ;
        if (y > kOn) v |= 1u << kWiiStickUp;
        if (y < -kOn) v |= 1u << kWiiStickDown;
        if (x < -kOn) v |= 1u << kWiiStickLeft;
        if (x > kOn) v |= 1u << kWiiStickRight;
        return v;
    };
    unsigned core = 0, extra = 0, last = 0;
    for (;;) {
        unsigned char r[32];
        const int n = SDL_hid_read_timeout(d, r, sizeof r, 250);
        if (n < 0) {
            std::fprintf(stderr, "[input] %s disconnected\n", w.name.c_str());
            break;
        }
        if (n < 3) continue;
        if (r[0] == 0x20 && n >= 4) {  // status report (an extension plugged / pulled): reporting stops until set again
            const bool now_ext = (r[3] & 0x02) != 0;
            if (now_ext != ext) {
                ext = now_ext;
                std::fprintf(stderr, "[input] %s: Nunchuk %s\n", w.name.c_str(), ext ? "plugged in" : "unplugged");
                if (ext) write_reg(0xA400F0, {0x55}), write_reg(0xA400FB, {0x00});
                extra = 0;
                setup();  // (the IR format changes with the report)
            } else {
                report_mode();
            }
        }
        if ((r[0] >= 0x30 && r[0] <= 0x37) || (r[0] >= 0x20 && r[0] <= 0x22)) core = bits(r[1], r[2]);
        if (r[0] == 0x37 && n >= 22) extra = nunchuk_bits(r + 16);
        if ((r[0] >= 0x30 && r[0] <= 0x37) || (r[0] >= 0x20 && r[0] <= 0x22)) {
            const unsigned now = core | extra;
            for (int b = 0; b < 32; ++b)
                if ((now & ~last) >> b & 1) ++st->presses[b], ++st->cap_presses[b];
            st->buttons = now;
            last = now;
        }
        int dx[4], dy[4], dots = 0;  // the IR dots of this report (1023: not seen)
        if (r[0] == 0x33 && n >= 18) {
            for (int i = 0; i < 4; ++i) {  // extended: 3 bytes a dot
                const unsigned char* o = r + 6 + 3 * i;
                dx[i] = o[0] | ((o[2] >> 4) & 3) << 8, dy[i] = o[1] | ((o[2] >> 6) & 3) << 8;
            }
            dots = 4;
        } else if (r[0] == 0x37 && n >= 16) {
            for (int i = 0; i < 2; ++i) {  // basic: 5 bytes a pair of dots
                const unsigned char* o = r + 6 + 5 * i;
                dx[2 * i] = o[0] | ((o[2] >> 4) & 3) << 8, dy[2 * i] = o[1] | ((o[2] >> 6) & 3) << 8;
                dx[2 * i + 1] = o[3] | (o[2] & 3) << 8, dy[2 * i + 1] = o[4] | ((o[2] >> 2) & 3) << 8;
            }
            dots = 4;
        }
        if (dots) {
            float sx = 0, sy = 0;
            int seen = 0;
            for (int i = 0; i < dots && seen < 2; ++i)  // the sensor bar: midpoint of the first two dots
                if (dx[i] < 1023 && dy[i] < 1023) {
                    sx += float(dx[i]);
                    sy += float(dy[i]);
                    ++seen;
                }
            if (seen) {
                const float mx = sx / float(seen), my = sy / float(seen);
                constexpr float kGain = 1.4f;  // as on Linux
                const float nx = 0.5f + (0.5f - mx / 1024.0f) * kGain, ny = 0.5f + (my / 768.0f - 0.5f) * kGain;
                float gx, gy;
                gpu::window_to_game(nx, ny, gx, gy);
                st->x = gx;
                st->y = gy;
            }
        }
    }
    SDL_hid_close(d);
}
#endif  // _WIN32

RawState* open_raw(const std::string& name) {
    std::lock_guard lk(g_raw_m);
    auto it = g_raw.find(name);
    if (it != g_raw.end()) return it->second;
    auto* st = new RawState;
    st->name = name;
    g_raw[name] = st;
#ifdef __linux__
    for (const WiiDev& w : scan_wii())
        if (w.name == name) {
            std::thread(run_wii, w, st).detach();
            return st;
        }
    for (const EvDev& d : scan_evdev(nullptr))
        if (d.name == name) {
            std::thread(run_evdev, d, st).detach();
            return st;
        }
#endif
#ifdef _WIN32
    const std::vector<WinWii> wiis = scan_wii_win();
    for (size_t i = 0; i < wiis.size(); ++i)
        if (wiis[i].name == name) {
            std::thread(run_wii_win, wiis[i], st, int(i)).detach();
            g_win_uses_raw = true;
            return st;
        }
    {
        // A mouse / lightgun: the Raw Input thread hands it its events (also if it is plugged in later).
        bool present = false;
        for (const WinMouse& m : scan_rawinput()) present |= m.name == name;
        {
            std::lock_guard lk2(g_win_m);
            g_win_claimed[name] = st;
            g_win_by_handle.clear();
        }
        static std::once_flag once;
        std::call_once(once, [] { std::thread(raw_thread).detach(); });
        g_win_uses_raw = true;
        if (present) return st;
    }
#endif
    std::fprintf(stderr, "[input] raw device \"%s\" not found\n", name.c_str());
    return st;
}

// ---------------------------------------------------------------- bindings
struct Input {
    enum Kind { kKey, kMouse, kPad } kind;
    int code;  // SDL keycode, mouse button bit, SDL gamepad button (or 100/101 = left/right trigger)
};
struct Player {
    std::string aim = "none";
    int pad = 0;  // 1-based gamepad slot
    RawState* raw = nullptr;
    std::vector<Input> bind[kActionCount];
    float x = 320, y = 240;  // aim (game pixels)
    bool trigger_off = false;  // the trigger, held, was pulled off screen (off-screen reload)
    unsigned mouse_buttons = 0;  // system mouse (players aiming with it)
    int presses[kActionCount] = {};      // per action: presses since the last update()
    Uint64 press_ns[kActionCount] = {};  // when the first of them happened (event time, for the log)
    float aim_held_s = 0;                // how long the aim bindings have been moving it (speeds up)
};
Player g_p[2];
float g_mouse_sens[2] = {1.0f, 1.0f};  // mouse sensitivity (main thread: update() sets, handle_event() reads)
std::vector<SDL_Gamepad*> g_pads;  // connection order
RawState* g_start_raw[2] = {};  // each player's separate device from the start (kept, for switching back to it)
std::string g_start_aim[2];
// Gamepad buttons held when the pause menu closed (the B / Back that closed it): the game sees them only once they
// were let go (else Back, also the coin button, put a coin in).
std::mutex g_pad_block_m;
std::vector<std::pair<SDL_Gamepad*, int>> g_pad_block;
// Joysticks SDL doesn't know as a gamepad (light guns in joystick mode, ...), open while a player aims with one.
// Gyro aiming: each gamepad's turn (radians) since update() last took it, summed from its sensor's samples.
struct Gyro {
    double yaw = 0, pitch = 0;       // taken by update()
    float bias[3] = {0, 0, 0};       // the sensor's reading at rest (follows slow drift while the pad is held still)
    Uint64 last_ts = 0, last_ev = 0;  // the last sample's sensor time and event time (ns)
    Uint64 settle_until = 0;          // samples before this (event time, ns) are skipped: just switched on
};
std::map<SDL_JoystickID, Gyro> g_gyro;
struct Joy {
    SDL_Joystick* js;
    std::string name;  // as in the aim setting "joy:NAME" ("Name #2" for a second one of the same name)
};
std::vector<Joy> g_joys;
std::vector<SDL_Scancode> g_keys_down;  // keys held, by place (see parse)
std::vector<Input> g_test_bind, g_service_bind, g_ff_bind;  // cabinet buttons (keys; gamepad 1)
std::vector<Input> g_pause_bind;                 // the pause menu (keys; any gamepad)
std::vector<Input> g_exit_bind;                  // quit at once (keys; any gamepad; none by default)
Uint64 g_last_tick = 0;
Uint64 g_loop_gap_max_ns = 0;  // longest time between update() calls since the last report

bool pad_aim(const Player& p) { return p.aim == "pad" || p.aim == "pad_left"; }
bool started_by_recomplauncher() { static const bool on = vc3::platform::recomplauncher(); return on; }
// The system mouse drives the players aiming with it; when none does, it also moves (and its
// buttons fire for) the first player aiming with a gamepad, so mouse and stick both work.
std::string setting(int p, const char* what);
// A gamepad stick that moves the aim (not one in absolute mode: it sets the place every update, so the mouse
// couldn't move it).
bool rel_pad_aim(int i) { return pad_aim(g_p[i]) && setting(i, "pad_mode").rfind("absolute", 0) != 0; }
bool takes_system_mouse(int i) {
    if (g_p[i].aim == "mouse") return true;
    if (g_p[0].aim == "mouse" || g_p[1].aim == "mouse" || !rel_pad_aim(i)) return false;
    return i == 0 || !rel_pad_aim(0);
}

// Buttons of a player's aim device. Mice: left, right, middle, x1, x2. Wiimotes: B = left,
// A = right, Home = middle, 1 = x1, 2 = x2, plus the names plus, minus, up, down, dleft, dright; a Nunchuk's C, Z and
// its stick (nup, ndown, nleft, nright).
const char* const kDevButtons[] = {"left", "right", "middle", "x1", "x2", "plus", "minus", "up", "down", "dleft", "dright",
                                   "c", "z", "nup", "ndown", "nleft", "nright"};
int mouse_bit(const std::string& n) {
    for (int i = 0; i < int(std::size(kDevButtons)); ++i)
        if (n == kDevButtons[i]) return i;
    return -1;
}
int pad_code(const std::string& n) {
    if (n == "lefttrigger") return 100;
    if (n == "righttrigger") return 101;
    const SDL_GamepadButton b = SDL_GetGamepadButtonFromString(n.c_str());
    return b == SDL_GAMEPAD_BUTTON_INVALID ? -1 : int(b);
}
std::vector<Input> parse(const std::string& s) {
    std::vector<Input> out;
    size_t i = 0;
    while (i <= s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        const std::string tok = s.substr(i, j - i);
        i = j + 1;
        const size_t c = tok.find(':');
        if (c == std::string::npos) continue;
        const std::string kind = tok.substr(0, c), name = tok.substr(c + 1);
        if (kind == "key") {
            // Keys are matched by their place on the keyboard (scancode), not by the character the layout gives them:
            // on AZERTY the number row types & é " ' ( ..., so "key:5" (and even "key:(") never matched a press there
            // (issue #30). The stored name is the key's character in this layout; it becomes the key that types it.
            SDL_Scancode sc = SDL_SCANCODE_UNKNOWN;
            if (const SDL_Keycode k = SDL_GetKeyFromName(name.c_str()); k != SDLK_UNKNOWN) sc = SDL_GetScancodeFromKey(k, nullptr);
            if (sc == SDL_SCANCODE_UNKNOWN) sc = SDL_GetScancodeFromName(name.c_str());  // (a place's own name)
            if (sc != SDL_SCANCODE_UNKNOWN) out.push_back({Input::kKey, int(sc)});
        } else if (kind == "mouse") {
            if (const int b = mouse_bit(name); b >= 0) out.push_back({Input::kMouse, b});
        } else if (kind == "pad") {
            if (const int b = pad_code(name); b >= 0) out.push_back({Input::kPad, b});
        }
    }
    return out;
}

SDL_Gamepad* player_pad(const Player& p) {
    return p.pad >= 1 && p.pad <= int(g_pads.size()) ? g_pads[size_t(p.pad - 1)] : nullptr;
}

// VC3_TEST_GUN_ERROR=dx,dy (testing the aim calibration with a mouse): every aiming device reads that many
// 4:3 pixels off from where it points -- as a light gun that needs calibrating (the crosshair stays where it points:
// shots miss it until calibrated). Unset: none.
void gun_error(float& ex, float& ey) {
    static float x = 0.0f, y = 0.0f;
    static const bool once = [] {
        if (const char* e = std::getenv("VC3_TEST_GUN_ERROR")) {
            if (std::sscanf(e, "%f,%f", &x, &y) != 2) x = y = 0.0f;
        }
        return true;
    }();
    (void)once;
    ex = x;
    ey = y;
}
bool held(const Player& p, const Input& in) {
    switch (in.kind) {
        case Input::kKey: return std::find(g_keys_down.begin(), g_keys_down.end(), SDL_Scancode(in.code)) != g_keys_down.end();
        case Input::kMouse: {
            const unsigned b = p.raw ? p.raw->buttons.load() : p.mouse_buttons;
            return (b >> in.code) & 1;
        }
        case Input::kPad: {
            SDL_Gamepad* g = player_pad(p);
            if (!g) return false;
            if (in.code >= 100)
                return SDL_GetGamepadAxis(g, in.code == 100 ? SDL_GAMEPAD_AXIS_LEFT_TRIGGER : SDL_GAMEPAD_AXIS_RIGHT_TRIGGER) > 16000;
            const bool down = SDL_GetGamepadButton(g, SDL_GamepadButton(in.code));
            std::lock_guard lk(g_pad_block_m);
            if (!g_pad_block.empty())
                if (const auto it = std::find(g_pad_block.begin(), g_pad_block.end(), std::pair<SDL_Gamepad*, int>{g, in.code}); it != g_pad_block.end()) {
                    if (!down) g_pad_block.erase(it);  // (let go: counts again)
                    return false;
                }
            return down;
        }
    }
    return false;
}

std::string setting(int p, const char* what) {
    const std::string key = "p" + std::to_string(p + 1) + "_" + what;
    return settings::get(key.c_str());
}

// Joysticks that aren't gamepads, by the name they get in "joy:NAME" (a second one of a name: "Name #2").
std::vector<std::pair<SDL_JoystickID, std::string>> joystick_list() {
    std::vector<std::pair<SDL_JoystickID, std::string>> out;
    int n = 0;
    if (SDL_JoystickID* ids = SDL_GetJoysticks(&n)) {
        std::map<std::string, int> seen;
        for (int i = 0; i < n; ++i) {
            static const bool all = std::getenv("VC3_TEST_JOY_ALL") != nullptr;  // (testing: gamepads too)
            if (SDL_IsGamepad(ids[i]) && !all) continue;
            const char* nm = SDL_GetJoystickNameForID(ids[i]);
            std::string name = nm && *nm ? nm : "Joystick";
            if (const int k = ++seen[name]; k > 1) name += " #" + std::to_string(k);
            out.push_back({ids[i], name});
        }
        SDL_free(ids);
    }
    return out;
}

// Open the joysticks players aim with (startup, and when one is plugged in). Each feeds the player's RawState:
// axes 0 / 1 = the aim, 1:1 (centre = screen centre, full = the screen's edge), buttons 1, 2, 3, ... = the
// device buttons left, right, middle, ... ("mouse:BTN" bindings, as with a separate light gun).
void open_joysticks() {
    for (const auto& [id, name] : joystick_list()) {
        bool wanted = false;
        for (int p = 0; p < 2; ++p) wanted = wanted || setting(p, "aim") == "joy:" + name;
        if (!wanted || std::any_of(g_joys.begin(), g_joys.end(), [&](const Joy& j) { return SDL_GetJoystickID(j.js) == id; }))
            continue;
        if (SDL_Joystick* js = SDL_OpenJoystick(id)) {
            g_joys.push_back({js, name});
            std::fprintf(stderr, "[input] joystick: %s (%d axes, %d buttons)\n", name.c_str(), SDL_GetNumJoystickAxes(js),
                         SDL_GetNumJoystickButtons(js));
        }
    }
}
SDL_Joystick* player_joystick(const Player& p) {
    if (p.aim.rfind("joy:", 0) != 0) return nullptr;
    for (const Joy& j : g_joys)
        if (p.aim.compare(4, std::string::npos, j.name) == 0) return j.js;
    return nullptr;
}

}  // namespace

void apply_api_hints() {
#ifdef _WIN32
    // A Wiimote aiming for a player is read here over HID: keep SDL's own Wii remote driver off it.
    for (int p = 0; p < 2; ++p)
        if (setting(p, "aim").rfind("raw:Wiimote", 0) == 0) SDL_SetHint(SDL_HINT_JOYSTICK_HIDAPI_WII, "0");
#endif
    const std::string api = settings::get("input_api");
    // SDL picks per controller among these on Windows; restricting the set selects the API.
    if (api == "xinput") {
        SDL_SetHint(SDL_HINT_JOYSTICK_RAWINPUT, "0");
        SDL_SetHint(SDL_HINT_JOYSTICK_DIRECTINPUT, "0");
        SDL_SetHint(SDL_HINT_XINPUT_ENABLED, "1");
    } else if (api == "dinput") {
        SDL_SetHint(SDL_HINT_JOYSTICK_RAWINPUT, "0");
        SDL_SetHint(SDL_HINT_XINPUT_ENABLED, "0");
        SDL_SetHint(SDL_HINT_JOYSTICK_DIRECTINPUT, "1");
    } else if (api == "rawinput") {
        SDL_SetHint(SDL_HINT_JOYSTICK_RAWINPUT, "1");
    }
}

SDL_Joystick* g_vpad = nullptr;  // VC3_TEST_VPAD (below): its sticks, set again every update
Sint16 g_vpad_axes[4] = {};

void init() {
    SDL_InitSubSystem(SDL_INIT_GAMEPAD);
    // VC3_TEST_VPAD=lx,ly,rx,ry (testing, -1..1): a virtual gamepad with its sticks held there, as gamepad 1.
    if (const char* vp = std::getenv("VC3_TEST_VPAD")) {
        float a[4] = {0, 0, 0, 0};
        std::sscanf(vp, "%f,%f,%f,%f", &a[0], &a[1], &a[2], &a[3]);
        SDL_VirtualJoystickDesc d;
        SDL_INIT_INTERFACE(&d);
        d.type = SDL_JOYSTICK_TYPE_GAMEPAD;
        d.naxes = SDL_GAMEPAD_AXIS_COUNT;
        d.nbuttons = SDL_GAMEPAD_BUTTON_COUNT;
        d.name = "VC3 test gamepad";
        if (const SDL_JoystickID id = SDL_AttachVirtualJoystick(&d))
            if ((g_vpad = SDL_OpenJoystick(id))) {
                for (int k = 0; k < 4; ++k) g_vpad_axes[k] = Sint16(std::clamp(a[k], -1.0f, 1.0f) * 32767);
                std::fprintf(stderr, "[input] test gamepad attached (sticks %s)\n", vp);
            }
    }
    int n = 0;
    if (SDL_JoystickID* ids = SDL_GetGamepads(&n)) {
        for (int i = 0; i < n; ++i)
            if (SDL_Gamepad* g = SDL_OpenGamepad(ids[i])) g_pads.push_back(g);
        SDL_free(ids);
    }
    open_joysticks();
    for (int p = 0; p < 2; ++p) {
        Player& pl = g_p[p];
        pl.aim = setting(p, "aim");
        pl.pad = std::atoi(setting(p, "pad").c_str());
        for (int a = 0; a < kActionCount; ++a) pl.bind[a] = parse(setting(p, kActions[a]));
        if (pl.aim.rfind("raw:", 0) == 0) pl.raw = open_raw(pl.aim.substr(4));
        if (pl.aim.rfind("joy:", 0) == 0) pl.raw = new RawState{.name = pl.aim.substr(4)};  // (fed by update())
        g_start_aim[p] = pl.aim;
        g_start_raw[p] = pl.raw;
        std::fprintf(stderr, "[input] player %d: aim %s, gamepad %d\n", p + 1, pl.aim.c_str(), pl.pad);
    }
    {  // separate mice / lightguns / Wiimotes available (for bug reports)
        std::string list;
        for (const Device& d : aim_devices())
            if (d.id.rfind("raw:", 0) == 0 || d.id.rfind("joy:", 0) == 0) list += (list.empty() ? "" : ", ") + d.id.substr(d.id[0] == 'j' ? 0 : 4);
        std::fprintf(stderr, "[input] separate devices: %s\n", list.empty() ? "none" : list.c_str());
        float ex, ey;  // (parsed before the log file opens: logged here)
        gun_error(ex, ey);
        if (ex != 0.0f || ey != 0.0f) std::fprintf(stderr, "[input] test: aim reads %.0f,%.0f pixels off\n", ex, ey);
    }
    g_test_bind = parse(settings::get("test"));
    g_service_bind = parse(settings::get("service"));
    g_ff_bind = parse(settings::get("fast_forward"));
    g_pause_bind = parse(settings::get("pause"));
    g_exit_bind = parse(settings::get("exit"));
    for (SDL_Gamepad* g : g_pads) std::fprintf(stderr, "[input] gamepad: %s\n", SDL_GetGamepadName(g));
    g_last_tick = SDL_GetTicksNS();
}

// A button went down: count a press for every action bound to it (update() hands each press
// to the game, so presses shorter than one update, or several within one, all count).
void count_press(Input::Kind kind, int code, Uint64 when_ns, SDL_JoystickID pad = 0) {
    for (int i = 0; i < 2; ++i) {
        Player& p = g_p[i];
        if (kind == Input::kMouse && (p.raw || !takes_system_mouse(i))) continue;
        if (kind == Input::kPad) {
            SDL_Gamepad* g = player_pad(p);
            if (!g || SDL_GetGamepadID(g) != pad) continue;
        }
        for (int a = 0; a < kButtons; ++a)
            for (const Input& in : p.bind[a])
                if (in.kind == kind && in.code == code) {
                    if (!p.presses[a]++) p.press_ns[a] = when_ns;
                    break;
                }
    }
}

// Press Start to join (setting pad_join): Start on a gamepad no player has, while player 2 aims with a gamepad stick but
// has no gamepad of their own (none connected in their slot, or player 1's), makes it player 2's -- their own aim and
// button settings stay; the press goes on to the game as their Start. Not in netplay (one player per PC there).
void join_with(SDL_JoystickID id) {
    if (netplay::in_game() || settings::get("pad_join") == "0") return;
    int slot = 0;
    for (size_t i = 0; i < g_pads.size(); ++i)
        if (SDL_GetGamepadID(g_pads[i]) == id) slot = int(i) + 1;
    const Player &p1 = g_p[0], &p2 = g_p[1];
    if (!slot || slot == p1.pad || !pad_aim(p2)) return;
    if (player_pad(p2) && player_pad(p2) != player_pad(p1)) return;  // (player 2 has a gamepad already)
    set_aim(1, p2.aim, slot);
    settings::set("p2_pad", std::to_string(slot));
    settings::save();
    std::fprintf(stderr, "[input] gamepad %d (%s) joined as player 2\n", slot, SDL_GetGamepadName(g_pads[size_t(slot - 1)]));
}

void handle_event(const SDL_Event& e) {
    switch (e.type) {
        case SDL_EVENT_MOUSE_MOTION:  // already in game coordinates (gpu::to_screen_coords)
            // Only a player who aims with the system mouse: a gamepad player's crosshair followed the mouse too when
            // nobody aimed with it (bumping the mouse, a touchpad as mouse, moved it).
            for (int i = 0; i < 2; ++i)
                if (g_p[i].aim == "mouse") {
                    // Mouse sensitivity 100%: the crosshair follows the cursor. Otherwise (relative mouse mode,
                    // update()) the movement, scaled.
                    const float s = g_mouse_sens[i];
                    const bool rel = s != 1.0f;
                    const float nx = rel ? g_p[i].x + e.motion.xrel * s : e.motion.x;
                    const float ny = rel ? g_p[i].y + e.motion.yrel * s : e.motion.y;
                    g_p[i].x = std::clamp(nx, -io::aim_extent(), 640.0f + io::aim_extent());  // (widescreen sides)
                    g_p[i].y = std::clamp(ny, 0.0f, 480.0f);
                }
            break;
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
        case SDL_EVENT_MOUSE_BUTTON_UP: {
            int bit = -1;
            switch (e.button.button) {
                case SDL_BUTTON_LEFT: bit = 0; break;
                case SDL_BUTTON_RIGHT: bit = 1; break;
                case SDL_BUTTON_MIDDLE: bit = 2; break;
                case SDL_BUTTON_X1: bit = 3; break;
                case SDL_BUTTON_X2: bit = 4; break;
                default: break;
            }
            if (bit < 0) break;
            if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN) count_press(Input::kMouse, bit, e.button.timestamp);
            for (int i = 0; i < 2; ++i) {
                if (!takes_system_mouse(i)) continue;
                Player& p = g_p[i];
                if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN) p.mouse_buttons |= 1u << bit;
                else p.mouse_buttons &= ~(1u << bit);
            }
            break;
        }
        case SDL_EVENT_KEY_DOWN:
            if (e.key.repeat) break;
            if (std::find(g_keys_down.begin(), g_keys_down.end(), e.key.scancode) == g_keys_down.end()) g_keys_down.push_back(e.key.scancode);
            count_press(Input::kKey, int(e.key.scancode), e.key.timestamp);
            break;
        case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
            if (e.gbutton.button == SDL_GAMEPAD_BUTTON_START) join_with(e.gbutton.which);
            count_press(Input::kPad, int(e.gbutton.button), e.gbutton.timestamp, e.gbutton.which);
            break;
        case SDL_EVENT_GAMEPAD_SENSOR_UPDATE:
            if (e.gsensor.sensor == SDL_SENSOR_GYRO) {
                // Angular speed (rad/s) around x (pitch: + = nose up), y (yaw: + = turning left), z (roll).
                Gyro& gy = g_gyro[e.gsensor.which];
                if (e.gsensor.timestamp < gy.settle_until) {  // (just switched on: the first readings can jump)
                    gy.last_ts = gy.last_ev = 0;
                    break;
                }
                // Time since the last sample: the sensor's own clock, or the event's when that doesn't advance.
                double dt = 0;
                if (gy.last_ts && e.gsensor.sensor_timestamp > gy.last_ts) dt = double(e.gsensor.sensor_timestamp - gy.last_ts) * 1e-9;
                if (!(dt > 0 && dt < 0.05) && gy.last_ev && e.gsensor.timestamp > gy.last_ev) dt = double(e.gsensor.timestamp - gy.last_ev) * 1e-9;
                dt = std::clamp(dt, 0.0, 0.05);
                gy.last_ts = e.gsensor.sensor_timestamp;
                gy.last_ev = e.gsensor.timestamp;
                if (static const bool tg = std::getenv("VC3_TRACE_GYRO") != nullptr; tg) {  // (testing) per second
                    static int n = 0;
                    static double span = 0, peak = 0;
                    static Uint64 t0 = 0;
                    ++n, span += dt, peak = std::max(peak, double(std::fabs(e.gsensor.data[1])));
                    if (!t0) t0 = e.gsensor.timestamp;
                    if (e.gsensor.timestamp - t0 >= 1000000000ull) {
                        std::fprintf(stderr, "[gyro] %d samples covering %.3f s, peak yaw %.2f rad/s, sensor ts %llu, bias %.4f %.4f %.4f\n", n, span, peak,
                                     (unsigned long long)e.gsensor.sensor_timestamp, gy.bias[0], gy.bias[1], gy.bias[2]);
                        n = 0, span = peak = 0, t0 = e.gsensor.timestamp;
                    }
                }
                float r[3];
                for (int k = 0; k < 3; ++k) r[k] = e.gsensor.data[k] - gy.bias[k];
                // At rest (barely turning): the reading is the sensor's bias -- follow it slowly.
                if (std::fabs(r[0]) < 0.04f && std::fabs(r[1]) < 0.04f && std::fabs(r[2]) < 0.04f)
                    for (int k = 0; k < 3; ++k) gy.bias[k] += r[k] * 0.002f;
                // Tiny turns scaled down (hand tremor and sensor noise; no hard dead zone, so slow aiming still moves).
                auto soft = [](float v) { return v * std::min(1.0f, std::fabs(v) / 0.03f); };
                gy.pitch += soft(r[0]) * dt;
                gy.yaw += soft(r[1]) * dt;
            }
            break;
        case SDL_EVENT_GAMEPAD_AXIS_MOTION:  // analog triggers bound as buttons: count each pull
            if (e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFT_TRIGGER || e.gaxis.axis == SDL_GAMEPAD_AXIS_RIGHT_TRIGGER) {
                static std::map<std::pair<SDL_JoystickID, int>, bool> pulled;
                bool& was = pulled[{e.gaxis.which, int(e.gaxis.axis)}];
                const bool now = e.gaxis.value > 16000;
                if (now && !was)
                    count_press(Input::kPad, e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFT_TRIGGER ? 100 : 101, e.gaxis.timestamp, e.gaxis.which);
                was = now;
            }
            break;
        case SDL_EVENT_KEY_UP:
            std::erase(g_keys_down, e.key.scancode);
            break;
        case SDL_EVENT_GAMEPAD_ADDED:
            if (std::any_of(g_pads.begin(), g_pads.end(), [&](SDL_Gamepad* g) { return SDL_GetGamepadID(g) == e.gdevice.which; }))
                break;  // already open (connected before startup)
            if (SDL_Gamepad* g = SDL_OpenGamepad(e.gdevice.which)) {
                g_pads.push_back(g);
                std::fprintf(stderr, "[input] gamepad connected: %s (slot %zu)\n", SDL_GetGamepadName(g), g_pads.size());
            }
            break;
        case SDL_EVENT_JOYSTICK_ADDED:
            if (!SDL_IsGamepad(e.jdevice.which)) open_joysticks();
            break;
        case SDL_EVENT_JOYSTICK_REMOVED:
            for (size_t i = 0; i < g_joys.size(); ++i)
                if (SDL_GetJoystickID(g_joys[i].js) == e.jdevice.which) {
                    std::fprintf(stderr, "[input] joystick disconnected: %s\n", g_joys[i].name.c_str());
                    SDL_CloseJoystick(g_joys[i].js);
                    g_joys.erase(g_joys.begin() + long(i));
                    break;
                }
            break;
        case SDL_EVENT_JOYSTICK_BUTTON_DOWN:  // a joystick aim device's button: a press of the player's device button
            for (Player& p : g_p)
                if (SDL_Joystick* js = player_joystick(p); js && p.raw && SDL_GetJoystickID(js) == e.jbutton.which && e.jbutton.button < 16)
                    p.raw->presses[e.jbutton.button]++;
            break;
        case SDL_EVENT_GAMEPAD_REMOVED:
            for (size_t i = 0; i < g_pads.size(); ++i)
                if (SDL_GetGamepadID(g_pads[i]) == e.gdevice.which) {
                    SDL_CloseGamepad(g_pads[i]);
                    g_pads.erase(g_pads.begin() + long(i));
                    break;
                }
            break;
        case SDL_EVENT_WINDOW_FOCUS_LOST:
            g_keys_down.clear();
            for (Player& p : g_p) p.mouse_buttons = 0;
            break;
        default: break;
    }
}

// Rumble requests from the game thread (game_outputs), applied here on the main thread: packed strength
// low (bits 0-15), high (16-31), duration ms (32-63); 0 = none.
namespace {
std::atomic<uint64_t> g_rumble_req[2];
std::atomic<bool> g_rumble_on[2];  // each player's setting, copied by update() (the game thread only reads this)
}  // namespace

void rumble(int p, float low, float high, int ms) {
    if (p < 0 || p > 1 || !g_rumble_on[p].load(std::memory_order_relaxed)) return;
    const auto u16v = [](float v) { return uint64_t(std::clamp(v, 0.0f, 1.0f) * 65535.0f); };
    g_rumble_req[p].store(u16v(low) | u16v(high) << 16 | uint64_t(std::max(1, ms)) << 32, std::memory_order_relaxed);
}

namespace {
// A player's rumble / adaptive triggers setting (VC3_RUMBLE / VC3_ADAPTIVE_TRIGGERS, when set, for both players).
bool feel_on(int p, const char* what, const char* env) {
    if (const char* e = std::getenv(env); e && *e) return std::strcmp(e, "0") != 0;
    return setting(p, what) == "1";
}
// Player 2 on the same gamepad as player 1 (who isn't off): that gamepad follows player 1's rumble / trigger settings.
bool shares_p1_pad(int p) {
    return p == 1 && g_p[0].aim != "none" && player_pad(g_p[1]) && player_pad(g_p[1]) == player_pad(g_p[0]);
}
void apply_rumble() {
    for (int p = 0; p < 2; ++p) {
        // (a player who is off, or player 2 on player 1's gamepad: none)
        g_rumble_on[p].store(g_p[p].aim != "none" && !shares_p1_pad(p) && feel_on(p, "rumble", "VC3_RUMBLE"),
                             std::memory_order_relaxed);
        const uint64_t r = g_rumble_req[p].exchange(0, std::memory_order_relaxed);
        if (!r) continue;
        SDL_Gamepad* g = player_pad(g_p[p]);
        if (std::getenv("VC3_TRACE_OUTPUTS"))
            std::fprintf(stderr, "[input] P%d rumble %u/%u for %u ms on %s\n", p + 1, unsigned(r & 0xFFFF), unsigned((r >> 16) & 0xFFFF),
                         unsigned(r >> 32), g ? SDL_GetGamepadName(g) : "(no gamepad)");
        // (consecutive pulses one step apart: SDL doesn't resend a rumble equal to the one it last sent -- it only
        // extends that one's timer -- so with identical pulses every other shot was lost)
        static unsigned flip[2] = {};
        flip[p] ^= 1;
        const Uint16 lo = Uint16(std::max<int>(0, int(r & 0xFFFF) - int(flip[p]))), hi = Uint16((r >> 16) & 0xFFFF);
        static int refused = 0;  // (logged always, the first few: for bug reports)
        if (g && !SDL_RumbleGamepad(g, lo, hi, Uint32(r >> 32)) && (std::getenv("VC3_TRACE_OUTPUTS") || refused++ < 5))
            std::fprintf(stderr, "[input] P%d rumble refused by %s: %s\n", p + 1, SDL_GetGamepadName(g), SDL_GetError());
    }
}
}  // namespace

// ---- DualSense adaptive triggers. The fire trigger resists like the weapon in hand, via SDL_SendGamepadEffect
// with the DualSense output report's effect block (SDL's DS5EffectsState_t: byte 0 enable bits 0x04 right / 0x08
// left trigger effect, right trigger effect at 10, left at 21, 11 bytes each). Effect formats as documented by the
// community (Nielk1's DualSense trigger effect notes; zones 0-9 along the pull):
//   0x05 off; 0x21 feedback (resistance from a zone on); 0x23 galloping (a repeating two-beat pulse); 0x25 weapon (a break between two zones: a trigger
//   "click"); 0x26 vibration (from a zone on, amplitude, frequency in Hz).
namespace {
std::atomic<int> g_trig_type[2] = {-1, -1};
std::atomic<bool> g_trig_empty[2] = {false, false};
struct TrigSent { SDL_Gamepad* pad = nullptr; int key = -1000; } g_trig_sent[2];

void fx_off(uint8_t* d) { d[0] = 0x05; }
void fx_feedback(uint8_t* d, int position, int strength) {  // position 0-9, strength 1-8
    uint32_t forces = 0;
    uint16_t zones = 0;
    for (int i = position; i < 10; ++i) forces |= uint32_t(strength - 1) << (3 * i), zones |= uint16_t(1u << i);
    d[0] = 0x21, d[1] = uint8_t(zones), d[2] = uint8_t(zones >> 8);
    d[3] = uint8_t(forces), d[4] = uint8_t(forces >> 8), d[5] = uint8_t(forces >> 16), d[6] = uint8_t(forces >> 24);
}
void fx_weapon(uint8_t* d, int start, int end, int strength) {  // start 2-7, end start+1..8, strength 1-8
    const uint16_t zones = uint16_t((1u << start) | (1u << end));
    d[0] = 0x25, d[1] = uint8_t(zones), d[2] = uint8_t(zones >> 8), d[3] = uint8_t(strength - 1);
}
void fx_vibration(uint8_t* d, int position, int amplitude, int hz) {  // position 0-9, amplitude 1-8
    uint32_t amps = 0;
    uint16_t zones = 0;
    for (int i = position; i < 10; ++i) amps |= uint32_t(amplitude - 1) << (3 * i), zones |= uint16_t(1u << i);
    d[0] = 0x26, d[1] = uint8_t(zones), d[2] = uint8_t(zones >> 8);
    d[3] = uint8_t(amps), d[4] = uint8_t(amps >> 8), d[5] = uint8_t(amps >> 16), d[6] = uint8_t(amps >> 24);
    d[9] = uint8_t(hz);
}
void fx_galloping(uint8_t* d, int start, int end, int first_foot, int second_foot, int hz) {
    // a repeating two-beat pulse between zones start (0-8) and end (start+1..9); feet 0-6 / first+1..7
    const uint16_t zones = uint16_t((1u << start) | (1u << end));
    d[0] = 0x23, d[1] = uint8_t(zones), d[2] = uint8_t(zones >> 8);
    d[3] = uint8_t(((second_foot & 7) << 3) | (first_foot & 7)), d[4] = uint8_t(hz);
}
// Weapon types (hooks.cpp): 7 handgun (6: the 99-round one), 2 G36C, 3 MP7, 4 M4 shotgun, 5 M629 magnum,
// 9 SAM-92A missile launcher, 10 LMG249.
void weapon_effect(uint8_t* d, int type, bool empty) {
    if (type < 0) return fx_off(d);
    if (empty) return fx_feedback(d, 2, 2);  // out of ammo: a soft, dead pull
    switch (type) {
        case 6:
        case 7: return fx_weapon(d, 4, 6, 4);        // handgun: a light, crisp click
        case 5: return fx_weapon(d, 3, 7, 8);        // magnum: a long, heavy break
        case 4: return fx_weapon(d, 2, 6, 7);        // shotgun: heavy from early on
        case 9: return fx_weapon(d, 5, 8, 8);        // missile launcher: stiff, deep
        case 2: return fx_vibration(d, 3, 6, 11);    // G36C: rifle rattle
        case 3: return fx_vibration(d, 2, 4, 17);    // MP7: light, fast buzz
        case 10: return fx_vibration(d, 3, 8, 8);    // LMG249: heavy, slow hammering
        default: return fx_off(d);
    }
}
// The reload trigger, per weapon (whatever the magazine holds).
void reload_effect(uint8_t* d, int type) {
    switch (type) {
        case 6:
        case 7: return fx_weapon(d, 3, 5, 3);      // handgun: a short, light click
        case 5: return fx_weapon(d, 2, 6, 6);      // magnum: a heavy swing-out of the cylinder
        case 4: return fx_galloping(d, 2, 9, 1, 4, 3);  // M4 (semi-automatic): a knock per shell loaded
        case 9: return fx_feedback(d, 1, 8);       // missile launcher: stiff from the start
        case 2: return fx_weapon(d, 4, 7, 5);      // G36C: a magazine slap
        case 3: return fx_weapon(d, 5, 7, 3);      // MP7: quick and light, late
        case 10: return fx_weapon(d, 3, 8, 8);     // LMG249: a long, heavy belt change
        default: return fx_off(d);
    }
}
}  // namespace

void trigger_weapon(int p, int type, bool empty) {
    if (p < 0 || p > 1) return;
    g_trig_type[p].store(type, std::memory_order_relaxed);
    g_trig_empty[p].store(empty, std::memory_order_relaxed);
}

void update_triggers(bool off) {
    for (int p = 0; p < 2; ++p) {
        // (a player who is off: their triggers free)
        const bool on = !off && g_p[p].aim != "none" && feel_on(p, "adaptive_triggers", "VC3_ADAPTIVE_TRIGGERS");
        SDL_Gamepad* g = player_pad(g_p[p]);
        TrigSent& sent = g_trig_sent[p];
        if (shares_p1_pad(p)) {  // player 1's gamepad: theirs to set (once player 2 sent something, player 1 sends again)
            if (sent.pad) g_trig_sent[0] = TrigSent{};
            sent = TrigSent{};
            continue;
        }
        if (!g || SDL_GetGamepadType(g) != SDL_GAMEPAD_TYPE_PS5) {
            sent = TrigSent{};
            continue;
        }
        const int type = on ? g_trig_type[p].load(std::memory_order_relaxed) : -1;
        const bool empty = type >= 0 && g_trig_empty[p].load(std::memory_order_relaxed);
        // What each trigger does (Controls): firing gets the weapon's shot, reloading its reload; others stay free.
        const std::string fire = setting(p, "trigger"), reload = setting(p, "reload");
        auto role = [&](const char* name) {  // 2 fire, 1 reload, 0 neither
            return fire.find(name) != std::string::npos ? 2 : reload.find(name) != std::string::npos ? 1 : 0;
        };
        const int rr = role("pad:righttrigger"), rl = role("pad:lefttrigger");
        const int key = (type + 1) * 64 + (empty ? 32 : 0) + rr * 4 + rl;
        if (g == sent.pad && key == sent.key) continue;
        uint8_t fx[47] = {};
        // Both trigger effects, and 0x02 (audio haptics off: the motors). Without 0x02 a DualSense on Windows (USB)
        // went back to audio haptics and the rumble stopped for good (Linux was fine); rumble values / lights untouched.
        fx[0] = 0x04 | 0x08 | 0x02;
        for (int t = 0; t < 2; ++t) {
            uint8_t* d = fx + (t == 0 ? 10 : 21);
            const int r = t == 0 ? rr : rl;
            if (r == 2) weapon_effect(d, type, empty);
            else if (r == 1 && type >= 0) reload_effect(d, type);
            else fx_off(d);
        }
        const bool ok = SDL_SendGamepadEffect(g, fx, sizeof fx);
        if (std::getenv("VC3_TRACE_OUTPUTS") || !ok)
            std::fprintf(stderr, "[input] P%d adaptive triggers: weapon %d%s%s%s\n", p + 1, type, empty ? " (empty)" : "",
                         ok ? "" : " -- refused: ", ok ? "" : SDL_GetError());
        sent = {g, key};
    }
}

// Mouse sensitivity per player: separate mice scale their movement; the system mouse at other than 100% is read in
// relative mode -- not while the pause menu is open (its cursor). Every main-loop pass, paused too: update() isn't
// called while paused, and the menu came up without a cursor.
void update_mouse_mode() {
    bool want_rel = false;
    for (int i = 0; i < 2; ++i) {
        const float v = float(std::atof(setting(i, "mouse_sensitivity").c_str()));
        g_mouse_sens[i] = v > 0.05f ? v : 1.0f;
        if (g_p[i].raw) g_p[i].raw->sens.store(g_mouse_sens[i]);
#ifdef _WIN32
        // Windows: relative mouse mode takes the process's Raw Input registration, which the separate mice / light
        // guns' reader needs -- with one of those in use, a system mouse stays at 100% (follows the cursor).
        if (g_win_uses_raw && g_p[i].aim == "mouse" && !g_p[i].raw && g_mouse_sens[i] != 1.0f) {
            static bool logged = false;
            if (!logged) logged = true, std::fprintf(stderr, "[input] mouse sensitivity: 100%% for the system mouse while a separate mouse / light gun is in use\n");
            g_mouse_sens[i] = 1.0f;
        }
#endif
        if (g_p[i].aim == "mouse" && !g_p[i].raw && g_mouse_sens[i] != 1.0f) want_rel = true;
    }
    const bool menu = pause::menu_open();
    if (menu) want_rel = false;
    SDL_Window* w = SDL_GetKeyboardFocus();  // (none while the game is in the background: nothing held then)
    if (!w) return;
    if (SDL_GetWindowRelativeMouseMode(w) != want_rel) {
        const bool ok = SDL_SetWindowRelativeMouseMode(w, want_rel);
        std::fprintf(stderr, "[input] relative mouse mode %s%s%s\n", want_rel ? "on" : "off", ok ? "" : " failed: ", ok ? "" : SDL_GetError());
    }
    // The mouse stays in the game window while playing (no click lands on another window or a second screen; a
    // light gun aimed off the window stops at its edge = off screen for the off-screen reload); free in the pause menu.
    if (SDL_GetWindowMouseGrab(w) == menu) {
        const bool ok = SDL_SetWindowMouseGrab(w, !menu);
        static int told = 0;  // (the first few: a log isn't filled by pause menu use)
        if (told < 4 || !ok)
            ++told, std::fprintf(stderr, "[input] mouse %s%s%s\n", menu ? "free (pause menu)" : "locked to the game window",
                                 ok ? "" : " -- failed: ", ok ? "" : SDL_GetError());
    }
}

void update() {
    apply_rumble();
    if (io::scripted()) return;  // scripted test input drives the cabinet
    const Uint64 now = SDL_GetTicksNS();
    g_loop_gap_max_ns = std::max(g_loop_gap_max_ns, now - g_last_tick);  // (for the log)
    const float dt = std::min(0.1f, float(now - g_last_tick) * 1e-9f);
    g_last_tick = now;
#ifdef _WIN32
    // Separate devices: the absolute ones map through the game window (the system cursor, which every mouse on
    // Windows moves, stays inside it while playing: update_mouse_mode).
    if (g_win_uses_raw && !g_game_hwnd)
        if (SDL_Window* w = SDL_GetKeyboardFocus())
            g_game_hwnd = static_cast<HWND>(SDL_GetPointerProperty(SDL_GetWindowProperties(w), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
#endif
    // Joystick aim devices -> their players' RawState (aim 1:1, buttons held).
    for (Player& p : g_p)
        if (SDL_Joystick* js = player_joystick(p); js && p.raw) {
            auto axis = [&](int a) { return std::clamp(float(SDL_GetJoystickAxis(js, a)) / 32767.0f, -1.0f, 1.0f); };
            p.raw->x = 320.0f + axis(0) * (320.0f + io::aim_extent());
            p.raw->y = 240.0f + axis(1) * 240.0f;
            unsigned b = 0;
            for (int k = 0; k < std::min(16, SDL_GetNumJoystickButtons(js)); ++k)
                if (SDL_GetJoystickButton(js, k)) b |= 1u << k;
            p.raw->buttons = b;
        }
    if (g_vpad) {  // (testing: VC3_TEST_VPAD)
        const SDL_GamepadAxis ax[4] = {SDL_GAMEPAD_AXIS_LEFTX, SDL_GAMEPAD_AXIS_LEFTY, SDL_GAMEPAD_AXIS_RIGHTX, SDL_GAMEPAD_AXIS_RIGHTY};
        for (int k = 0; k < 4; ++k) SDL_SetJoystickVirtualAxis(g_vpad, ax[k], g_vpad_axes[k]);
        SDL_UpdateJoysticks();
    }
    // Presses on raw devices (counted by their reader threads), taken once per device.
    int raw_presses[2][32] = {};
    for (int i = 0; i < 2; ++i)
        if (RawState* r = g_p[i].raw; r && !(i == 1 && g_p[0].raw == r))
            for (int b = 0; b < 32; ++b) raw_presses[i][b] = r->presses[b].exchange(0);
    for (int i = 0; i < 2; ++i) {
        Player& p = g_p[i];
        // Aim
        if (p.raw) {
            p.x = p.raw->x;
            p.y = p.raw->y;
        } else if (p.aim == "pad" || p.aim == "pad_left") {
            if (SDL_Gamepad* g = player_pad(p)) {
                const bool left = p.aim == "pad_left";
                if (const std::string mode = setting(i, "pad_mode"); mode.rfind("absolute", 0) == 0) {
                    // The stick's position is the aim: centre = screen centre, full tilt = the screen's edge (with
                    // widescreen, the wide picture's edge).
                    float x = std::clamp(float(SDL_GetGamepadAxis(g, left ? SDL_GAMEPAD_AXIS_LEFTX : SDL_GAMEPAD_AXIS_RIGHTX)) / 32767.0f, -1.0f, 1.0f);
                    float y = std::clamp(float(SDL_GetGamepadAxis(g, left ? SDL_GAMEPAD_AXIS_LEFTY : SDL_GAMEPAD_AXIS_RIGHTY)) / 32767.0f, -1.0f, 1.0f);
                    if (mode == "absolute_stick") {
                        // A gamepad's thumbstick: a small centre snap (drift), full edge from ~92% tilt (sticks rarely
                        // reach 100% every way), and its round range stretched to the screen's square so the corners
                        // can be reached. (Light gun mode stays 1:1: a gun reports the square itself, exactly.)
                        constexpr float kSnap = 0.05f, kEdge = 0.92f;
                        const float r = std::hypot(x, y);
                        if (r < kSnap) {
                            x = y = 0;
                        } else {
                            const float m = std::min(1.0f, (r - kSnap) / (kEdge - kSnap));
                            const float ux = x / r, uy = y / r, sq = 1.0f / std::max(std::fabs(ux), std::fabs(uy));
                            x = std::clamp(ux * m * sq, -1.0f, 1.0f);
                            y = std::clamp(uy * m * sq, -1.0f, 1.0f);
                        }
                    }
                    p.x = 320.0f + x * (320.0f + io::aim_extent());
                    p.y = 240.0f + y * 240.0f;
                } else {
                    // (settings read each update: the pause menu can change them while playing)
                    const float dz = std::clamp(float(std::atof(setting(i, "pad_deadzone").c_str())), 0.0f, 0.5f);
                    const bool precise = setting(i, "pad_curve") == "precise";
                    auto axis = [&](SDL_GamepadAxis a) {
                        const float v = float(SDL_GetGamepadAxis(g, a)) / 32767.0f;
                        if (std::fabs(v) < dz) return 0.0f;
                        float m = std::min(1.0f, (std::fabs(v) - dz) / (1.0f - dz));
                        if (precise) m = m * m;  // slower near the centre, the same at full tilt
                        return std::copysign(m, v);
                    };
                    const float sens = [&] {
                        const float v = float(std::atof(setting(i, "pad_sensitivity").c_str()));
                        return v > 0.05f ? v : 1.0f;
                    }();
                    const float kSpeed = 700.0f * sens;  // game pixels per second at full tilt
                    p.x = std::clamp(p.x + axis(left ? SDL_GAMEPAD_AXIS_LEFTX : SDL_GAMEPAD_AXIS_RIGHTX) * kSpeed * dt, -io::aim_extent(),
                                     640.0f + io::aim_extent());
                    p.y = std::clamp(p.y + axis(left ? SDL_GAMEPAD_AXIS_LEFTY : SDL_GAMEPAD_AXIS_RIGHTY) * kSpeed * dt, 0.0f, 480.0f);
                    // Gyro aiming (setting gyro): turning the pad moves the crosshair, like a mouse; the stick still works.
                    const bool gyro = setting(i, "gyro") == "1" && SDL_GamepadHasSensor(g, SDL_SENSOR_GYRO);
                    if (gyro != SDL_GamepadSensorEnabled(g, SDL_SENSOR_GYRO)) {
                        SDL_SetGamepadSensorEnabled(g, SDL_SENSOR_GYRO, gyro);
                        if (gyro) {  // the crosshair starts in the middle; the sensor's first 0.25 s are skipped
                            Gyro& gy = g_gyro[SDL_GetGamepadID(g)];
                            gy.settle_until = SDL_GetTicksNS() + 250000000ull;
                            gy.yaw = gy.pitch = 0;
                            p.x = 320, p.y = 240;
                        }
                        std::fprintf(stderr, "[input] P%d gyro aiming %s (%s)\n", i + 1, gyro ? "on" : "off", SDL_GetGamepadName(g));
                    }
                    // A player who starts playing (Start: a new game or a continue) starts with the crosshair in the middle.
                    static bool was_playing[2] = {false, false};
                    const bool playing = g_trig_type[i].load(std::memory_order_relaxed) >= 0;
                    if (gyro && playing && !was_playing[i]) p.x = 320, p.y = 240;
                    was_playing[i] = playing;
                    // The Recenter button (gyro aiming): the crosshair to the middle, once per press.
                    static bool was_recenter[2] = {false, false};
                    bool recenter = false;
                    for (const Input& in : p.bind[kRecenter]) recenter = recenter || held(p, in);
                    if (gyro && recenter && !was_recenter[i]) {
                        p.x = 320, p.y = 240;
                        std::fprintf(stderr, "[input] %.2f s: P%d recenter\n", double(now) / 1e9, i + 1);
                    }
                    was_recenter[i] = recenter;
                    if (gyro) {
                        Gyro& gy = g_gyro[SDL_GetGamepadID(g)];
                        const float gs = [&] {
                            const float v = float(std::atof(setting(i, "gyro_sensitivity").c_str()));
                            return v > 0.05f ? v : 1.0f;
                        }();
                        // 100%: a 30 degree turn crosses the 640-pixel picture.
                        const float kPerRad = 640.0f / 0.5236f * gs;
                        p.x = std::clamp(p.x - float(gy.yaw) * kPerRad, -io::aim_extent(), 640.0f + io::aim_extent());
                        p.y = std::clamp(p.y - float(gy.pitch) * kPerRad, 0.0f, 480.0f);
                    }
                    if (auto it = g_gyro.find(SDL_GetGamepadID(g)); it != g_gyro.end()) it->second.yaw = it->second.pitch = 0;
                }
            }
        } else if (p.aim == "mouse" && started_by_recomplauncher()) {
            // Started from RecompLauncher (often a handheld or a TV with only a gamepad, and no launcher of ours
            // to pick the aiming device in first): a player aiming with the mouse who picks up their gamepad (the
            // one in their slot) aims with either stick too, the way a relative stick does (dead zone, curve and
            // speed from the gamepad settings). The mouse still sets the aim whenever it moves. Not when the other
            // player aims with that same gamepad. Started any other way, the mouse alone aims, as always.
            SDL_Gamepad* g = player_pad(p);
            const Player& o = g_p[1 - i];
            if (g && !(pad_aim(o) && player_pad(o) == g)) {
                const float dz = std::clamp(float(std::atof(setting(i, "pad_deadzone").c_str())), 0.0f, 0.5f);
                const bool precise = setting(i, "pad_curve") == "precise";
                auto axis = [&](SDL_GamepadAxis a) {
                    const float v = float(SDL_GetGamepadAxis(g, a)) / 32767.0f;
                    if (std::fabs(v) < dz) return 0.0f;
                    float m = std::min(1.0f, (std::fabs(v) - dz) / (1.0f - dz));
                    if (precise) m = m * m;
                    return std::copysign(m, v);
                };
                const float ax = std::clamp(axis(SDL_GAMEPAD_AXIS_LEFTX) + axis(SDL_GAMEPAD_AXIS_RIGHTX), -1.0f, 1.0f);
                const float ay = std::clamp(axis(SDL_GAMEPAD_AXIS_LEFTY) + axis(SDL_GAMEPAD_AXIS_RIGHTY), -1.0f, 1.0f);
                if (ax != 0 || ay != 0) {
                    const float v = float(std::atof(setting(i, "pad_sensitivity").c_str()));
                    const float kSpeed = 700.0f * (v > 0.05f ? v : 1.0f);  // as a relative stick
                    p.x = std::clamp(p.x + ax * kSpeed * dt, -io::aim_extent(), 640.0f + io::aim_extent());
                    p.y = std::clamp(p.y + ay * kSpeed * dt, 0.0f, 480.0f);
                }
            }
        }
        // Aim bindings (keys / buttons): aim "keys", or alongside a relative gamepad stick. Slow at first for
        // fine aiming, full speed after ~0.4 s held.
        if (p.aim == "keys" || rel_pad_aim(i)) {
            auto down = [&](int a) {
                for (const Input& in : p.bind[a])
                    if (held(p, in)) return true;
                return false;
            };
            const float dx = float(down(9)) - float(down(8)), dy = float(down(7)) - float(down(6));
            if (dx != 0 || dy != 0) {
                const float sens = [&] {
                    const float v = float(std::atof(setting(i, "pad_sensitivity").c_str()));
                    return v > 0.05f ? v : 1.0f;
                }();
                p.aim_held_s += dt;
                const float speed = 700.0f * sens * (0.3f + 0.7f * std::min(1.0f, p.aim_held_s / 0.4f));
                p.x = std::clamp(p.x + dx * speed * dt, -io::aim_extent(), 640.0f + io::aim_extent());
                p.y = std::clamp(p.y + dy * speed * dt, 0.0f, 480.0f);
            } else {
                p.aim_held_s = 0;
            }
        }
        if (std::getenv("VC3_TRACE_AIM")) {  // (testing) the aim, when it moved
            static float last[2][2] = {{-1, -1}, {-1, -1}};
            if (std::fabs(p.x - last[i][0]) >= 1 || std::fabs(p.y - last[i][1]) >= 1) {
                last[i][0] = p.x;
                last[i][1] = p.y;
                std::fprintf(stderr, "[input] %.2f s: P%d aim %.0f, %.0f\n", double(now) / 1e9, i + 1, p.x, p.y);
            }
        }
        bool st[kButtons];
        int pr[kButtons];
        for (int a = 0; a < kButtons; ++a) {
            st[a] = false;
            pr[a] = p.presses[a];
            p.presses[a] = 0;
            for (const Input& in : p.bind[a]) {
                st[a] = st[a] || held(p, in);
                if (in.kind == Input::kMouse && p.raw && in.code < 32) pr[a] += raw_presses[i][in.code];
            }
        }
        if (p.aim == "none")  // (Aiming device None: the player is off, buttons too)
            for (int a = 0; a < kButtons; ++a) st[a] = false, pr[a] = 0;
        // Off-screen reload (option): a trigger pull with the aim at the edge of what it can reach (where a
        // light gun pointed away from the screen ends up) is a reload; that pull stays one until it's let go (else
        // moving back onto the screen with the trigger held would fire).
        if (pr[0] > 0) {
            const float ext = io::aim_extent();
            const bool edge = p.x <= -ext + 0.5f || p.x >= 640.0f + ext - 0.5f || p.y <= 0.5f || p.y >= 479.5f;
            p.trigger_off = edge && settings::get("offscreen_reload") == "1";  // (read each time: the pause menu can switch it)
        } else if (!st[0]) {
            p.trigger_off = false;
        }
        if (p.trigger_off) st[1] = true, st[0] = false, pr[0] = 0;
        // Turbo fire cheat on its own button (cheat_turbo 2): while the Turbo button is held, the trigger is pulled 2 polls,
        // let go 2 (~15 shots a second, a pull at once; as jvs.cpp) with a gun that fires once per pull; a machine gun's trigger is
        // just held. Made here, as the trigger itself: netplay sends it like any other pull.
        {
            static const bool rapid_mode = std::getenv("VC3_CHEAT_TURBO") && std::atoi(std::getenv("VC3_CHEAT_TURBO")) == 2;
            static Uint64 rapid_since[2] = {0, 0};
            static long long rapid_phase[2] = {-1, -1};
            bool rapid = false;
            if (rapid_mode && p.aim != "none" && !p.trigger_off)
                for (const Input& in : p.bind[kRapid]) rapid = rapid || held(p, in);
            if (!rapid) {
                rapid_since[i] = 0, rapid_phase[i] = -1;
            } else {
                if (!rapid_since[i]) rapid_since[i] = now;
                constexpr Uint64 kHalf = 2'000'000'000ull / 60;  // 2 polls
                const long long phase = (long long)((now - rapid_since[i]) / kHalf);
                const bool pulled = !io::single_shot_weapon(i) || phase % 2 == 0;  // (a machine gun: held)
                const bool single = io::single_shot_weapon(i);
                if (phase != rapid_phase[i] && phase % 2 == 0 && (single || rapid_phase[i] < 0)) {  // a new pull
                    if (!pr[0]) p.press_ns[0] = now;
                    ++pr[0];
                }
                rapid_phase[i] = phase;
                st[0] = st[0] || pulled;
            }
        }
        // Reload = the gun's screen sensor reading "off screen"; the game reloads from that
        // alone. No trigger with it: an automatic weapon (G36C) keeps a trigger pull made off
        // screen and fires that round once the gun points back at the screen.
        io::set_player(i, p.x, p.y, st[1]);
        const long long t = (long long)now;
        io::set_button(i, io::kTrigger, pr[0], st[0], (long long)p.press_ns[0], t);
        io::set_button(i, io::kPedal, pr[2], st[2], (long long)p.press_ns[2], t);
        io::set_button(i, io::kChange, pr[3], st[3], (long long)p.press_ns[3], t);
        io::set_button(i, io::kStart, pr[4], st[4], (long long)p.press_ns[4], t);
        io::set_button(i, io::kCoin, pr[5], st[5], (long long)p.press_ns[5], t);
    }
    Player cab;  // test / service: keys, gamepad 1, the system mouse's buttons
    cab.pad = 1;
    cab.mouse_buttons = takes_system_mouse(0) ? g_p[0].mouse_buttons : 0;
    bool test = false, service = false;
    for (const Input& in : g_test_bind) test = test || held(cab, in);
    for (const Input& in : g_service_bind) service = service || held(cab, in);
    io::set_test_service(test, service);
    bool ff = false;
    for (const Input& in : g_ff_bind) ff = ff || held(cab, in);
    gpu::set_fast_forward(ff);
}

namespace {
bool matches(const std::vector<Input>& bind, const SDL_Event& e) {
    for (const Input& in : bind) {
        if (in.kind == Input::kKey && e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat && int(e.key.scancode) == in.code) return true;
        if (in.kind == Input::kPad && in.code < 100 && e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN && int(e.gbutton.button) == in.code)
            return true;
    }
    return false;
}
}  // namespace

bool is_exit_event(const SDL_Event& e) { return matches(g_exit_bind, e); }

bool is_pause_event(const SDL_Event& e) {
    for (const Input& in : g_pause_bind) {
        if (in.kind == Input::kKey && e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat && int(e.key.scancode) == in.code) return true;
        if (in.kind == Input::kPad && in.code < 100 && e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN && int(e.gbutton.button) == in.code)
            return true;
    }
    return false;
}

void release_held() {
    g_keys_down.clear();
    for (Player& p : g_p) p.mouse_buttons = 0;
    std::lock_guard lk(g_pad_block_m);
    g_pad_block.clear();
    for (SDL_Gamepad* g : g_pads)
        for (int b = 0; b < SDL_GAMEPAD_BUTTON_COUNT; ++b)
            if (SDL_GetGamepadButton(g, SDL_GamepadButton(b))) g_pad_block.push_back({g, b});
}

double take_loop_gap_ms() {
    const double ms = double(g_loop_gap_max_ns) / 1e6;
    g_loop_gap_max_ns = 0;
    return ms;
}

// Aiming device / gamepad changed while playing (set_aim, pause menu): crosshair() reads them on the renderer's thread.
std::mutex g_aim_m;

void set_aim(int p, const std::string& aim, int pad) {
    if (p < 0 || p > 1) return;
    std::lock_guard lk(g_aim_m);
    Player& pl = g_p[p];
    if (pl.aim == aim && pl.pad == pad) return;
    const bool same_device = pl.aim == aim;
    pl.aim = aim;
    pl.pad = pad;
    if (!same_device) {
        // A separate mouse / light gun / Wiimote / joystick only as the one the player started with (its reader runs on).
        pl.raw = aim == g_start_aim[p] ? g_start_raw[p] : nullptr;
        pl.mouse_buttons = 0;
        pl.x = 320, pl.y = 240;  // (the crosshair starts from the middle)
        pl.trigger_off = false;
    }
    std::fprintf(stderr, "[input] player %d: aim %s, gamepad %d (changed while playing)\n", p + 1, aim.c_str(), pad);
}

std::string start_aim(int p) { return p >= 0 && p <= 1 ? g_start_aim[p] : std::string(); }

std::string gamepad_name(int slot) {
    return slot >= 1 && slot <= int(g_pads.size()) ? SDL_GetGamepadName(g_pads[size_t(slot - 1)]) : std::string();
}

std::atomic<float> g_cal_dx[2] = {0.0f, 0.0f}, g_cal_dy[2] = {0.0f, 0.0f};
void test_gun_error(float& ex, float& ey) { gun_error(ex, ey); }

void calibration_offset(int p, float& dx, float& dy) {
    dx = g_cal_dx[p & 1].load(std::memory_order_relaxed);
    dy = g_cal_dy[p & 1].load(std::memory_order_relaxed);
}
void set_calibration_offset(int p, float dx, float dy) {
    g_cal_dx[p & 1] = dx;
    g_cal_dy[p & 1] = dy;
}
bool crosshair(int p, float& x, float& y) {
    if (netplay::sync_active()) {
        // Netplay: this PC's player aims with this PC's Player 1 controls (drawn live, without the input delay);
        // the other player's crosshair is where the game has their aim (both players see both).
        if ((p & 1) != netplay::my_player()) {
            io::aim_point(p & 1, x, y);
            return true;
        }
        p = 0;
    }
    std::lock_guard lk(g_aim_m);
    const Player& pl = g_p[p & 1];
    float ex, ey;
    test_gun_error(ex, ey);
    if (ex != 0.0f || ey != 0.0f) {  // VC3_TEST_GUN_ERROR: the crosshair stays where the player points
        x = pl.x;
        y = pl.y;
    } else {  // where the shots land (a saved calibration moves them)
        x = pl.x + g_cal_dx[p & 1].load(std::memory_order_relaxed);
        y = pl.y + g_cal_dy[p & 1].load(std::memory_order_relaxed);
    }
    if (pl.aim == "none") return false;
    if (pad_aim(pl)) return player_pad(pl) != nullptr || takes_system_mouse(p & 1);
    return true;  // mouse, raw mouse / lightgun / Wiimote
}


bool pad_lacks_gyro(int p) {
    SDL_Gamepad* g = player_pad(g_p[p & 1]);
    return g && !SDL_GamepadHasSensor(g, SDL_SENSOR_GYRO);
}
bool pad_not_dualsense(int p) {
    SDL_Gamepad* g = player_pad(g_p[p & 1]);
    return g && SDL_GetGamepadType(g) != SDL_GAMEPAD_TYPE_PS5;
}
int raw_device_press(const std::string& aim) {
    // (Wiimotes only: their buttons reach no SDL event. Opening one here starts its reader; the game keeps it.)
    if (aim.rfind("raw:Wiimote", 0) != 0) return -1;
    RawState* st = open_raw(aim.substr(4));
    int first = -1;
    for (int b = 0; b < int(std::size(kDevButtons)); ++b)
        if (st->cap_presses[b].exchange(0) > 0 && first < 0) first = b;
    return first;
}
const char* device_button_name(int n) { return n >= 0 && n < int(std::size(kDevButtons)) ? kDevButtons[n] : nullptr; }

std::vector<Device> aim_devices() {
    std::vector<Device> d = {{"mouse", "System mouse"}, {"pad_left", "Gamepad (left stick)"},
                             {"pad", "Gamepad (right stick)"}, {"keys", "Keyboard / buttons (Aim up/down/left/right)"}};
    for (const std::string& n : raw_device_names()) d.push_back({"raw:" + n, n + " (raw)"});
    for (const auto& j : joystick_list()) d.push_back({"joy:" + j.second, j.second + " (joystick, absolute)"});
#ifdef __linux__
    for (const WiiDev& w : scan_wii()) d.push_back({"raw:" + w.name, w.name + " (IR pointer, sensor bar)"});
#endif
#ifdef _WIN32
    for (const WinWii& w : scan_wii_win()) d.push_back({"raw:" + w.name, w.name + " (IR pointer, sensor bar; experimental)"});
#endif
    d.push_back({"none", "None (player off)"});  // always last, after the separate devices too
    return d;
}

std::vector<std::string> unopenable_devices() {
#ifdef __linux__
    std::lock_guard lk(g_denied_m);
    return g_denied;
#else
    return {};
#endif
}

bool aim_usb_id(const std::string& aim, uint16_t& vendor, uint16_t& product) {
    vendor = product = 0;
    if (aim.rfind("raw:", 0) == 0) {
        const std::string name = aim.substr(4);
#ifdef __linux__
        for (const EvDev& d : scan_evdev(nullptr))
            if (d.name == name) vendor = d.vendor, product = d.product;
#elif defined(_WIN32)
        for (const WinMouse& m : scan_rawinput())
            if (m.name == name) {
                std::string up = m.path;
                for (char& c : up) c = char(std::toupper((unsigned char)c));
                const size_t v = up.find("VID_"), pp = up.find("PID_");
                if (v != std::string::npos && pp != std::string::npos) {
                    vendor = uint16_t(std::strtoul(up.substr(v + 4, 4).c_str(), nullptr, 16));
                    product = uint16_t(std::strtoul(up.substr(pp + 4, 4).c_str(), nullptr, 16));
                }
            }
#endif
    } else if (aim.rfind("joy:", 0) == 0) {
        for (const auto& [id, name] : joystick_list())
            if (name == aim.substr(4)) vendor = SDL_GetJoystickVendorForID(id), product = SDL_GetJoystickProductForID(id);
    }
    return vendor || product;
}

std::vector<std::string> raw_device_names(bool* access_ok) {
    std::vector<std::string> out;
#ifdef __linux__
    for (const EvDev& d : scan_evdev(access_ok)) out.push_back(d.name);
#elif defined(_WIN32)
    for (const WinMouse& m : scan_rawinput()) out.push_back(m.name);
    if (access_ok) *access_ok = true;
#else
    if (access_ok) *access_ok = true;
#endif
    return out;
}

}  // namespace vc3::io::input
