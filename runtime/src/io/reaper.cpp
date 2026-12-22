#include "io/reaper.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "io/input.h"
#include "io/outputs.h"
#include "netplay.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <setupapi.h>
#include <devguid.h>
#else
#include <dirent.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>
#include <cerrno>
#endif

namespace vc3::io::reaper {
namespace {

// Retro Shooter's USB ids: vendor 0483, product 5750 + the gun's player switch (5750 player 1, 5751 player 2; 5752 /
// 5753 for 3 / 4 assumed). The serial port and the mouse of one gun have the same ids.
constexpr uint16_t kVendor = 0x0483, kProductFirst = 0x5750;
int switch_number(uint16_t vendor, uint16_t product) {
    return vendor == kVendor && product >= kProductFirst && product <= kProductFirst + 3 ? product - kProductFirst + 1 : 0;
}

enum : int { kShot = 1, kEmpty = 2, kReload = 4, kHit = 8 };
constexpr double kGapMs = 80;         // between two commands to one gun (its slide's cycle)
constexpr double kLockDelayMs = 115;  // the slide lock (Z0) only after the last shot's recoil

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// ---- serial ports --------------------------------------------------------------------------------------------------
struct Port {
    std::string name;  // COM5 / ttyACM0
    int number = 0;    // the gun's player switch (1-4)
};

#ifdef _WIN32
using Handle = HANDLE;
const Handle kNoHandle = INVALID_HANDLE_VALUE;

std::vector<Port> find_ports() {
    std::vector<Port> out;
    HDEVINFO set = SetupDiGetClassDevsA(&GUID_DEVCLASS_PORTS, nullptr, nullptr, DIGCF_PRESENT);
    if (set == INVALID_HANDLE_VALUE) return out;
    SP_DEVINFO_DATA d{};
    d.cbSize = sizeof d;
    for (DWORD i = 0; SetupDiEnumDeviceInfo(set, i, &d); ++i) {
        char hw[512] = {}, name[32] = {};
        SetupDiGetDeviceRegistryPropertyA(set, &d, SPDRP_HARDWAREID, nullptr, reinterpret_cast<BYTE*>(hw), sizeof hw - 2, nullptr);
        std::string up = hw;
        for (char& c : up) c = char(std::toupper(static_cast<unsigned char>(c)));
        const size_t v = up.find("VID_"), p = up.find("PID_");
        if (v == std::string::npos || p == std::string::npos) continue;
        const int n = switch_number(uint16_t(std::strtoul(up.substr(v + 4, 4).c_str(), nullptr, 16)),
                                    uint16_t(std::strtoul(up.substr(p + 4, 4).c_str(), nullptr, 16)));
        if (!n) continue;
        HKEY k = SetupDiOpenDevRegKey(set, &d, DICS_FLAG_GLOBAL, 0, DIREG_DEV, KEY_READ);
        if (k == INVALID_HANDLE_VALUE) continue;
        DWORD size = sizeof name - 1;
        RegQueryValueExA(k, "PortName", nullptr, nullptr, reinterpret_cast<BYTE*>(name), &size);
        RegCloseKey(k);
        if (!std::strncmp(name, "COM", 3)) out.push_back({name, n});
    }
    SetupDiDestroyDeviceInfoList(set);
    return out;
}

Handle open_port(const std::string& name, std::string& why) {
    const std::string path = "\\\\.\\" + name;
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD e = GetLastError();
        why = e == ERROR_ACCESS_DENIED ? "in use by another program (MAMEHooker, Hook of the Reaper, ...): left to it"
                                       : "can't be opened (error " + std::to_string(e) + ")";
        return h;
    }
    DCB dcb{};
    dcb.DCBlength = sizeof dcb;
    GetCommState(h, &dcb);
    dcb.BaudRate = 115200;
    dcb.ByteSize = 8;
    dcb.Parity = NOPARITY;
    dcb.StopBits = ONESTOPBIT;
    dcb.fBinary = TRUE;
    dcb.fParity = FALSE;
    dcb.fOutxCtsFlow = dcb.fOutxDsrFlow = dcb.fOutX = dcb.fInX = dcb.fDsrSensitivity = FALSE;
    dcb.fDtrControl = DTR_CONTROL_ENABLE;
    dcb.fRtsControl = RTS_CONTROL_ENABLE;
    SetCommState(h, &dcb);
    COMMTIMEOUTS t{50, 0, 300, 0, 300};
    SetCommTimeouts(h, &t);
    PurgeComm(h, PURGE_RXCLEAR | PURGE_TXCLEAR);
    return h;
}
bool write_port(Handle h, const char* c) {
    DWORD n = 0;
    return WriteFile(h, c, 2, &n, nullptr) && n == 2;
}
void close_port(Handle h) { CloseHandle(h); }
#else
using Handle = int;
const Handle kNoHandle = -1;

std::string read_line(const std::string& path) {
    std::string s;
    if (std::FILE* f = std::fopen(path.c_str(), "r")) {
        char b[64] = {};
        if (std::fgets(b, sizeof b, f)) s = b;
        std::fclose(f);
    }
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
    return s;
}

std::vector<Port> find_ports() {
    std::vector<Port> out;
    DIR* d = opendir("/sys/class/tty");
    if (!d) return out;
    while (dirent* e = readdir(d)) {
        if (std::strncmp(e->d_name, "ttyACM", 6)) continue;
        // .../usbN/N-x/N-x:1.0 (the interface) -> the USB device above it has the ids
        char real[1024];
        const std::string link = std::string("/sys/class/tty/") + e->d_name + "/device";
        if (!realpath(link.c_str(), real)) continue;
        std::string dev = real;
        dev = dev.substr(0, dev.find_last_of('/'));
        const int n = switch_number(uint16_t(std::strtoul(read_line(dev + "/idVendor").c_str(), nullptr, 16)),
                                    uint16_t(std::strtoul(read_line(dev + "/idProduct").c_str(), nullptr, 16)));
        if (n) out.push_back({e->d_name, n});
    }
    closedir(d);
    // VC3_TEST_REAPER=/dev/pts/N:S (testing): a pseudo-terminal as a gun with player switch S.
    if (const char* t = std::getenv("VC3_TEST_REAPER"); t && std::strchr(t, ':'))
        out.push_back({std::string(t, std::strchr(t, ':')), std::atoi(std::strchr(t, ':') + 1)});
    std::sort(out.begin(), out.end(), [](const Port& a, const Port& b) { return a.name < b.name; });
    return out;
}

// Another program (QMamehook, ...) has the port open: Linux lets several open it, so this looks in /proc.
bool open_elsewhere(const std::string& path) {
    char want[1024];
    if (!realpath(path.c_str(), want)) return false;
    const std::string self = std::to_string(getpid());
    bool found = false;
    if (DIR* d = opendir("/proc")) {
        while (dirent* e = readdir(d)) {
            if (found || e->d_name[0] < '1' || e->d_name[0] > '9' || self == e->d_name) continue;
            const std::string fds = std::string("/proc/") + e->d_name + "/fd";
            if (DIR* f = opendir(fds.c_str())) {
                while (dirent* x = readdir(f)) {
                    char target[1024];
                    const ssize_t n = readlink((fds + "/" + x->d_name).c_str(), target, sizeof target - 1);
                    if (n > 0 && (target[n] = 0, !std::strcmp(target, want))) {
                        found = true;
                        break;
                    }
                }
                closedir(f);
            }
        }
        closedir(d);
    }
    return found;
}

Handle open_port(const std::string& name, std::string& why) {
    const std::string path = name[0] == '/' ? name : "/dev/" + name;
    if (open_elsewhere(path)) {
        why = "in use by another program (QMamehook, ...): left to it";
        return -1;
    }
    const int fd = open(path.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd < 0) {
        why = errno == EACCES || errno == EPERM ? "not allowed: add yourself to the group that owns " + path +
                                                      " (uucp or dialout), then log in again"
                                                : std::string(std::strerror(errno));
        return fd;
    }
    termios t{};
    tcgetattr(fd, &t);
    cfmakeraw(&t);
    cfsetispeed(&t, B115200);
    cfsetospeed(&t, B115200);
    t.c_cflag |= CLOCAL | CREAD;
    t.c_cflag &= ~(CSTOPB | PARENB | CRTSCTS);
    tcsetattr(fd, TCSANOW, &t);
    fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) & ~O_NONBLOCK);
    ioctl(fd, TIOCEXCL);  // (ours while the game runs: no other program opens it meanwhile)
    tcflush(fd, TCIOFLUSH);
    return fd;
}
bool write_port(Handle h, const char* c) { return write(h, c, 2) == 2; }
void close_port(Handle h) { close(h); }
#endif

// ---- the guns ------------------------------------------------------------------------------------------------------
struct Gun {
    Port port;
    Handle h = kNoHandle;
    int pending = 0, led = 5;
    double last_sent = 0, last_shot = -1e9;
    unsigned shots = 0;
};
std::mutex g_mu;
std::condition_variable g_cv;
std::vector<Gun> g_guns;
int g_map[2] = {-1, -1};  // player -> gun index
std::thread g_thread;
std::atomic<bool> g_quit{false}, g_on{false};
std::map<std::string, int> g_failed;  // port name -> tries that failed (told once)
bool g_auto = true;  // setting "outputs" auto: a connected output tool (MAMEHooker, ...) drives the guns instead

// The game's side, per player (update(); the game thread).
struct PlayerState {
    bool playing = false;
    int rounds = 0, size = 1, weapon = -1, since_shot = 1000;
};
PlayerState g_pl[2];

void post(int player, int events, int led) {
    std::lock_guard lk(g_mu);
    const int i = g_map[player];
    if (i < 0 || i >= int(g_guns.size())) return;
    Gun& g = g_guns[size_t(i)];
    if (events & kReload) g.pending &= ~(kShot | kEmpty);  // (the old magazine's leftovers are over)
    if (events & kShot) g.led = led, g.shots++;
    g.pending |= events;
    g_cv.notify_all();
}

// The command due now for gun g (or null), and how long until one may be due.
const char* next_command(Gun& g, double now, double& wait) {
    static const char* const kShots[6] = {"Z1", "Z1", "Z2", "Z3", "Z4", "Z5"};  // Zn: recoil, n LEDs orange (rounds left)
    wait = 1000;
    if (!g.pending) return nullptr;
    if (now - g.last_sent < kGapMs) return wait = kGapMs - (now - g.last_sent), nullptr;
    const char* c = nullptr;
    if (g.pending & kReload) g.pending &= ~kReload, c = "Z6";  // the slide home, LEDs full
    else if (g.pending & kShot) g.pending &= ~kShot, g.last_shot = now, c = kShots[std::clamp(g.led, 1, 5)];
    else if (g.pending & kHit) g.pending &= ~kHit, c = "ZZ";  // rumble
    else if (now - g.last_shot < kLockDelayMs) return wait = kLockDelayMs - (now - g.last_shot), nullptr;
    else g.pending &= ~kEmpty, c = "Z0";  // empty: the slide stays back
    g.last_sent = now;
    wait = 0;
    return c;
}

// The gun switch number (1-4) of the Reaper each player picked as their aiming device (its USB ids); 0: none.
// (Netplay: this PC's player, with the Player 1 controls.) The aiming devices are fixed for the run: looked up once.
void wanted(int num[2]) {
    static int cached[2] = {-1, -1};
    if (cached[0] < 0) {
        std::string aim[2];
        if (netplay::in_game()) aim[netplay::my_player() & 1] = io::input::start_aim(0);
        else aim[0] = io::input::start_aim(0), aim[1] = io::input::start_aim(1);
        for (int p = 0; p < 2; ++p) {
            uint16_t v = 0, pr = 0;
            if (!aim[p].rfind("raw:", 0) || !aim[p].rfind("joy:", 0)) io::input::aim_usb_id(aim[p], v, pr);
            cached[p] = switch_number(v, pr);
        }
    }
    num[0] = cached[0], num[1] = cached[1];
}

// Which port is whose (indices into ports; -1 none): only a gun picked as a player's aiming device; any other keeps
// its own recoil.
void pick(const std::vector<Port>& ports, int map[2]) {
    int num[2];
    wanted(num);
    std::vector<bool> used(ports.size(), false);
    map[0] = map[1] = -1;
    for (int p = 0; p < 2; ++p)
        for (size_t i = 0; i < ports.size() && num[p]; ++i)
            if (!used[i] && map[p] < 0 && ports[i].number == num[p]) map[p] = int(i), used[i] = true;
}

void take_over(Gun& g) {
    write_port(g.h, "ZS");  // external control: the game's commands only
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    write_port(g.h, "Z6");  // slide home, LEDs full
    g.last_sent = now_ms();
}

void hand_back(Gun& g) {
    write_port(g.h, "Z6");
    std::this_thread::sleep_for(std::chrono::milliseconds(90));
    write_port(g.h, "ZX");  // back to the gun's own control
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    close_port(g.h);
    g.h = kNoHandle;
}

// Every 2 s: guns plugged in / out (opened, handed back), players mapped; in between, the commands as they are due.
void run() {
    int num[2];
    wanted(num);
    if (!num[0] && !num[1]) return;  // (no Reaper picked as an aiming device: nothing to do, ever)
    std::fprintf(stderr, "[reaper] picked as an aiming device:%s%s\n", num[0] ? " player 1" : "", num[1] ? " player 2" : "");
    bool need_scan = true;  // a picked gun not held (not found yet, busy, unplugged): looked for every 2 s
    // Auto: a few seconds first, for an output tool already running to connect and open the ports of the guns it drives.
    const double started = now_ms();
    double next_scan = started + (g_auto ? 4000 : 0);
    bool tool_told = false;
    std::unique_lock lk(g_mu);
    while (!g_quit) {
        const double now = now_ms();
        if (need_scan && now >= next_scan) {
            next_scan = now + 2000;
            // (Auto: a gun whose port an output tool such as MAMEHooker opened first is that tool's: opening it fails.)
            if (const bool tool = g_auto && io::outputs::clients() > 0; tool != tool_told) {
                tool_told = tool;
                if (tool) std::fprintf(stderr, "[reaper] an output tool (MAMEHooker, ...) is connected: guns it drives are left to it\n");
            }
            lk.unlock();
            if (std::getenv("VC3_TRACE_REAPER")) std::fprintf(stderr, "[reaper] looking for the guns\n");
            const std::vector<Port> ports = find_ports();
            lk.lock();
            // the guns players use now
            int want[2];
            lk.unlock();
            pick(ports, want);
            lk.lock();
            auto wanted = [&](const std::string& name) {
                for (int p = 0; p < 2; ++p)
                    if (want[p] >= 0 && ports[size_t(want[p])].name == name) return true;
                return false;
            };
            // unplugged / no player's any more: handed back (not under the lock -- the game posts)
            std::vector<Gun> back;
            for (size_t i = 0; i < g_guns.size();)
                if (!wanted(g_guns[i].port.name)) back.push_back(g_guns[i]), g_guns.erase(g_guns.begin() + long(i));
                else ++i;
            if (!back.empty()) {
                g_map[0] = g_map[1] = -1;
                lk.unlock();
                for (Gun& g : back) {
                    const bool there = std::any_of(ports.begin(), ports.end(), [&](const Port& p) { return p.name == g.port.name; });
                    if (there) hand_back(g);
                    else close_port(g.h);
                    std::fprintf(stderr, "[reaper] %s: %s\n", g.port.name.c_str(), there ? "no player's: back to its own control" : "unplugged");
                }
                lk.lock();
            }
            // newly a player's: taken over
            for (int p = 0; p < 2; ++p) {
                if (want[p] < 0) continue;
                const Port& port = ports[size_t(want[p])];
                if (std::any_of(g_guns.begin(), g_guns.end(), [&](const Gun& g) { return g.port.name == port.name; })) continue;
                std::string why;
                lk.unlock();
                const Handle h = open_port(port.name, why);
                lk.lock();
                if (h == kNoHandle) {
                    if (g_failed[port.name]++ == 0) std::fprintf(stderr, "[reaper] %s (Retro Shooter %d): %s\n", port.name.c_str(), port.number, why.c_str());
                    continue;
                }
                Gun g;
                g.port = port;
                g.h = h;
                lk.unlock();
                take_over(g);
                lk.lock();
                std::fprintf(stderr, "[reaper] %s (Retro Shooter %d): the game's recoil, LEDs and rumble\n", port.name.c_str(), port.number);
                g_guns.push_back(g);
            }
            for (int p = 0; p < 2; ++p) {
                int m = -1;
                for (size_t i = 0; i < g_guns.size() && want[p] >= 0; ++i)
                    if (g_guns[i].port.name == ports[size_t(want[p])].name) m = int(i);
                if (m != g_map[p] && m >= 0)
                    std::fprintf(stderr, "[reaper] player %d: %s (Retro Shooter %d)\n", p + 1, g_guns[size_t(m)].port.name.c_str(), g_guns[size_t(m)].port.number);
                g_map[p] = m;
            }
            need_scan = (num[0] && g_map[0] < 0) || (num[1] && g_map[1] < 0);
        }
        double wait = need_scan ? next_scan - now : 1000;
        for (size_t i = 0; i < g_guns.size();) {
            Gun& g = g_guns[i];
            double w = 0;
            if (const char* c = next_command(g, now_ms(), w)) {
                if (std::getenv("VC3_TRACE_REAPER")) std::fprintf(stderr, "[reaper] %s %s\n", g.port.name.c_str(), c);
                if (!write_port(g.h, c)) {  // unplugged (or gone): looked for again
                    std::fprintf(stderr, "[reaper] %s: gone (unplugged?); looking for it every 2 s\n", g.port.name.c_str());
                    close_port(g.h);
                    g_guns.erase(g_guns.begin() + long(i));
                    for (int& m : g_map) m = m == int(i) ? -1 : m > int(i) ? m - 1 : m;  // (the other player's gun stays)
                    need_scan = true;
                    next_scan = now_ms() + 2000;
                    continue;
                }
            }
            wait = std::min(wait, w);
            ++i;
        }
        g_cv.wait_for(lk, std::chrono::microseconds(int64_t(std::max(wait, 0.0) * 1000) + 500));
    }
    std::vector<Gun> back;
    back.swap(g_guns);
    g_map[0] = g_map[1] = -1;
    lk.unlock();
    for (Gun& g : back) hand_back(g);
    if (!back.empty()) std::fprintf(stderr, "[reaper] guns back to their own control\n");
}

}  // namespace

void start() {
    const char* e = std::getenv("VC3_OUTPUTS");  // auto (or unset) / reaper: on; mame, 0: off
    if (e && (!std::strcmp(e, "0") || !std::strcmp(e, "mame"))) return;
    g_auto = !e || std::strcmp(e, "reaper") != 0;
    if (g_on.exchange(true)) return;
    g_quit = false;
    g_thread = std::thread(run);
}

void stop() {
    if (!g_on.exchange(false)) return;
    {
        std::lock_guard lk(g_mu);
        g_quit = true;
        g_cv.notify_all();
    }
    if (g_thread.joinable()) g_thread.join();
}

void update(int player, bool playing, int rounds, int weapon, bool shot, bool hit) {
    if (!g_on || player < 0 || player > 1) return;
    PlayerState& s = g_pl[player];
    if (!playing) {
        s.playing = false;
        return;
    }
    ++s.since_shot;
    if (!s.playing || weapon != s.weapon) {  // in the game / another weapon: a fresh magazine
        s.size = std::max(rounds, 1);
        post(player, kReload, 5);
    } else if (rounds > s.rounds && !shot) {
        s.size = std::max(s.size, rounds);
        if (s.since_shot > 3) post(player, kReload, 5);  // (just after a shot: the infinite ammo cheat's refill)
    }
    if (shot) {
        s.since_shot = 0;
        s.size = std::max(s.size, rounds + 1);
        const int led = rounds <= 0 ? 1 : std::clamp((rounds * 5 + s.size - 1) / s.size, 1, 5);
        post(player, kShot | (rounds <= 0 ? kEmpty : 0), led);
    }
    if (hit) post(player, kHit, 0);
    s.playing = true;
    s.rounds = rounds;
    s.weapon = weapon;
}

}  // namespace vc3::io::reaper
