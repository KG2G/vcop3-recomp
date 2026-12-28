// Netplay (see netplay.h). Adapted from hotd3-recomp's netplay (lockstep, lobby).
#include "netplay.h"
#include "i18n.h"

#include "det.h"
#include "io/jvs.h"
#include "platform.h"
#include "settings.h"
#include "updater.h"
#include "vc3/memory.h"
#include "vc3/recomp.h"

#include <SDL3/SDL.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
using sock_t = SOCKET;
static constexpr sock_t kNoSock = INVALID_SOCKET;
static void close_sock(sock_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using sock_t = int;
static constexpr sock_t kNoSock = -1;
static void close_sock(sock_t s) { ::close(s); }
#endif

namespace vc3::gpu {
int det_gpu_load();
void det_cost_adapt(int dir, uint32_t frame);
}
namespace vc3::netplay {
namespace {

// Packets: "VC3N", protocol version, type, then the type's fields (little endian).
constexpr char kMagic[4] = {'V', 'C', '3', 'N'};
constexpr uint8_t kProto = 2;  // (2: Host Input Authority, synced pause switch)
// (Read once: the network thread must not call getenv while the main thread sets variables.)
bool g_trace_on() { static const bool on = std::getenv("VC3_NETPLAY_TRACE") != nullptr; return on; }
int g_test_latency() { static const int ms = std::getenv("VC3_NETPLAY_TEST_LATENCY") ? std::atoi(std::getenv("VC3_NETPLAY_TEST_LATENCY")) : 0; return ms; }
enum Type : uint8_t { kHello = 1, kWelcome, kDeny, kLobby, kRequest, kReady, kPing, kPong, kBye, kSyncIn, kSyncHash, kReturn, kSyncAuth };

constexpr auto kResend = std::chrono::milliseconds(400);  // hello / lobby / ping repeats
constexpr auto kJoinTimeout = std::chrono::seconds(15);   // no answer from the host
constexpr auto kLostTimeout = std::chrono::seconds(15);   // nothing heard while connected
using Clock = std::chrono::steady_clock;

// What both sides must match: the release (not when it was compiled: the Windows and Linux builds of a
// release are compiled apart, and play together).
std::string build_id() { return updater::current_version(); }

std::mutex g_mu;
Status g_st;
std::atomic<bool> g_in_game{false};
std::atomic<int> g_ping_dev{0};  // the round trip's typical deviation from its average (ms, smoothed)
sockaddr_in g_peer{};
uint16_t g_host_port = kDefaultPort;  // (host) the port hosted on, to host again after a game
std::string g_join_address;           // (guest) the address joined, to join again after a game
constexpr uint16_t kAspectUnknown = 0xffff;
uint16_t g_my_aspect = 0;                // (guest) this PC's picture shape, told to the host
uint16_t g_guest_aspect = kAspectUnknown;  // (host) the guest's
sock_t g_sock = kNoSock;
std::thread g_thread;
std::atomic<bool> g_run{false};
Clock::time_point g_last_heard, g_started;
// Guest: a settings change asked of the host (repeated until its lobby has it, for 3 s), and the Ready mark
// wanted (repeated; dropped when the host's settings change).
bool g_pending = false;
Lobby g_pending_lobby;
Clock::time_point g_pending_since;
bool g_want_ready = false;
uint32_t g_ready_for = 0;  // the settings_seq the Ready mark was given for

bool same_settings(const Lobby& a, const Lobby& b) {
    return a.host_slot == b.host_slot && a.delay_auto == b.delay_auto && a.delay_frames == b.delay_frames &&
           a.difficulty == b.difficulty && a.life == b.life && a.collision == b.collision && a.looseness == b.looseness &&
           a.region == b.region && a.cheats == b.cheats && a.weapon == b.weapon &&
           a.host_authority == b.host_authority && a.synced_pause == b.synced_pause;
}
void copy_settings(Lobby& to, const Lobby& from) {
    to.host_slot = from.host_slot; to.delay_auto = from.delay_auto; to.delay_frames = from.delay_frames;
    to.difficulty = from.difficulty; to.life = from.life; to.collision = from.collision; to.looseness = from.looseness;
    to.region = from.region; to.cheats = from.cheats; to.weapon = from.weapon;
    to.host_authority = from.host_authority; to.synced_pause = from.synced_pause;
}

struct Buf {
    uint8_t b[1400];
    size_t n = 0;
    void u8(uint8_t v) { if (n < sizeof b) b[n++] = v; }
    void u16(uint16_t v) { u8(uint8_t(v)); u8(uint8_t(v >> 8)); }
    void u32(uint32_t v) { for (int i = 0; i < 4; ++i) u8(uint8_t(v >> (8 * i))); }
    void u64(uint64_t v) { for (int i = 0; i < 8; ++i) u8(uint8_t(v >> (8 * i))); }
    void str(const std::string& s) {
        const size_t k = std::min<size_t>(s.size(), 64);
        u8(uint8_t(k));
        for (size_t i = 0; i < k; ++i) u8(uint8_t(s[i]));
    }
};
struct Reader {
    const uint8_t* p;
    size_t n, at = 0;
    bool ok = true;
    uint8_t u8() { if (at >= n) { ok = false; return 0; } return p[at++]; }
    uint16_t u16() { const uint16_t lo = u8(); return uint16_t(lo | uint16_t(u8()) << 8); }
    uint32_t u32() { uint32_t v = 0; for (int i = 0; i < 4; ++i) v |= uint32_t(u8()) << (8 * i); return v; }
    uint64_t u64() { uint64_t v = 0; for (int i = 0; i < 8; ++i) v |= uint64_t(u8()) << (8 * i); return v; }
    std::string str() { const size_t k = u8(); std::string s; for (size_t i = 0; i < k && ok; ++i) s += char(u8()); return s; }
};

// Text from the other PC (or typed): plain printable ASCII only, at most `max` characters. Names and messages are only
// ever shown and logged as text (never run, never a format string); this also keeps control characters, newlines (the
// log, settings.ini) and odd bytes out.
std::string clean(const std::string& s, size_t max) {
    std::string o;
    for (char c : s) {
        if (o.size() >= max) break;
        if (c >= 0x20 && c <= 0x7e) o += c;
    }
    while (!o.empty() && o.back() == ' ') o.pop_back();
    while (!o.empty() && o.front() == ' ') o.erase(o.begin());
    return o;
}
constexpr size_t kNameMax = 12;

Buf packet(Type t) {
    Buf b;
    for (char c : kMagic) b.u8(uint8_t(c));
    b.u8(kProto);
    b.u8(t);
    return b;
}
uint8_t game_value(uint8_t v, uint8_t lo, uint8_t hi) { return v == kMenu ? kMenu : std::clamp(v, lo, hi); }
// (values from the other PC go into the game: only ones the options offer)
uint8_t weapon_value(uint8_t v) {
    for (uint8_t ok : {0, 3, 4, 5, 6, 10, 11, 99})
        if (v == ok) return v;
    return 0;
}
uint16_t aspect_value(uint16_t v) { return v == 0 || v == 0xFFFF ? v : std::clamp<uint16_t>(v, 1000, 4000); }
void put_lobby(Buf& b, const Lobby& l) {
    b.u32(l.seq); b.u32(l.settings_seq); b.u8(l.host_slot); b.u8(l.delay_auto); b.u8(l.delay_frames);
    b.u8(l.difficulty); b.u8(l.life); b.u8(l.collision); b.u8(l.looseness); b.u8(l.region); b.u8(l.cheats); b.u8(l.weapon);
    b.u8(l.host_ready); b.u8(l.guest_ready); b.u8(l.starting); b.u8(l.delay_fixed); b.u16(l.aspect_milli);
    b.u8(l.host_authority); b.u8(l.synced_pause);
}
Lobby get_lobby(Reader& r) {
    Lobby l;
    l.seq = r.u32(); l.settings_seq = r.u32(); l.host_slot = r.u8() & 1; l.delay_auto = r.u8() & 1;
    l.delay_frames = std::clamp<uint8_t>(r.u8(), 1, 10);
    l.difficulty = game_value(r.u8(), 0, 4); l.life = game_value(r.u8(), 1, 9); l.collision = game_value(r.u8(), 1, 5);
    l.looseness = game_value(r.u8(), 0, 9); l.region = game_value(r.u8(), 0, 1); l.cheats = r.u8() & 63; l.weapon = weapon_value(r.u8());
    l.host_ready = r.u8() & 1; l.guest_ready = r.u8() & 1; l.starting = r.u8() & 1;
    l.delay_fixed = std::clamp<uint8_t>(r.u8(), 1, 12); l.aspect_milli = [](uint16_t v) { return v ? std::clamp<uint16_t>(v, 1000, 4000) : uint16_t(0); }(r.u16());
    l.host_authority = r.u8() & 1; l.synced_pause = r.u8() & 1;
    return l;
}

void send_to(const Buf& b, const sockaddr_in& to) {
    if (g_sock == kNoSock) return;
    if (sendto(g_sock, reinterpret_cast<const char*>(b.b), int(b.n), 0, reinterpret_cast<const sockaddr*>(&to), sizeof to) < 0) {
        static int told = 0;  // (a few lines only: this runs every frame in a game)
#ifdef _WIN32
        const int e = WSAGetLastError();
#else
        const int e = errno;
#endif
        if (told < 5) ++told, std::fprintf(stderr, "[netplay] sending failed (error %d)\n", e);
    }
}
void send_peer(const Buf& b) { send_to(b, g_peer); }

std::string addr_text(const sockaddr_in& a) {
    char ip[64] = "?";
    inet_ntop(AF_INET, &a.sin_addr, ip, sizeof ip);
    return std::string(ip) + ":" + std::to_string(ntohs(a.sin_port));
}
bool same_addr(const sockaddr_in& a, const sockaddr_in& b) {
    return a.sin_addr.s_addr == b.sin_addr.s_addr && a.sin_port == b.sin_port;
}
uint64_t now_us() { return uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count()); }

void send_lobby_locked() {  // (host)
    Buf b = packet(kLobby);
    put_lobby(b, g_st.lobby);
    send_peer(b);
}

void sync_lost(const char* why);  // (lockstep: ends the game)
void sync_back_to_lobby();        // (lockstep: the other player went back to the lobby)
void lose(const char* why) {      // (g_mu held)
    std::fprintf(stderr, "[netplay] %s\n", why);
    if (g_in_game) sync_lost(why);
    g_st.message = why;
    g_st.state = g_st.is_host ? State::Hosting : State::Idle;
    g_st.peer_name.clear();
    g_st.peer_address.clear();
    g_st.ping_ms = -1;
    g_st.lobby = Lobby{};
    if (g_st.is_host) load_saved(g_st.lobby);
    if (!g_st.is_host || g_in_game) g_run = false;  // a guest stops; a host goes on listening (in the launcher)
}

void on_sync(Type t, Reader& r);  // (lockstep, in game; below)

void handle(const uint8_t* p, size_t n, const sockaddr_in& from) {
    if (n < 6 || std::memcmp(p, kMagic, 4) || p[4] != kProto) return;
    Reader r{p + 6, n - 6};
    const Type t = Type(p[5]);
    std::lock_guard lk(g_mu);
    const bool from_peer = g_st.state == State::Connected && same_addr(from, g_peer);
    if (from_peer && (t == kSyncIn || t == kSyncHash || t == kSyncAuth)) {
        g_last_heard = Clock::now();
        on_sync(t, r);
        return;
    }
    if (g_st.is_host) {
        if (t == kHello) {
            const std::string name = clean(r.str(), kNameMax), build = clean(r.str(), 64);
            if (!r.ok) return;
            const uint16_t aspect = r.u16();
            if (g_st.state == State::Connected && !from_peer) {
                Buf b = packet(kDeny);
                b.str("The host already has a player");
                send_to(b, from);
                return;
            }
            if (build != build_id()) {
                Buf b = packet(kDeny);
                b.str("Different version");
                send_to(b, from);
                g_st.message = name + " tried to join with a different version";
                std::fprintf(stderr, "[netplay] a player tried to join with version %s\n", build.c_str());
                return;
            }
            if (g_in_game && !from_peer) return;  // (in game: nobody new)
            if (g_st.state != State::Connected) {
                g_peer = from;
                g_st.state = State::Connected;
                g_guest_aspect = r.ok ? aspect_value(aspect) : kAspectUnknown;
                g_st.peer_name = name.empty() ? "Player" : name;
                g_st.peer_address = addr_text(from);
                g_st.message = g_st.peer_name + " joined";
                std::fprintf(stderr, "[netplay] a player joined from %s\n", g_st.peer_address.c_str());
                g_st.lobby = Lobby{};
                load_saved(g_st.lobby);
                g_st.lobby.seq = 1;
                g_st.lobby.settings_seq = 1;
            }
            g_last_heard = Clock::now();
            Buf b = packet(kWelcome);
            b.str(g_st.my_name);
            send_peer(b);
            send_lobby_locked();
            return;
        }
        if (!from_peer) return;
        g_last_heard = Clock::now();
        if (t == kRequest) {
            const Lobby want = get_lobby(r);
            if (!r.ok) return;
            Lobby& l = g_st.lobby;
            if (!l.starting && !same_settings(want, l)) {
                copy_settings(l, want);
                l.host_ready = l.guest_ready = 0;
                ++l.settings_seq;
                ++l.seq;
            }
            send_lobby_locked();
        } else if (t == kReady) {
            const uint8_t ready = r.u8() & 1;
            const uint32_t for_seq = r.u32();
            if (!r.ok) return;
            if (ready && for_seq != g_st.lobby.settings_seq) return;  // (a Ready given before the last settings change)
            if (g_st.lobby.guest_ready != ready && !g_st.lobby.starting) {
                g_st.lobby.guest_ready = ready;
                ++g_st.lobby.seq;
                send_lobby_locked();
            }
        }
    } else {
        if (!same_addr(from, g_peer)) return;  // (guest: only the host we asked for)
        if (t == kWelcome) {
            const std::string name = clean(r.str(), kNameMax);
            if (!r.ok) return;
            if (g_st.state != State::Connected) {
                g_st.state = State::Connected;
                g_st.peer_name = name.empty() ? "Host" : name;
                g_st.peer_address = addr_text(from);
                g_st.message.clear();
                std::fprintf(stderr, "[netplay] connected to the host at %s\n", g_st.peer_address.c_str());
            }
            g_last_heard = Clock::now();
            return;
        }
        if (t == kDeny) {
            std::string why = clean(r.str(), 120);
            if (why.rfind("Different version", 0) == 0) why = "The host is running a different version of the game: use the same release";
            std::fprintf(stderr, "[netplay] the host said no: %s\n", why.c_str());
            g_st.message = why;
            g_st.state = State::Idle;
            g_run = false;
            return;
        }
        if (g_st.state != State::Connected) return;
        g_last_heard = Clock::now();
        if (t == kLobby) {
            const Lobby l = get_lobby(r);
            if (!r.ok || (l.seq < g_st.lobby.seq && l.seq != 1)) return;
            if (l.settings_seq != g_ready_for) g_want_ready = false;  // settings changed: Ready again
            g_st.lobby = l;
            if (g_pending) {
                if (same_settings(l, g_pending_lobby) || Clock::now() - g_pending_since > std::chrono::seconds(3))
                    g_pending = false;
                else
                    copy_settings(g_st.lobby, g_pending_lobby);  // (still shown as asked until the host has it)
            }
        }
    }
    if (t == kPing && from_peer) {
        const uint64_t stamp = r.u64();
        if (!r.ok) return;
        Buf b = packet(kPong);
        b.u64(stamp);
        send_peer(b);
    } else if (t == kPong && from_peer) {
        const uint64_t stamp = r.u64(), now = now_us();
        if (!r.ok || stamp > now) return;
        const int ms = int((now - stamp + 500) / 1000);
        if (g_st.ping_ms >= 0) g_ping_dev = (g_ping_dev.load() * 3 + std::abs(ms - g_st.ping_ms) + 2) / 4;
        g_st.ping_ms = g_st.ping_ms < 0 ? ms : (g_st.ping_ms * 3 + ms + 2) / 4;
    } else if (t == kReturn && from_peer && g_in_game) {
        static bool told = false;  // (the notice comes a few times)
        if (!told) std::fprintf(stderr, "[netplay] the other player went back to the lobby\n");
        told = true;
        sync_back_to_lobby();
    } else if (t == kBye && from_peer) {
        lose(g_st.is_host ? "The other player left" : "The host closed the lobby");
    }
}

void loop() {
    auto next_send = Clock::now();
    struct Held { Clock::time_point due; std::vector<uint8_t> data; sockaddr_in from; };
    std::vector<Held> held;  // (VC3_NETPLAY_TEST_LATENCY=ms: every packet received is held that long)
    const int test_latency = g_test_latency();
    while (g_run) {
        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(g_sock, &fds);
        timeval tv{0, test_latency > 0 ? 1000 : 10000};
        if (select(int(g_sock) + 1, &fds, nullptr, nullptr, &tv) > 0) {
            for (int k = 0; k < 32; ++k) {
                uint8_t buf[1500];
                sockaddr_in from{};
                socklen_t fl = sizeof from;
                const int n = int(recvfrom(g_sock, reinterpret_cast<char*>(buf), sizeof buf, 0, reinterpret_cast<sockaddr*>(&from), &fl));
                if (n <= 0) break;
                if (test_latency > 0) {
                    held.push_back({Clock::now() + std::chrono::milliseconds(test_latency), std::vector<uint8_t>(buf, buf + n), from});
                    continue;
                }
                handle(buf, size_t(n), from);
                if (!g_run) break;
            }
        }
        if (!held.empty()) {
            const auto t = Clock::now();
            size_t i = 0;
            for (; i < held.size() && held[i].due <= t; ++i) handle(held[i].data.data(), held[i].data.size(), held[i].from);
            held.erase(held.begin(), held.begin() + long(i));
        }
        const auto now = Clock::now();
        std::lock_guard lk(g_mu);
        if (g_st.state == State::Connected && now - g_last_heard > kLostTimeout) {
            lose(g_in_game ? "Timed out: nothing heard from the other player" : "Connection lost");
            continue;
        }
        if (g_st.state == State::Joining && now - g_started > kJoinTimeout) {
            g_st.message = "No answer from the host. Check the address and the port; the host's firewall must allow UDP on that port "
                           "(and over the internet, the host's router must forward it).";
            std::fprintf(stderr, "[netplay] no answer from %s\n", addr_text(g_peer).c_str());
            g_st.state = State::Idle;
            g_run = false;
            break;
        }
        if (now < next_send) continue;
        next_send = now + kResend;
        if (g_st.state == State::Joining) {
            Buf b = packet(kHello);
            b.str(g_st.my_name);
            b.str(build_id());
            b.u16(g_my_aspect);
            send_peer(b);
        } else if (g_st.state == State::Connected) {
            Buf ping = packet(kPing);
            ping.u64(now_us());
            send_peer(ping);
            if (g_in_game) continue;
            if (g_st.is_host) {
                send_lobby_locked();
            } else {
                if (g_pending) {
                    Buf b = packet(kRequest);
                    put_lobby(b, g_pending_lobby);
                    send_peer(b);
                }
                if (g_want_ready != bool(g_st.lobby.guest_ready)) {
                    Buf b = packet(kReady);
                    b.u8(g_want_ready);
                    b.u32(g_ready_for);
                    send_peer(b);
                }
            }
        }
    }
}

bool net_init(std::string& err) {
#ifdef _WIN32
    static bool done = false;
    if (!done) {
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) { err = "Windows networking didn't start"; return false; }
        done = true;
    }
#endif
    (void)err;
    return true;
}

bool open_socket(uint16_t port, std::string& err) {
    if (!net_init(err)) return false;
    g_sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (g_sock == kNoSock) { err = "Couldn't open a network socket"; return false; }
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_ANY);
    a.sin_port = htons(port);
    if (bind(g_sock, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) {
        close_sock(g_sock);
        g_sock = kNoSock;
        err = port ? "Port " + std::to_string(port) + " is already in use on this PC" : "Couldn't open a network port";
        return false;
    }
#ifdef _WIN32
    u_long nb = 1;
    ioctlsocket(g_sock, FIONBIO, &nb);
#else
    fcntl(g_sock, F_SETFL, fcntl(g_sock, F_GETFL, 0) | O_NONBLOCK);
#endif
    return true;
}

void stop_thread() {
    g_run = false;
    if (g_thread.joinable()) g_thread.join();
    if (g_sock != kNoSock) { close_sock(g_sock); g_sock = kNoSock; }
}

void start_thread() {
    g_trace_on();
    g_test_latency();  // (read here, before the network thread runs)
    g_run = true;
    g_started = Clock::now();
    g_thread = std::thread(loop);
}

int delay_for(int rtt_ms, int dev_ms) {
    return std::clamp(int(std::ceil((rtt_ms / 2.0 + 1.5 * dev_ms + 12.0) / 16.6667)), 1, 12);
}

// A lobby value as a setting ("menu" or a number).
std::string to_setting(uint8_t v) { return v == kMenu ? "menu" : std::to_string(v); }

}  // namespace

void load_saved(Lobby& l) {
    // The game settings: the lobby's own, apart from playing alone (until the host changes them in a lobby: Normal,
    // export, no cheats).
    const char* const* normal = settings::preset_values("normal");
    l.difficulty = game_value(uint8_t(std::atoi(normal[0])), 0, 4);
    l.life = game_value(uint8_t(std::atoi(normal[1])), 1, 9);
    l.collision = game_value(uint8_t(std::atoi(normal[2])), 1, 5);
    l.looseness = game_value(uint8_t(std::atoi(normal[3])), 0, 9);
    // The game's version: the host's language's (Japan for Japanese, else export; both PCs play the host's). No cheats.
    l.region = i18n::language() == i18n::Lang::kJa ? 0 : 1;
    l.cheats = 0;
    l.weapon = 0;
    // The lobby's own: "slot,auto,frames" and, once the host changed them in a lobby, its game settings
    // ("...,difficulty,life,collision,looseness,region,cheats,weapon") and then ",host authority,synced pause".
    unsigned o[12] = {0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 1};
    const std::string t = settings::get("netplay_lobby");
    const int n = t.empty() ? 0 : std::sscanf(t.c_str(), "%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u", &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &o[6],
                                             &o[7], &o[8], &o[9], &o[10], &o[11]);
    l.host_slot = uint8_t(std::min(o[0], 1u));
    l.delay_auto = uint8_t(std::min(o[1], 1u));
    l.delay_frames = uint8_t(std::clamp(o[2], 1u, 10u));
    if (n >= 10) {
        l.difficulty = game_value(uint8_t(std::min(o[3], 255u)), 0, 4);
        l.life = game_value(uint8_t(std::min(o[4], 255u)), 1, 9);
        l.collision = game_value(uint8_t(std::min(o[5], 255u)), 1, 5);
        l.looseness = game_value(uint8_t(std::min(o[6], 255u)), 0, 9);
        // (o[7]: a Region saved by an earlier version: the language decides it now)
        l.cheats = uint8_t(o[8] & 63);
        l.weapon = uint8_t(std::min(o[9], 255u));
    }
    l.host_authority = uint8_t(std::min(o[10], 1u));
    l.synced_pause = uint8_t(std::min(o[11], 1u));
}

static void save_lobby(const Lobby& l) {
    char t[96];
    std::snprintf(t, sizeof t, "%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u", l.host_slot, l.delay_auto, l.delay_frames, l.difficulty, l.life,
                  l.collision, l.looseness, l.region, l.cheats, l.weapon, l.host_authority, l.synced_pause);
    if (settings::get("netplay_lobby") == t) return;
    settings::set("netplay_lobby", t);
    settings::save();
}

uint16_t my_aspect_milli();

bool host(const std::string& name, uint16_t port, std::string& err) {
    disconnect();
    if (!open_socket(port, err)) return false;
    g_host_port = port;
    {
        std::lock_guard lk(g_mu);
        g_st = Status{};
        g_st.state = State::Hosting;
        g_st.is_host = true;
        g_st.my_name = clean(name, kNameMax).empty() ? "Host" : clean(name, kNameMax);
        load_saved(g_st.lobby);
        g_st.message = "Waiting for the other player on port " + std::to_string(port);
    }
    std::fprintf(stderr, "[netplay] hosting on UDP port %u\n", unsigned(port));
    start_thread();
    return true;
}

bool join(const std::string& name, const std::string& address, std::string& err) {
    disconnect();
    std::string hostpart = address;
    uint16_t port = kDefaultPort;
    hostpart.erase(std::remove_if(hostpart.begin(), hostpart.end(), [](char c) { return c == ' ' || c == '\t'; }), hostpart.end());
    if (const size_t c = hostpart.rfind(':'); c != std::string::npos) {
        const int p = std::atoi(hostpart.c_str() + c + 1);
        if (p <= 0 || p > 65535) { err = "The port after ':' isn't a number from 1 to 65535"; return false; }
        port = uint16_t(p);
        hostpart.resize(c);
    }
    if (hostpart.empty()) { err = "Enter the host's IP address"; return false; }
    if (!net_init(err)) return false;
    addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_DGRAM;
    if (getaddrinfo(hostpart.c_str(), nullptr, &hints, &res) != 0 || !res) { err = "Couldn't find the address " + hostpart; return false; }
    sockaddr_in to{};
    std::memcpy(&to, res->ai_addr, sizeof to);
    freeaddrinfo(res);
    to.sin_port = htons(port);
    if (!open_socket(0, err)) return false;
    g_join_address = address;
    g_my_aspect = my_aspect_milli();
    {
        std::lock_guard lk(g_mu);
        g_st = Status{};
        g_st.state = State::Joining;
        g_st.is_host = false;
        g_st.my_name = clean(name, kNameMax).empty() ? "Player" : clean(name, kNameMax);
        g_st.message = "Connecting to " + addr_text(to) + "...";
        std::fprintf(stderr, "[netplay] joining %s\n", addr_text(to).c_str());
        g_peer = to;
        g_pending = false;
        g_want_ready = false;
        g_ready_for = 0;
    }
    start_thread();
    return true;
}

void disconnect() {
    {
        std::lock_guard lk(g_mu);
        if (g_st.state == State::Connected) {
            const Buf b = packet(kBye);
            for (int i = 0; i < 3; ++i) send_peer(b);  // (no answer awaited: sent a few times)
        }
    }
    stop_thread();
    std::lock_guard lk(g_mu);
    std::string keep = g_st.message;
    if (g_st.state == State::Connected || g_st.state == State::Hosting) keep = g_st.is_host ? "You closed the lobby." : "You left the lobby.";
    else if (g_st.state == State::Joining) keep = "You stopped joining.";
    g_st = Status{};
    g_st.message = keep;
}

Status status() {
    if (!g_run && g_thread.joinable()) stop_thread();
    std::lock_guard lk(g_mu);
    return g_st;
}

void change_settings(const Lobby& want) {
    std::lock_guard lk(g_mu);
    if (g_st.state != State::Connected || g_st.lobby.starting) return;
    Lobby& l = g_st.lobby;
    if (same_settings(want, l)) return;
    if (g_st.is_host) {
        copy_settings(l, want);
        save_lobby(l);
        l.host_ready = l.guest_ready = 0;
        ++l.settings_seq;
        ++l.seq;
        send_lobby_locked();
    } else {
        g_pending = true;
        g_pending_lobby = want;
        g_pending_since = Clock::now();
        Buf b = packet(kRequest);
        put_lobby(b, want);
        send_peer(b);
        copy_settings(l, want);  // shown at once
        l.host_ready = l.guest_ready = 0;
        g_want_ready = false;
    }
}

void set_ready(bool ready) {
    std::lock_guard lk(g_mu);
    if (g_st.state != State::Connected || g_st.lobby.starting) return;
    if (g_st.is_host) {
        if (g_st.lobby.host_ready == uint8_t(ready)) return;
        g_st.lobby.host_ready = ready;
        ++g_st.lobby.seq;
        send_lobby_locked();
    } else {
        g_want_ready = ready;
        g_ready_for = g_st.lobby.settings_seq;
        g_st.lobby.guest_ready = ready;  // shown at once
        Buf b = packet(kReady);
        b.u8(ready);
        b.u32(g_ready_for);
        send_peer(b);
    }
}

// This PC's picture shape in thousandths (0: 4:3), from its Widescreen setting ("Match display": the screen).
uint16_t my_aspect_milli() {
    const std::string ws = settings::get("widescreen");
    double a = 4.0 / 3.0;
    if (ws == "auto") {
        SDL_InitSubSystem(SDL_INIT_VIDEO);
        const SDL_DisplayMode* m = SDL_GetDesktopDisplayMode(SDL_GetPrimaryDisplay());
        if (m && m->h > 0) a = double(m->w) / double(m->h);
    } else if (const size_t c = ws.find(':'); c != std::string::npos) {
        a = std::atof(ws.c_str()) / std::max(0.1, std::atof(ws.c_str() + c + 1));
    } else if (std::atof(ws.c_str()) > 1.34) {
        a = std::atof(ws.c_str());
    }
    return a < 1.34 ? 0 : uint16_t(std::lround(std::min(a, 4.0) * 1000.0));
}

int input_delay_frames(const Status& s) {
    if (!s.lobby.delay_auto) return s.lobby.delay_frames;
    if (s.ping_ms < 0) return 2;
    return delay_for(s.ping_ms, g_ping_dev.load());
}

void start() {
    std::lock_guard lk(g_mu);
    Lobby& l = g_st.lobby;
    if (g_st.state != State::Connected || !g_st.is_host || !l.host_ready || !l.guest_ready || l.starting) return;
    l.starting = 1;
    l.delay_fixed = uint8_t(input_delay_frames(g_st));
    // One picture shape on both PCs (the game's view and aiming into the sides depend on it): the narrower of the two
    // players' screens, so neither picture is cropped and the bars stay as small as they can.
    {
        const uint16_t mine = my_aspect_milli(), theirs = g_guest_aspect;
        l.aspect_milli = theirs == kAspectUnknown ? mine : std::min(mine, theirs);
    }
    ++l.seq;
    send_lobby_locked();
}

// ---- In game
namespace {
Lobby g_game_lobby;
int g_my_player = 0;
bool g_game_host = false;
}  // namespace

void begin_game() {
    std::lock_guard lk(g_mu);
    if (g_st.state != State::Connected || !g_st.lobby.starting) return;
    g_game_lobby = g_st.lobby;
    g_game_host = g_st.is_host;
    g_my_player = g_st.is_host == (g_game_lobby.host_slot == 0) ? 0 : 1;
    g_in_game = true;
}

bool in_game() { return g_in_game.load(); }
bool is_host() { return g_game_host; }
int my_player() { return g_my_player; }

void force_game_settings() {
    if (!in_game()) return;
    const Lobby l = g_game_lobby;
    auto set = [](const char* env, const std::string& v) { platform::set_env(env, v.c_str()); };
    set("VC3_DETERMINISTIC", "1");
    set("VC3_DIFFICULTY", to_setting(l.difficulty));
    set("VC3_LIFE", to_setting(l.life));
    set("VC3_COLLISION", to_setting(l.collision));
    set("VC3_GUN_LOOSENESS", to_setting(l.looseness));
    set("VC3_REGION", to_setting(l.region));
    set("VC3_FREEPLAY", "1");  // (netplay: always free play)
    set("VC3_ADVERTISE_SOUND", "menu");
    set("VC3_CALIBRATION", "0");  // (a calibration screen on one side only would split the peers)
    set("VC3_CHEAT_AMMO", l.cheats & kCheatAmmo ? "1" : "0");
    set("VC3_CHEAT_LIVES", l.cheats & kCheatLives ? "1" : "0");
    set("VC3_CHEAT_SLOWMO", l.cheats & kCheatSlowmo ? "1" : "0");
    set("VC3_CHEAT_FINAL", l.cheats & kCheatFinal ? "1" : "0");
    set("VC3_CHEAT_TURBO", !(l.cheats & kCheatTurbo) ? "0" : l.cheats & kCheatTurboButton ? "2" : "1");
    set("VC3_CHEAT_WEAPON", std::to_string(l.weapon));
    set("VC3_CHEAT_FAST_FORWARD", "0");
    // The host's picture shape on both PCs (the view and aiming into the sides are part of the game).
    set("VC3_WIDESCREEN", l.aspect_milli ? std::to_string(l.aspect_milli) + ":1000" : "0");
    platform::unset_env("VC3_WIDE_AIM");
    platform::unset_env("VC3_WIDE_CULL");
    platform::unset_env("VC3_TEST_MODE");
    // A fresh save folder for the session on both PCs (the same start; this PC's own saves are left alone).
    // (VC3_NETPLAY_HDD, testing: another folder -- two copies on one PC)
    const std::string hdd = std::getenv("VC3_NETPLAY_HDD") ? std::getenv("VC3_NETPLAY_HDD") : "work/netplay_hdd";
    std::error_code ec;
    std::filesystem::remove_all(hdd, ec);
    std::filesystem::create_directories(hdd, ec);
    set("VC3_HDD_DIR", hdd);
    std::fprintf(stderr, "[netplay] game: %s, you are Player %d; difficulty %s, lives %s, region %s, cheats %u, weapon %u, aspect %u\n",
                 g_game_host ? "hosting" : "joined", g_my_player + 1, to_setting(l.difficulty).c_str(), to_setting(l.life).c_str(),
                 to_setting(l.region).c_str(), l.cheats, l.weapon, l.aspect_milli);
}

// ================================================================ lockstep
// Both PCs run the game in deterministic mode (det.h); each vblank they agree on both players' controls for
// that frame before the game sees them.
// - Fair Input Delay: each side's own controls take effect `g_delay` frames after they were read, on both PCs
//   alike; a frame waits (the game frozen) until the other side's controls for it arrive.
// - Host Input Authority (from hotd3-recomp): the host's controls take effect at once, with the other player's
//   newest that have arrived; the host sends the pair it used for each frame and the other PC plays exactly those
//   (its own controls a round trip late).
// Every 128 frames both sides compare a fingerprint of the game's memory (a slice per frame): a difference
// means the games went apart (a desync), shown in the window title and the log.
namespace {
constexpr uint32_t kRing = 1024, kNone = UINT32_MAX;
constexpr uint32_t kResendFrames = 24;  // frames of controls repeated in each packet (losses)
struct PadSlot { uint32_t frame = kNone; io::PadFrame pad; };
struct PairSlot { uint32_t frame = kNone; io::PadFrame pad[2]; };
std::mutex g_sy_mu;
std::condition_variable g_sy_cv;
PadSlot g_mine[kRing], g_theirs[kRing];
uint32_t g_mine_newest = kNone;
// Host Input Authority
constexpr uint32_t kHiaLead = 12;  // how far the host's game may run ahead of the other PC's
PairSlot g_auth[kRing];            // (both) the pairs the host used
uint32_t g_auth_newest = kNone;
uint32_t g_theirs_newest = kNone;  // (host) the newest frame the other PC sent controls for (where its game is)
uint32_t g_theirs_used = kNone;    // (host) the newest of those already played
bool g_hia = false;
// Synced pause: a player's pause flag rising in a frame's controls freezes both games at that frame, until
// neither player wants the pause (each PC's wish rides on its lockstep packets).
std::atomic<bool> g_pause_want{false};
uint32_t g_frozen_at = kNone;      // the frame both games are frozen at
int g_paused_by = -1;              // who paused (player index), while frozen
uint32_t g_peer_pause_frame = kNone;  // the other PC's latest report: frozen at this frame...
bool g_peer_pause_want = false;       // ...and still wanting the pause
bool g_last_pause[2] = {false, false};
bool g_sync_on = false;
int g_delay = 2;
std::string g_end_msg;
bool g_peer_started = false;  // the other side's game sent its first frame (the synced start)
bool g_back_to_lobby = false;  // the session ends with both players back in the lobby
// The game frozen for good (the session is over): the game thread stays in sync_frame (park), so nothing of the
// game runs while the program closes (the sound already gone: a crash).
std::atomic<bool> g_freeze{false}, g_parked{false};
std::map<uint32_t, uint64_t> g_fp_mine, g_fp_theirs;
uint32_t g_desync_cycle = kNone;

void put_pad(Buf& b, const io::PadFrame& f) {
    b.u16(f.x); b.u16(f.y); b.u16(uint16_t(f.px)); b.u16(uint16_t(f.py)); b.u8(f.bits); b.u8(f.flags);
}
io::PadFrame get_pad(Reader& r) {
    io::PadFrame f;
    f.x = r.u16(); f.y = r.u16(); f.px = int16_t(r.u16()); f.py = int16_t(r.u16()); f.bits = r.u8(); f.flags = r.u8();
    return f;
}

// Lockstep packets wait here (g_sy_mu held) and go out from flush_outbox (g_sy_mu not held): the network
// thread takes g_mu then g_sy_mu, so g_mu is never taken while g_sy_mu is held.
std::vector<Buf> g_outbox;
void flush_outbox() {
    std::vector<Buf> out;
    {
        std::lock_guard lk(g_sy_mu);
        out.swap(g_outbox);
    }
    if (out.empty()) return;
    std::lock_guard lk(g_mu);
    if (g_st.state == State::Connected)
        for (const Buf& b : out) send_peer(b);
}
void send_mine() {  // (g_sy_mu held) this side's newest controls, repeated
    if (g_mine_newest == kNone) return;
    Buf b = packet(kSyncIn);
    const uint32_t count = std::min(kResendFrames, g_mine_newest + 1);
    b.u32(g_mine_newest);
    b.u8(uint8_t(count));
    for (uint32_t f = g_mine_newest + 1 - count; f <= g_mine_newest; ++f) put_pad(b, g_mine[f % kRing].pad);
    b.u32(g_frozen_at);
    b.u8(g_pause_want.load() ? 1 : 0);
    g_outbox.push_back(b);
}
void send_auth() {  // (g_sy_mu held; the host, Host Input Authority) the pairs used, newest repeated
    if (g_auth_newest == kNone) return;
    Buf b = packet(kSyncAuth);
    const uint32_t count = std::min(kResendFrames, g_auth_newest + 1);
    b.u32(g_auth_newest);
    b.u8(uint8_t(count));
    for (uint32_t f = g_auth_newest + 1 - count; f <= g_auth_newest; ++f) put_pad(b, g_auth[f % kRing].pad[0]), put_pad(b, g_auth[f % kRing].pad[1]);
    b.u32(g_frozen_at);
    b.u8(g_pause_want.load() ? 1 : 0);
    g_outbox.push_back(b);
}
void send_sync() {  // (g_sy_mu held) what this side sends each frame / again while waiting
    if (g_hia && g_game_host && g_auth_newest != kNone) send_auth();
    else send_mine();  // (also the host's first frame, the synced start's, until it has pairs to send)
}

void check_fingerprints() {  // (g_sy_mu held)
    for (auto it = g_fp_mine.begin(); it != g_fp_mine.end();) {
        auto t = g_fp_theirs.find(it->first);
        if (t == g_fp_theirs.end()) { ++it; continue; }
        if (t->second != it->second && g_desync_cycle == kNone) {
            g_desync_cycle = it->first;
            std::fprintf(stderr, "[netplay] DESYNC: the two games went apart by frame %u (fingerprints %016llx / %016llx)\n",
                         (it->first + 1) * 128, (unsigned long long)it->second, (unsigned long long)t->second);
        }
        g_fp_theirs.erase(t);
        it = g_fp_mine.erase(it);
    }
    while (g_fp_mine.size() > 64) g_fp_mine.erase(g_fp_mine.begin());
    while (g_fp_theirs.size() > 64) g_fp_theirs.erase(g_fp_theirs.begin());
}

// Each frame, one 1/128 slice of guest RAM (1 MiB) into the running fingerprint.
void fingerprint_step(uint32_t frame) {
    // VC3_NETPLAY_DUMP=dir:f1,f2,... (testing): all of guest RAM at those frames, to dir/ram_<frame>.bin (a desync's
    // cause: compare the two PCs' files).
    if (static const char* d = std::getenv("VC3_NETPLAY_DUMP"); d && std::strchr(d, ':')) {
        static const std::string dir(d, size_t(std::strchr(d, ':') - d));
        for (const char* f = std::strchr(d, ':') + 1; *f; ) {
            if (std::strtoul(f, nullptr, 10) == frame) {
                if (std::FILE* o = std::fopen((dir + "/ram_" + std::to_string(frame) + ".bin").c_str(), "wb")) {
                    std::fwrite(host_ptr(0), 1, mem::kRamSize, o);
                    std::fclose(o);
                }
            }
            const char* c = std::strchr(f, ',');
            if (!c) break;
            f = c + 1;
        }
    }
    static uint64_t h = 0;
    const uint32_t k = frame % 128;
    if (k == 0) h = 0x9E3779B97F4A7C15ull;
    const uint32_t slice = mem::kRamSize / 128;
    for (uint32_t pg = k * slice; pg < (k + 1) * slice; pg += 4096) {
        if (det::gpu_page(pg >> 12)) continue;  // (render targets: renderer-dependent, not game state)
        const uint64_t* w = reinterpret_cast<const uint64_t*>(host_ptr(pg));
        for (uint32_t i = 0; i < 512; ++i) h = (h ^ w[i]) * 0x100000001B3ull + (h >> 29);
    }
    if (k == 127) {
        const uint32_t cycle = frame / 128;
        std::lock_guard lk(g_sy_mu);
        g_fp_mine[cycle] = h;
        if (cycle < 4) std::fprintf(stderr, "[netplay] fingerprint %u: %016llx\n", cycle, (unsigned long long)h);
        check_fingerprints();
        Buf b = packet(kSyncHash);
        b.u32(cycle);
        b.u64(h);
        g_outbox.push_back(b);
    }
    flush_outbox();
}

void on_sync(Type t, Reader& r) {  // (g_mu held)
    std::lock_guard lk(g_sy_mu);
    if (t == kSyncIn) {
        g_peer_started = true;
        const uint32_t newest = r.u32(), count = r.u8();
        if (!r.ok || count == 0 || count > newest + 1) return;
        for (uint32_t f = newest + 1 - count; f <= newest; ++f) {
            const io::PadFrame p = get_pad(r);
            if (!r.ok) return;
            g_theirs[f % kRing] = PadSlot{f, p};
        }
        if (g_theirs_newest == kNone || newest > g_theirs_newest) g_theirs_newest = newest;
        const uint32_t frozen = r.u32();
        const uint8_t want = r.u8();
        if (r.ok) g_peer_pause_frame = frozen, g_peer_pause_want = want & 1;
    } else if (t == kSyncAuth) {
        g_peer_started = true;
        const uint32_t newest = r.u32(), count = r.u8();
        if (!r.ok || count == 0 || count > newest + 1) return;
        for (uint32_t f = newest + 1 - count; f <= newest; ++f) {
            const io::PadFrame a = get_pad(r), b = get_pad(r);
            if (!r.ok) return;
            g_auth[f % kRing] = PairSlot{f, {a, b}};
        }
        const uint32_t frozen = r.u32();
        const uint8_t want = r.u8();
        if (r.ok) g_peer_pause_frame = frozen, g_peer_pause_want = want & 1;
    } else if (t == kSyncHash) {
        const uint32_t cycle = r.u32();
        const uint64_t h = r.u64();
        if (!r.ok) return;
        g_fp_theirs[cycle] = h;
        check_fingerprints();
    }
    g_sy_cv.notify_all();
}

void sync_lost(const char* why) {  // (g_mu held)
    std::lock_guard lk(g_sy_mu);
    if (g_end_msg.empty()) g_end_msg = why;
    g_sy_cv.notify_all();
}
void sync_back_to_lobby() {  // (g_mu held)
    std::lock_guard lk(g_sy_mu);
    if (g_end_msg.empty()) g_end_msg = "The other player went back to the lobby", g_back_to_lobby = true;
    g_sy_cv.notify_all();
}
[[noreturn]] void park(std::unique_lock<std::mutex>& lk) {  // (g_sy_mu held) the game thread stops here for good
    std::fprintf(stderr, "[netplay] the game is stopped (the session is over)\n");
    g_parked = true;
    g_sy_cv.notify_all();
    for (;;) g_sy_cv.wait(lk);
}

// Every 10 s of play, how long this PC waited for the other one (the log shows a slow connection or PC).
int64_t g_wait_ns = 0, g_wait_max_ns = 0;
void wait_stats(uint32_t n) {
    static Clock::time_point since = Clock::now();
    static uint32_t frames = 0;
    ++frames;
    const auto now = Clock::now();
    if (now - since < std::chrono::seconds(10)) return;
    const double secs = std::chrono::duration<double>(now - since).count();
    std::fprintf(stderr, "[netplay] frame %u: %.0f frames/s over %.0f s; waited %lld ms for the other PC (longest %lld ms); round trip %d ms, delay %d\n",
                 n, frames / secs, secs, (long long)(g_wait_ns / 1000000), (long long)(g_wait_max_ns / 1000000), g_st.ping_ms, g_delay);
    since = now;
    frames = 0;
    g_wait_ns = g_wait_max_ns = 0;
}
}  // namespace

void sync_begin() {
    if (!det::g_on || !in_game()) return;
    std::lock_guard lk(g_sy_mu);
    g_sync_on = true;
    g_hia = g_game_lobby.host_authority;
    g_delay = g_hia ? 0 : std::clamp<int>(g_game_lobby.delay_fixed, 1, 12);
    if (g_hia)
        std::fprintf(stderr, "[netplay] lockstep: Host Input Authority (%s); you are Player %d; pause %s\n",
                     g_game_host ? "no delay here" : "this side's controls a round trip late", g_my_player + 1,
                     g_game_lobby.synced_pause ? "synced" : "not synced");
    else
        std::fprintf(stderr, "[netplay] lockstep: input delay %d frames%s; you are Player %d; pause %s\n", g_delay,
                     g_game_lobby.delay_auto ? " (automatic)" : "", g_my_player + 1, g_game_lobby.synced_pause ? "synced" : "not synced");
}

bool sync_active() { return g_sync_on; }
bool synced_pause() { return !in_game() || g_game_lobby.synced_pause; }
bool host_authority() { return in_game() && g_game_lobby.host_authority; }

std::string sync_end_message() {
    std::lock_guard lk(g_sy_mu);
    return g_end_msg;
}

std::string sync_desync_note() {
    std::lock_guard lk(g_sy_mu);
    return g_desync_cycle == kNone ? "" : "desync at frame " + std::to_string((g_desync_cycle + 1) * 128);
}

void set_pause_wanted(bool want) { g_pause_want = want; g_sy_cv.notify_all(); }
bool pause_wanted() { return g_pause_want.load(); }
std::atomic<bool> g_pause_from_peer{false};
void set_pause_from_peer(bool from_peer) { g_pause_from_peer = from_peer; }
bool pause_from_peer() { return g_pause_from_peer.load(); }
int sync_paused_by() {
    std::lock_guard lk(g_sy_mu);
    return g_paused_by;
}
std::string player_label(int player) {
    std::string n;
    {
        std::lock_guard lk(g_mu);
        n = player == my_player() ? g_st.my_name : g_st.peer_name;
    }
    return n.empty() || n == "Host" || n == "Player" ? "Player " + std::to_string(player + 1) : n;  // (the unnamed defaults)
}
bool peer_pause_wanted() {
    std::lock_guard lk(g_sy_mu);
    return g_peer_pause_want;
}

void sync_frame(uint64_t frame64, io::PadFrame* pads) {
    const uint32_t n = uint32_t(frame64);
    wait_stats(n);
    const int me = g_my_player, other = me ^ 1;
    io::PadFrame local = pads[me];
    const io::PadFrame neutral{};
    if (const int load = gpu::det_gpu_load(); load) local.flags |= load > 0 ? io::kPadFlagGpuSlow : io::kPadFlagGpuFast;
    std::unique_lock lk(g_sy_mu);
    if (!g_end_msg.empty() || g_freeze) park(lk);  // (the session is over: the game stops here, the program closes)
    auto wait_for = [&](auto ready) {
        auto last_send = Clock::now();
        struct Skip {  // (waiting for the other PC: virtual time doesn't rush to catch up afterwards)
            Clock::time_point t0 = Clock::now();
            ~Skip() {
                const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count();
                det::skip_wall(ns);
                g_wait_ns += ns;
                g_wait_max_ns = std::max<int64_t>(g_wait_max_ns, ns);
            }
        } skip;
        lk.unlock();
        flush_outbox();
        lk.lock();
        while (!ready()) {
            if (!g_end_msg.empty() || g_freeze) park(lk);
            g_sy_cv.wait_for(lk, std::chrono::milliseconds(5));
            if (Clock::now() - last_send > std::chrono::milliseconds(30)) {  // (the other side may be waiting on a lost packet)
                send_sync();
                lk.unlock();
                flush_outbox();
                lk.lock();
                last_send = Clock::now();
            }
        }
        return true;
    };
    // The synced start: the first frame waits until the other PC's game has started too (whoever loads
    // faster waits), so both play from the same moment.
    if (!g_peer_started) {
        if (g_mine_newest == kNone) {  // (something for the other side to see: our first frame)
            g_mine[n % kRing] = PadSlot{n, neutral};
            g_mine_newest = n;
        }
        send_mine();
        if (!wait_for([&] { return g_peer_started; })) { pads[0] = pads[1] = neutral; return; }
        std::fprintf(stderr, "[netplay] both games started (frame %u)\n", n);
    }
    if (g_hia && g_game_host) {
        // Host Input Authority, the host: its own controls at once, the other player's newest. (The other PC's game
        // may fall behind -- a slower PC, a lost packet: the host waits for it rather than running away.) Presses
        // the other player sent since the last frame are kept (a short tap between two of this PC's frames).
        if (n > kHiaLead && !wait_for([&] { return g_theirs_newest != kNone && g_theirs_newest + kHiaLead >= n; })) {
            pads[0] = pads[1] = neutral;
            return;
        }
        io::PadFrame theirs = neutral;
        if (g_theirs_newest != kNone && g_theirs[g_theirs_newest % kRing].frame == g_theirs_newest) {
            theirs = g_theirs[g_theirs_newest % kRing].pad;
            const uint32_t from = g_theirs_used == kNone || g_theirs_newest - g_theirs_used > kResendFrames ? g_theirs_newest : g_theirs_used + 1;
            for (uint32_t f = from; f < g_theirs_newest; ++f)
                if (g_theirs[f % kRing].frame == f) {
                    theirs.bits |= g_theirs[f % kRing].pad.bits & ~io::kPadOffscreen;
                    theirs.flags |= g_theirs[f % kRing].pad.flags & (io::kPadFlagPause | io::kPadFlagGpuSlow);
                }
            g_theirs_used = g_theirs_newest;
        }
        pads[me] = local;
        pads[other] = theirs;
        g_auth[n % kRing] = PairSlot{n, {pads[0], pads[1]}};
        g_auth_newest = n;
        send_auth();
    } else if (g_hia) {
        // Host Input Authority, the other player: this PC's controls to the host, and the pair the host used.
        g_mine[n % kRing] = PadSlot{n, local};
        g_mine_newest = n;
        send_mine();
        if (!wait_for([&] { return g_auth[n % kRing].frame == n; })) { pads[0] = pads[1] = neutral; return; }
        pads[0] = g_auth[n % kRing].pad[0];
        pads[1] = g_auth[n % kRing].pad[1];
    } else {
        // Automatic input delay: follows the connection during play. Each PC sets its own controls' delay, and the
        // stream of them stays whole either way, so both games still see the same controls on every frame: one
        // longer = this frame's controls fill two frames; one shorter = this frame's read is dropped (the frame it
        // would go to already has controls, sent last frame).
        bool skip = false;
        if (g_game_lobby.delay_auto && n >= uint32_t(g_delay)) {
            const int want = g_st.ping_ms < 0 ? g_delay : delay_for(g_st.ping_ms, g_ping_dev.load());
            static uint32_t last_change = 0, low_since = kNone;
            if (want > g_delay && n - last_change >= 30) {
                const uint32_t gap = n + uint32_t(g_delay);
                g_mine[gap % kRing] = PadSlot{gap, local};
                ++g_delay;
                last_change = n;
                low_since = kNone;
                std::fprintf(stderr, "[netplay] frame %u: input delay up to %d frames (round trip %d ms, varies %d ms)\n", n, g_delay,
                             g_st.ping_ms, g_ping_dev.load());
            } else if (want < g_delay) {
                if (low_since == kNone) low_since = n;
                if (n - low_since >= 600 && n - last_change >= 600) {  // (down only after 10 s of a steadier connection)
                    --g_delay;
                    skip = true;
                    last_change = n;
                    low_since = kNone;
                    std::fprintf(stderr, "[netplay] frame %u: input delay down to %d frames (round trip %d ms, varies %d ms)\n", n,
                                 g_delay, g_st.ping_ms, g_ping_dev.load());
                }
            } else {
                low_since = kNone;
            }
        }
        const uint32_t at = n + uint32_t(g_delay);
        if (!skip) {
            g_mine[at % kRing] = PadSlot{at, local};
            g_mine_newest = at;
        }
        send_mine();
        if (n < uint32_t(g_delay)) {
            pads[0] = pads[1] = neutral;
        } else {
            if (!wait_for([&] { return g_theirs[n % kRing].frame == n; })) { pads[0] = pads[1] = neutral; return; }
            pads[me] = g_mine[n % kRing].pad;
            pads[other] = g_theirs[n % kRing].pad;
        }
    }
    // Synced pause: a pause flag that rises in this frame's controls freezes both games here.
    {
        const bool pz[2] = {bool(pads[0].flags & io::kPadFlagPause), bool(pads[1].flags & io::kPadFlagPause)};
        const bool rise0 = pz[0] && !g_last_pause[0], rise1 = pz[1] && !g_last_pause[1];
        g_last_pause[0] = pz[0];
        g_last_pause[1] = pz[1];
        if ((rise0 || rise1) && g_game_lobby.synced_pause) {
            g_frozen_at = n;
            g_paused_by = rise0 ? 0 : 1;
            std::fprintf(stderr, "[netplay] frame %u: paused by Player %d\n", n, g_paused_by + 1);
            const bool ok = wait_for([&] { return !g_pause_want.load() && g_peer_pause_frame == n && !g_peer_pause_want; });
            // (the other PC may still be waiting for this side's "resume": the next packets say so too)
            g_frozen_at = n;
            g_paused_by = -1;
            if (!ok) { pads[0] = pads[1] = neutral; return; }
            std::fprintf(stderr, "[netplay] frame %u: resumed\n", n);
        }
        // The modelled GPU (gpu/nv2a.cpp: when the game sees its commands done): slower when either PC's game waited
        // for its GPU thread (it then slows down, sound and all), a little faster when both kept up -- at fixed frames,
        // from both players' controls: the same on both PCs.
        if (n % 60 == 0) {
            const uint8_t f0 = pads[0].flags, f1 = pads[1].flags;
            const int dir = ((f0 | f1) & io::kPadFlagGpuSlow) ? 1 : ((f0 & f1) & io::kPadFlagGpuFast) ? -1 : 0;
            gpu::det_cost_adapt(dir, n);
        }
        pads[0].flags = pads[1].flags = 0;
    }
    lk.unlock();
    fingerprint_step(n);
}

bool sync_back_to_lobby_due() {
    std::lock_guard lk(g_sy_mu);
    return g_back_to_lobby;
}

void freeze_game() {
    if (!g_sync_on) return;
    g_freeze = true;
    std::unique_lock lk(g_sy_mu);
    g_sy_cv.notify_all();
    g_sy_cv.wait_for(lk, std::chrono::milliseconds(500), [] { return g_parked.load(); });  // (the next frame at most)
}

void back_to_lobby(bool tell_other, const std::string& message) {
    std::string resume;
    {
        std::lock_guard lk(g_mu);
        if (tell_other && g_st.state == State::Connected) {
            const Buf b = packet(kReturn);
            for (int i = 0; i < 5; ++i) send_peer(b);  // (no answer awaited: sent a few times)
        }
        resume = g_game_host ? "host:" + std::to_string(g_host_port) : "join:" + g_join_address;
        platform::set_env("VC3_NETPLAY_NAME", g_st.my_name.c_str());
    }
    stop_thread();  // (frees the port for the new run; no goodbye)
    clear_game_env();
    // The host hosts again; the guest joins again (only when both went back together -- after the other player
    // quit, the guest's Netplay page just says so).
    if (g_game_host || g_back_to_lobby || tell_other) platform::set_env("VC3_NETPLAY_RESUME", resume.c_str());
    if (!message.empty()) platform::set_env("VC3_NETPLAY_MESSAGE", message.c_str());
    std::fprintf(stderr, "[netplay] back to the lobby (%s)\n", resume.c_str());
    platform::relaunch(false, true);
    std::_Exit(0);
}

std::string title_note() {
    const Status s = status();
    std::string t = "Netplay: Player " + std::to_string(g_my_player + 1) + " with " + (s.peer_name.empty() ? "?" : s.peer_name);
    if (s.ping_ms >= 0) t += ", " + std::to_string(s.ping_ms) + " ms";
    {
        std::lock_guard lk(g_sy_mu);
        t += g_hia ? std::string(", host input authority") : ", delay " + std::to_string(g_delay) + "f";
    }
    if (const std::string d = sync_desync_note(); !d.empty()) t += " - " + d;
    return t;
}

void clear_game_env() {
    settings::unexport();
    for (const char* e : {"VC3_DETERMINISTIC", "VC3_HDD_DIR", "VC3_WIDESCREEN", "VC3_DIFFICULTY", "VC3_LIFE", "VC3_COLLISION",
                          "VC3_GUN_LOOSENESS", "VC3_REGION", "VC3_FREEPLAY", "VC3_ADVERTISE_SOUND", "VC3_CALIBRATION", "VC3_CHEAT_AMMO", "VC3_CHEAT_LIVES",
                          "VC3_CHEAT_SLOWMO", "VC3_CHEAT_FINAL", "VC3_CHEAT_TURBO", "VC3_CHEAT_WEAPON", "VC3_CHEAT_FAST_FORWARD"})
        platform::unset_env(e);
    platform::set_env("VC3_NETPLAY_PAGE", "1");  // (the launcher opens on its Netplay page)
}

std::string local_addresses() {
    std::string err;
    if (!net_init(err)) return "";
    std::string out;
    const sock_t s = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (s != kNoSock) {
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons(53);
        inet_pton(AF_INET, "192.0.2.1", &a.sin_addr);  // (a documentation address: never reached)
        if (connect(s, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0) {
            sockaddr_in me{};
            socklen_t ml = sizeof me;
            if (getsockname(s, reinterpret_cast<sockaddr*>(&me), &ml) == 0 && me.sin_addr.s_addr != 0) {
                char ip[64];
                if (inet_ntop(AF_INET, &me.sin_addr, ip, sizeof ip)) out = ip;
            }
        }
        close_sock(s);
    }
    return out;
}

}  // namespace vc3::netplay
