// Netplay: two players' launchers connect over UDP (one hosts, one joins), share a lobby, then both PCs
// run the game in deterministic mode (det.h) in lockstep: each frame they agree on both players'
// controls before the game sees them, so both games stay the same without sending pictures.
// (Adapted from hotd3-recomp's netplay, the lockstep part.)
//
// The host owns the lobby: the guest's setting changes go to the host as requests, the host applies
// them and sends the whole lobby back, so both screens always show the same. Any settings change
// clears both Ready marks. Pings measure the round trip for the automatic input delay.
#pragma once
#include <cstdint>
#include <string>

namespace vc3::io { struct PadFrame; }

namespace vc3::netplay {

constexpr uint16_t kDefaultPort = 27031;

enum class State { Idle, Hosting, Joining, Connected };

// Cheats both games use (the host's choice; the same on both PCs).
enum Cheat : uint8_t { kCheatAmmo = 1, kCheatLives = 2, kCheatSlowmo = 4, kCheatFinal = 8, kCheatTurbo = 16, kCheatTurboButton = 32 };  // (button: with kCheatTurbo)
constexpr uint8_t kMenu = 255;  // a game setting left at the test menu's (a fresh netplay save: the factory one)

struct Lobby {
    uint32_t seq = 0;           // any change
    uint32_t settings_seq = 0;  // a settings change (clears both Ready marks)
    uint8_t host_slot = 0;      // 0: the host plays Player 1 (the guest Player 2); 1: the other way round
    uint8_t delay_auto = 1;     // input delay from the measured round trip
    uint8_t delay_frames = 2;   // the delay when not automatic (1..10 frames)
    uint8_t host_authority = 0;  // 0: Fair Input Delay (both players' controls delayed alike); 1: Host Input Authority
                                 // (the host's at once, the other player's as they arrive -- a round trip late)
    uint8_t synced_pause = 1;   // 1: a pause menu freezes both games; 0: it opens over the game, which goes on
    // Game settings (the launcher's Game page; kMenu: the test menu's):
    uint8_t difficulty = kMenu, life = kMenu, collision = kMenu, looseness = kMenu, region = 1;
    uint8_t cheats = 0;         // Cheat bits
    uint8_t weapon = 0;         // the Weapon cheat's value (0 off)
    uint8_t host_ready = 0, guest_ready = 0;
    uint8_t starting = 0;       // the host pressed Start with both ready
    // Fixed by the host at START:
    uint8_t delay_fixed = 2;    // the input delay in frames for this game
    uint16_t aspect_milli = 0;  // the picture shape on both PCs: the narrower screen (width/height x1000; 0: 4:3), "Match display" resolved
};

struct Status {
    State state = State::Idle;
    bool is_host = false;
    std::string my_name, peer_name;
    std::string peer_address;   // ip:port of the other side
    std::string message;        // the last event ("Connection lost", "Different version", ...)
    int ping_ms = -1;           // round trip, smoothed (-1: not measured yet)
    Lobby lobby;
};

// Start listening on `port` (all interfaces).
bool host(const std::string& name, uint16_t port, std::string& err);
// Connect to "address" or "address:port" (port: kDefaultPort if none).
bool join(const std::string& name, const std::string& address, std::string& err);
// Leave: tells the other side, then back to Idle.
void disconnect();

Status status();
void change_settings(const Lobby& want);
void set_ready(bool ready);
void start();  // (host) both ready: start
int input_delay_frames(const Status& s);
// The host's lobby settings from the last time (settings.ini), for a new lobby.
void load_saved(Lobby& l);

// ---- In game
// The launcher closes into the game once the lobby starts: fixes this side's role for the session.
void begin_game();
bool in_game();      // a netplay game (from begin_game on)
bool is_host();
int my_player();     // this side's player (0: Player 1, 1: Player 2)
// Before the game starts (after the settings are applied): the lobby's game settings, a fresh save folder,
// deterministic mode on.
void force_game_settings();
// After det::init: lockstep input for this session.
void sync_begin();
bool sync_active();
// Each vblank (det event): pads[my_player()] holds this PC's controls; returns once both players' pads for
// `frame` are known, with them in pads (waits, the game frozen, while the other player's are late).
void sync_frame(uint64_t frame, io::PadFrame* pads);
// Synced pause: this player has the pause menu open (both games freeze at the frame the flag arrives).
void set_pause_wanted(bool want);
bool pause_wanted();
// The pause menu here was opened because the other player paused (synced pause): this side's controls don't
// carry a pause of their own, so the pause is the other player's (both PCs name the same player).
void set_pause_from_peer(bool from_peer);
bool pause_from_peer();
// While both games are frozen by a pause: who paused (0 = Player 1, 1 = Player 2), else -1.
int sync_paused_by();
bool peer_pause_wanted();  // the other player has the pause menu open
bool synced_pause();       // this game's lobby: pause menus freeze both games (else each opens over the running game)
bool host_authority();     // this game's lobby: Host Input Authority
// A player's name for the screen (0: Player 1, 1: Player 2): what they typed, else "Player 1" / "Player 2".
std::string player_label(int player);
// The session ended (the other player left, timed out): the message to show, empty while it goes on.
std::string sync_end_message();
// A desync was detected ("desync at frame N"), else empty.
std::string sync_desync_note();
// In game, for the window title: "Netplay: <name>, 40 ms, 2f delay".
std::string title_note();
// The other player went back to the lobby (this side follows).
bool sync_back_to_lobby_due();
// The session is over: the game stops where it is (waits for it, briefly), before the program closes.
void freeze_game();
// Back to the launcher's Netplay lobby, without the netplay game's set-up: the host hosts again, the guest joins
// again (tell_other: this player chose to go back -- the other one is told and follows). `message`: shown on the
// Netplay page. Doesn't return.
void back_to_lobby(bool tell_other, const std::string& message = {});
// The launcher: the netplay game's set-up removed from the environment.
void clear_game_env();

// This PC's local network address (for the host to tell the other player).
std::string local_addresses();

}  // namespace vc3::netplay
