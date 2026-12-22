// Host input -> cabinet controls, configurable per player (settings / launcher).
//
// Each player has an aim device and bindings for the cabinet's buttons:
//   aim:      "mouse"     the system mouse (cursor)
//             "raw:NAME"  one specific mouse, lightgun or Wiimote, read on its own, so two
//                         mice/guns don't share a cursor (Linux: evdev, needs read access to
//                         /dev/input; Windows: Raw Input for mice / guns, HID for Wiimotes)
//             "pad"       the player's gamepad, right stick (left stick: "pad_left"); setting pad_mode:
//                         relative, absolute (1:1, light guns acting as a gamepad), absolute_stick (thumbstick)
//             "joy:NAME"  a joystick that isn't a gamepad (light gun in joystick mode): axes 1 / 2 are the
//                         aim, 1:1; its buttons 1, 2, 3, ... are the device buttons left, right, middle, ...
//             "keys"      the player's aim bindings (up / down / left / right: keys or buttons; they
//                         also work alongside a gamepad stick)
//             "none"
//   pad:      which gamepad belongs to the player: "1", "2", ... (connection order)
//   bindings: comma-separated inputs per action (trigger, reload, pedal, change, start, coin,
//             and up, down, left, right: moving the aim):
//             "key:NAME"   keyboard key (SDL key name, e.g. "Space", "1")
//             "mouse:BTN"  the player's mouse / lightgun button: left, right, middle, x1, x2
//             "pad:BTN"    the player's gamepad: a, b, x, y, back, start, leftshoulder,
//                          rightshoulder, lefttrigger, righttrigger, leftstick, rightstick,
//                          dpup, dpdown, dpleft, dpright
//   Reload points the gun off screen (the cabinet's screen sensor; the game reloads from it).
// The controller API (Windows: XInput / DirectInput / Raw Input) is an SDL setting applied
// before gamepads are opened (input_api()).
#pragma once
#include <SDL3/SDL.h>

#include <cstdint>
#include <string>
#include <vector>

namespace vc3::io::input {

// SDL hints for the chosen controller API; call before SDL_Init(SDL_INIT_GAMEPAD).
void apply_api_hints();
// Reads the bindings (settings / environment) and opens devices. Call after SDL video init.
void init();
// Window events (mouse, keyboard, gamepad hot-plug).
void handle_event(const SDL_Event& e);
// Once per main-loop iteration: gamepad sticks, raw devices -> cabinet state.
void update();
// Every main-loop pass (paused too): relative mouse mode for a system mouse at other than 100% sensitivity.
void update_mouse_mode();
// The pause menu's key / button (setting "pause"): this event presses it.
bool is_pause_event(const SDL_Event& e);
// The Exit binding (Controls -> Cabinet): quit the program at once, no menu (for frontends).
bool is_exit_event(const SDL_Event& e);
// Forget held keys and buttons (events missed while the pause menu had them).
void release_held();
// Gamepad rumble for player p (any thread; applied by update() on that player's gamepad, setting p1_/p2_rumble).
// low / high: the two motors' strength 0-1.
void rumble(int p, float low, float high, int ms);
// DualSense adaptive triggers (setting p1_/p2_adaptive_triggers): the weapon player p holds (the game's weapon type,
// -1 = not playing) and whether it's empty (any thread). update_triggers() sends the matching trigger effect to the
// player's gamepad when it's a DualSense, every main-loop pass; off = none (paused, quitting).
void trigger_weapon(int p, int type, bool empty);
void update_triggers(bool off);

// Player p's aim (game pixels) and whether they have a working aim device (crosshair).
// The longest gap between input updates (window loop) since the last call, for the log.
double take_loop_gap_ms();
bool crosshair(int p, float& x, float& y);
// A saved aim calibration moves where player p's shots land by (dx, dy) screen pixels (hooks.cpp): the crosshair
// shows that place.
void set_calibration_offset(int p, float dx, float dy);
void calibration_offset(int p, float& dx, float& dy);
// VC3_TEST_GUN_ERROR=dx,dy (testing): every aiming device reads that many 4:3 pixels off (jvs.cpp, crosshair).
void test_gun_error(float& ex, float& ey);

// Devices for the launcher.
struct Device {
    std::string id;     // value for an aim setting ("mouse", "raw:NAME", "pad", ...)
    std::string label;  // shown to the player
};
std::vector<Device> aim_devices();
// Player p's gamepad is connected and has no gyro (the pause menu hides the gyro settings then).
bool pad_lacks_gyro(int p);
// Player p's gamepad is connected and isn't a DualSense (the pause menu hides adaptive triggers then).
bool pad_not_dualsense(int p);
// Change player p's aiming device and gamepad slot while playing (the pause menu): "mouse", "pad", "pad_left", "keys",
// "none", or the separate device they started with (start_aim). The crosshair starts from the middle.
void set_aim(int p, const std::string& aim, int pad);
std::string start_aim(int p);
// A connected gamepad's name by slot (1-based); "" when none is there.
std::string gamepad_name(int slot);
// Name of an aim device's button n (0 = left, 1 = right, 2 = middle, ...; "mouse:NAME" bindings), null past the last.
const char* device_button_name(int n);
// Raw mice / lightguns found, and whether /dev/input could be read (Linux).
// The launcher's binding capture: a button newly pressed on the aim device "raw:Wiimote N" (its button index, as in
// device_button_name; -1 none). Takes the presses since the last call (call it at the capture's start to clear them).
int raw_device_press(const std::string& aim);
std::vector<std::string> raw_device_names(bool* access_ok = nullptr);
// Aim devices (mice, lightguns, Wiimotes) seen at the last scan that this program isn't allowed to open
// (Linux: not in the 'input' group), by name.
std::vector<std::string> unopenable_devices();

// The USB vendor / product ids of an aiming device setting ("raw:NAME" a separate mouse / light gun, "joy:NAME" a
// joystick); false if not known (the system mouse, a gamepad, a device not plugged in).
bool aim_usb_id(const std::string& aim, uint16_t& vendor, uint16_t& product);

// Default bindings per player and action (for the launcher's reset).
std::string default_binding(int player, const char* action);
constexpr int kActionCount = 12;
// trigger, reload, pedal, change, start, coin, up, down, left, right, rapid (Turbo fire cheat's button), recenter
// (gyro aiming: the crosshair to the middle)
extern const char* const kActions[kActionCount];
extern const char* const kActionLabels[kActionCount];

}  // namespace vc3::io::input
