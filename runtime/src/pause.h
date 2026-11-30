// The pause menu's freeze: while paused the game stands still -- its threads park (never inside
// a critical section), its clocks and timers stop, no vblank ticks, no sound is made -- and the
// window keeps showing the last picture with the menu over it (pause_menu.h).
#pragma once

namespace vc3::pause {

bool active();
bool menu_open();  // the pause menu is up (not just a hold: the menu shows and takes input only then)
void set(bool paused);  // the pause menu
// Hold the game still regardless of the menu (the start-up shader build: the game's USB driver must not see
// seconds pass while the GPU thread is busy -- a timed-out transfer racing our controller crashed the game).
void hold(bool on);
unsigned resumes();  // times the game was resumed (frame timing skips the paused gap)

}  // namespace vc3::pause
