// Retro Shooter RS3 Reaper light guns: the game's own feedback, sent over the gun's serial port (the "external
// control" commands of Retro Shooter's manual, 115200 8N1, two characters each): recoil and the side LEDs counting
// the rounds left at every shot the game fires, the slide locked back when empty, back home at a reload, rumble when
// hit. Setting "outputs" (VC3_OUTPUTS): auto (default: any Reaper plugged in is taken over while the game runs and
// handed back to its own control at the end; a gun whose port an output tool such as MAMEHooker opened first is
// left to that tool), reaper (the same, without waiting for tools), mame / 0 (never). Only guns picked as aiming devices. Windows: the COM ports; Linux: /dev/ttyACM* (the "uucp" or
// "dialout" group). Only a gun picked as a player's aiming device (matched by its USB ids) is driven.
#pragma once

namespace vc3::io::reaper {

void start();
void stop();
// Once a vblank per player, from the game's data (hooks.cpp game_outputs): in the game, the rounds in the
// magazine, the weapon (a change = a fresh magazine), whether a shot was fired / the player was hit this vblank.
void update(int player, bool playing, int rounds, int weapon, bool shot, bool hit);

}  // namespace vc3::io::reaper
