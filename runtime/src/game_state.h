#pragma once
// The game's progress read from its memory (testing): the progress log (VC3_PROGRESS=1) and the
// conditions of event-based input scripts (io/jvs.cpp, "wait ..." lines).
#include <cstdint>
#include <string>

namespace vc3::game {

// A value by name: state (the game's state number; also by name, see state_name), next, stage,
// frame (frames in the stage), section, p1/p2 (player state byte:
// 0 not playing, 2 playing, 8 continue, 16 game over, 128 attract demo), lives1/lives2,
// weapon1/weapon2. False for an unknown name.
bool value(const std::string& key, long& out);
// "Normal mission" etc. for a stage number (0 normal, 1 simple, 2 hard, 3 final, 9 the attract demo).
std::string mission_name(long stage);
// Where the game is now, for the log: mission, section, stage frame.
std::string where();
// The game's own name of a state number ("" when unknown).
std::string state_name(int state);
// A condition "key=value", "key!=value", "key>=value", "key<=value", "key>value", "key<value"
// (state also takes a name, with or without its "Game" prefix). err set when it can't be read.
bool condition(const std::string& cond, std::string* err = nullptr);
// Each vblank: with VC3_PROGRESS=1, a "[progress]" line for every change.
void progress_tick(uint64_t vblank);

}  // namespace vc3::game
