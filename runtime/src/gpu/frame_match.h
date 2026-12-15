#pragma once
// Finding a picture (testing): an input script's "match FILE..." loads fingerprints made by tools/findframe.py
// (64x48 grey, the 4:3 middle of a screenshot or a video frame); each new picture is compared with them and
// "wait picture>=N" holds until one matches N percent (normalised correlation). The log keeps each one's best match
// and where in the game it was.
#include <cstdint>
#include <string>
#include <vector>

namespace vc3::gpu::match {

bool load(const std::vector<std::string>& files);  // replaces the fingerprints; false when one can't be read
bool active();
// A new picture (RGBA, rows top first): compared when fingerprints are loaded.
void feed(const uint8_t* rgba, int w, int h, uint64_t vblank);
int score();  // the last picture's best match, percent (0-100)
void report();  // each fingerprint's best match so far, to the log

}  // namespace vc3::gpu::match
