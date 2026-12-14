// Picture adjustments on the finished picture (settings Brightness, Contrast, Gamma: VC3_BRIGHTNESS,
// VC3_CONTRAST, VC3_GAMMA), run through the device layer like SMAA, so both renderers have them. Per colour
// channel: gamma first (above 1 lifts the mid-tones while black stays black and white stays white), then contrast
// about mid-grey, then brightness added.
#pragma once
#include "gpu/device.h"

namespace vc3::gpu::grade {

// Brightness (-1..1, 0: unchanged), contrast (1: unchanged), gamma (1: unchanged). Any thread; from the next frame.
void set(float brightness, float contrast, float gamma);
bool enabled();  // anything other than unchanged
// Adjusts `src` (w x h, BGRA8) into `dst`. false: nothing written (its shader is still being built in the
// background) -- the caller copies instead.
bool apply(dev::Device& d, dev::Tex src, dev::Tex dst, int w, int h);

}  // namespace vc3::gpu::grade
