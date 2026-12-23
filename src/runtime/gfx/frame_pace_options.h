#pragma once
// How the Metal device paces its frames (metal_device.mm), read from the
// environment. Nothing set: the CPU may record as many frames ahead of the
// GPU as there are frame slots, over a queue of 3 drawables.

#include <algorithm>
#include <cstdlib>

namespace recomp::gfx {

// RECOMP_LOW_LATENCY=1; off by default. Asked here only.
inline bool LowLatencyOn() {
  const char* e = std::getenv("RECOMP_LOW_LATENCY");
  return e && *e == '1';
}

struct FramePaceOptions {
  // RECOMP_LOW_LATENCY=1 (off by default): less time between the game
  // reading its input and the picture made from it. Present() returns once
  // the next frame has a slot, so that the game reads its input after that
  // wait and not before it, with 2 frames in flight; with vsync that is
  // counted from the display, and a frame with time to spare starts later.
  bool low_latency = false;
  // RECOMP_FRAMES_IN_FLIGHT=1..slots: how many frames the CPU may record
  // ahead of the GPU. Fewer: less latency between input and picture, more:
  // more overlap.
  int in_flight = 0;
  bool explicit_in_flight = false;
  // RECOMP_PACE_PRESENT=0|1: a frame that showed a drawable frees its slot
  // when the display shows it, not when the GPU is done, so the CPU never
  // runs more frames ahead of the screen than are in flight (DXVK's frame
  // latency limit): no growing queue to the display. Off by default; with
  // low latency, on while vsync is.
  enum class Display { Off, On, WithVsync } display = Display::Off;
  // RECOMP_DRAWABLES=2|3: the layer's queue of drawables. With vsync, every
  // queued drawable is a refresh of input lag; 2 keeps it short.
  int drawables = 3;
  bool explicit_drawables = false;

  static FramePaceOptions FromEnv(int slots) {
    FramePaceOptions o;
    o.low_latency = LowLatencyOn();
    o.in_flight = o.low_latency ? std::min(2, slots) : slots;
    if (const char* e = std::getenv("RECOMP_FRAMES_IN_FLIGHT")) {
      o.in_flight = std::clamp(std::atoi(e), 1, slots);
      o.explicit_in_flight = true;
    }
    if (const char* e = std::getenv("RECOMP_PACE_PRESENT"))
      o.display = *e == '1' ? Display::On : Display::Off;
    else if (o.low_latency)
      o.display = Display::WithVsync;
    if (const char* e = std::getenv("RECOMP_DRAWABLES")) {
      o.drawables = std::clamp(std::atoi(e), 2, 3);
      o.explicit_drawables = true;
    }
    return o;
  }

  bool PacesOnDisplay(bool vsync) const {
    return display == Display::On || (display == Display::WithVsync && vsync);
  }

  // The layer's drawables once vsync is known. Low latency without vsync
  // takes 2. With it the frames in flight already keep the queue short, and
  // a third keeps the wait for a drawable from halving the rate under load.
  int DrawablesFor(bool vsync) const {
    return low_latency && !explicit_drawables && !vsync ? 2 : drawables;
  }
};

}  // namespace recomp::gfx
