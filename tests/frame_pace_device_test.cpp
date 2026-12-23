// The Metal device's frame pacing by what its Present() does (with a hidden
// window; gfx/frame_pace_options.h has the options): with nothing set the
// CPU fills all 4 frame slots and Present() waits for none of them; with
// RECOMP_LOW_LATENCY=1 Present() returns only when the frame before the one
// presented is done.
//
//   frame_pace_device_test   (skipped, exit 77, without a Metal device or a
//                             window)

#include <SDL3/SDL.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>

#include "runtime/gfx/device.h"

namespace {

using namespace recomp::gfx;

struct Ahead {
  bool device = false;
  int frames = 0;  // presented while the frame before was not done
  int bursts = 0;  // of 4 frames, all presented before the first was done
};

// `bursts` times 4 frames recorded one after the other.
Ahead Run(SDL_Window* win, int bursts) {
  Ahead a;
  std::unique_ptr<Device> d = CreateMetalDevice(win);
  if (!d) return a;
  a.device = true;
  d->ResetSwapChain(64, 64, false);
  for (int b = 0; b < bursts; b++) {
    uint64_t first = 0;
    for (int i = 0; i < 4; i++) {
      d->Clear(0, nullptr, 1, 0xFF336699, 1.0f, 0);
      const uint64_t serial = d->FrameSerial();
      if (i == 0) first = serial;
      d->Present();
      if (d->CompletedSerial() + 1 < serial) a.frames++;
    }
    if (d->CompletedSerial() < first) a.bursts++;
    while (d->CompletedSerial() + 1 < d->FrameSerial()) SDL_Delay(1);  // (each burst from an idle GPU)
  }
  return a;
}

}  // namespace

int main() {
  SDL_SetHint(SDL_HINT_MAC_BACKGROUND_APP, "1");
  if (!SDL_Init(SDL_INIT_VIDEO)) {
    std::printf("no video: skipped (%s)\n", SDL_GetError());
    return 77;
  }
  SDL_Window* win = SDL_CreateWindow("frame_pace_device_test", 64, 64, SDL_WINDOW_HIDDEN | SDL_WINDOW_METAL);
  if (!win) {
    std::printf("no window: skipped (%s)\n", SDL_GetError());
    return 77;
  }
  for (const char* n : {"RECOMP_LOW_LATENCY", "RECOMP_FRAMES_IN_FLIGHT", "RECOMP_PACE_PRESENT", "RECOMP_DRAWABLES"})
    unsetenv(n);
  constexpr int kBursts = 50;
  const Ahead off = Run(win, kBursts);
  if (!off.device) {
    std::printf("no Metal device: skipped\n");
    return 77;
  }
  setenv("RECOMP_LOW_LATENCY", "1", 1);
  const Ahead on = Run(win, kBursts);
  std::printf("%d bursts of 4 frames, all 4 ahead of the GPU: %d with nothing set, %d with RECOMP_LOW_LATENCY=1; "
              "frames ahead: %d, %d\n", kBursts, off.bursts, on.bursts, off.frames, on.frames);
  SDL_DestroyWindow(win);
  SDL_Quit();
  if (off.bursts == 0) std::printf("FAIL: with nothing set Present() waits for the GPU\n");
  if (on.frames != 0) std::printf("FAIL: with RECOMP_LOW_LATENCY=1 Present() does not wait for the frame before\n");
  return off.bursts > 0 && on.frames == 0 ? 0 : 1;
}
