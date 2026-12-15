#include <cstdio>
#include <initializer_list>

#include "runtime/gfx/depth_proxy.h"

int main() {
  using recomp::gfx::NeedsDepthCopy;
  for (bool enabled : {false, true}) {
    for (bool stencil : {false, true}) {
      for (uint32_t flags = 0; flags < 8; ++flags) {
        uint64_t frame = 0;
        uint32_t clear = flags;
        uint8_t value = 37;
        const bool copy = NeedsDepthCopy(frame, 1, enabled, stencil, clear, value);
        const bool implicit = enabled && stencil && (flags & 6) == 2;
        if (frame != 1 || copy != (!enabled || !(flags & 2)) ||
            clear != (implicit ? flags | 4 : flags) || value != (implicit ? 0 : 37)) return 1;
        // A later use in the same frame must retain prior writes to both planes.
        clear = 2;
        value = 13;
        if (NeedsDepthCopy(frame, 1, enabled, stencil, clear, value) || clear != 2 || value != 13) return 2;
        clear = 0;
        if (!NeedsDepthCopy(frame, 2, enabled, stencil, clear, value) || frame != 2) return 3;
      }
    }
  }
  std::puts("depth_proxy_test: ok");
}
