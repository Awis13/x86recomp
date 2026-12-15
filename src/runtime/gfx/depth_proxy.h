#pragma once

#include <cstdint>

namespace recomp::gfx {

// A full-size proxy is initialized once per frame and size. Copying also
// zeroes stencil. A whole-attachment depth clear at first use can replace
// that copy if the pass supplies the same implicit stencil clear. Explicit
// stencil clears always win. Partial clears are draws, never load actions.
inline bool NeedsDepthCopy(uint64_t& initialized, uint64_t frame, bool skip_cleared, bool stencil,
                           uint32_t& clear, uint8_t& clear_stencil) {
  if (initialized == frame) return false;
  initialized = frame;
  if (!skip_cleared || !(clear & 2)) return true;
  if (stencil && !(clear & 4)) {
    clear |= 4;
    clear_stencil = 0;
  }
  return false;
}

}  // namespace recomp::gfx
