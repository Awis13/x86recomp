#pragma once
// Three savings on passes that clear (Metal backend), each off unless its
// switch is 1:
//   RECOMP_SKIP_CLEARED_DEPTH_COPY: a pass that clears depth does not first
//     copy the depth buffer into its full-size proxy (the clear overwrites
//     it); the copy's stencil clear is done by the pass instead. A pass
//     opened without depth (bare) then makes no proxy either.
//   RECOMP_DEPTH_ONLY_CLEAR: a pending clear of depth or stencil alone runs
//     as a pass with no colour attachment, so the colour target is neither
//     loaded nor stored for it.
//   RECOMP_CLEAR_PASS_DRAW: a pass that does nothing but clear gets one
//     triangle that writes nothing. Apple's GPUs run the vertex work of
//     later passes, and of the next frame, alongside the pixel work of
//     earlier ones; a pass without any draw stops that: no vertex work
//     after it starts before all pixel work before it is done. A guest that
//     clears a depth buffer and then draws elsewhere has such a pass every
//     frame, and its GPU works on one frame at a time.

#include <cstdlib>

namespace recomp::gfx {

struct DepthClearOptions {
  bool skip_cleared_copy = false;
  bool depth_only_pass = false;
  bool clear_pass_draw = false;
};

inline DepthClearOptions ParseDepthClearOptions(const char* skip_copy, const char* depth_only, const char* clear_draw) {
  DepthClearOptions o;
  o.skip_cleared_copy = skip_copy && skip_copy[0] == '1' && !skip_copy[1];
  o.depth_only_pass = depth_only && depth_only[0] == '1' && !depth_only[1];
  o.clear_pass_draw = clear_draw && clear_draw[0] == '1' && !clear_draw[1];
  return o;
}

inline DepthClearOptions DepthClearOptionsFromEnv() {
  return ParseDepthClearOptions(std::getenv("RECOMP_SKIP_CLEARED_DEPTH_COPY"), std::getenv("RECOMP_DEPTH_ONLY_CLEAR"),
                                std::getenv("RECOMP_CLEAR_PASS_DRAW"));
}

// The clear flags are the device's: 1 colour, 2 depth, 4 stencil.

// Whether the first-of-frame copy into the proxy can be left out.
inline bool SkipProxyCopy(const DepthClearOptions& o, unsigned clear_flags) {
  return o.skip_cleared_copy && (clear_flags & 2) != 0;
}

// Whether a pass gets the depth proxy at all (a bare pass draws without depth).
inline bool PassMakesProxy(const DepthClearOptions& o, bool bare) { return !(o.skip_cleared_copy && bare); }

// Whether a pending clear runs as a pass without colour.
inline bool DepthOnlyClear(const DepthClearOptions& o, unsigned clear_flags, bool has_depth) {
  return o.depth_only_pass && !(clear_flags & 1) && (clear_flags & 6) != 0 && has_depth;
}

}  // namespace recomp::gfx
