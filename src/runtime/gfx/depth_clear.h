#pragma once
// Two savings on passes that clear depth (Metal backend), each off unless
// its switch is 1:
//   RECOMP_SKIP_CLEARED_DEPTH_COPY: a pass that clears depth does not first
//     copy the depth buffer into its full-size proxy (the clear overwrites
//     it); the copy's stencil clear is done by the pass instead. A pass
//     opened without depth (bare) then makes no proxy either.
//   RECOMP_DEPTH_ONLY_CLEAR: a pending clear of depth or stencil alone runs
//     as a pass with no colour attachment, so the colour target is neither
//     loaded nor stored for it.

#include <cstdlib>

namespace recomp::gfx {

struct DepthClearOptions {
  bool skip_cleared_copy = false;
  bool depth_only_pass = false;
};

inline DepthClearOptions ParseDepthClearOptions(const char* skip_copy, const char* depth_only) {
  DepthClearOptions o;
  o.skip_cleared_copy = skip_copy && skip_copy[0] == '1' && !skip_copy[1];
  o.depth_only_pass = depth_only && depth_only[0] == '1' && !depth_only[1];
  return o;
}

inline DepthClearOptions DepthClearOptionsFromEnv() {
  return ParseDepthClearOptions(std::getenv("RECOMP_SKIP_CLEARED_DEPTH_COPY"), std::getenv("RECOMP_DEPTH_ONLY_CLEAR"));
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
