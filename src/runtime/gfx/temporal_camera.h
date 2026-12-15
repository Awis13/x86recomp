#pragma once

#include <cmath>
#include <limits>

#include "runtime/gfx/matrix4.h"

namespace recomp::gfx {

// A composited frame can be a spatial fallback. Only a successful temporal
// resolve with an invertible camera can seed the next frame. Keep that
// decision separate from whether this frame can itself reuse history.
struct TemporalCamera {
  bool valid = false;
  bool reproject = false;
  double transform[16] = {};

  TemporalCamera(const double* current, const double* previous) {
    double inverse[16];
    for (int i = 0; i < 16; ++i)
      if (!std::isfinite(current[i])) return;
    if (!Invert4(current, inverse)) return;
    for (double v : inverse)
      if (!std::isfinite(v)) return;
    valid = true;
    if (!previous) return;
    Mul4(inverse, previous, transform);
    for (double v : transform)
      if (!std::isfinite(v) || std::abs(v) > std::numeric_limits<float>::max() * .5) return;
    reproject = true;
  }
};

}  // namespace recomp::gfx
