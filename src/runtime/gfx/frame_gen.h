#pragma once
// Frame generation (RECOMP_FRAMEGEN): one frame made between every two
// the game presents, shown between them, so a game held at half the
// display's refresh rate fills every refresh (30 -> 60 on a 60 Hz screen).
//
// The Metal backend interpolates with MetalFX's frame interpolator
// (macOS 26+): the scene of the last two frames before the HUD (taken at
// the composite, where the anti-aliasing or upscaling ends), the newer
// one's depth and the camera's motion from it (motion_fs), refined where
// things move on their own (FgRefine: blocks matched between the two
// frames), its near and far planes and field of view. The frames may be
// made smaller than the back buffer (FrameGenSize) and filtered up. The
// HUD is not interpolated: it is the newer frame's, put over the made one
// where it changed the scene (fg_compose_cs: a pixel the HUD's draws left
// as the composite had it is the made frame's, any other the presented
// frame's). Both frames are presented from a thread of their own, a
// refresh apart (two drawables a frame: more than the layer hands out
// ahead without the encoding thread waiting on the display).
//
// What is here is the part without Metal: the camera's numbers MetalFX
// takes, the made frames' size, and when a frame may be made
// (FrameGenPlanner), for tests.

#include <cmath>
#include <cstdint>
#include <cstring>

namespace recomp::gfx {

// The camera of a frame as MetalFX's interpolator takes it.
struct FrameGenCamera {
  float near_plane = 0, far_plane = 0;
  float fov_y_deg = 0;  // vertical field of view
  float aspect = 0;     // width / height of the view
};

// From a world-to-view and view-to-clip split of the camera (row vectors,
// D3D's: RtSplitCamera's, whose projection keeps the scale of w: column 3
// is k * view z) and its near and far planes. False if the projection is
// not a perspective one.
inline bool FrameGenCameraOf(const double proj[16], double near_plane, double far_plane, FrameGenCamera* out) {
  const double sx = proj[0], sy = proj[5], k = proj[11];
  if (!(std::fabs(sx) > 1e-12) || !(std::fabs(sy) > 1e-12) || !(std::fabs(k) > 1e-12)) return false;
  if (!(near_plane > 0) || !(far_plane > near_plane) || !std::isfinite(far_plane)) return false;
  // y' / w' = sy y / (k z): cot(fov / 2) = sy / k.
  const double t = std::fabs(k / sy);
  const double fov = 2.0 * std::atan(t) * (180.0 / 3.14159265358979323846);
  const double aspect = std::fabs(sy / sx);
  if (!(fov > 1.0 && fov < 179.0) || !(aspect > 0.05 && aspect < 20.0)) return false;
  out->near_plane = float(near_plane);
  out->far_plane = float(far_plane);
  out->fov_y_deg = float(fov);
  out->aspect = float(aspect);
  return true;
}

// The size frames are made at for a back buffer of bw x bh: `scale` of
// it (0: as much as fits in max_pixels, at most all of it), even, at
// least 64; the back buffer's own above 0.97 of it.
inline void FrameGenSize(uint32_t bw, uint32_t bh, double scale, double max_pixels, uint32_t* w, uint32_t* h) {
  double s = scale > 0 ? scale : std::fmin(1.0, std::sqrt(max_pixels / (double(bw) * double(bh))));
  if (!(s <= 0.97)) {  // (NaN too: the back buffer's size)
    *w = bw;
    *h = bh;
    return;
  }
  auto side = [&](uint32_t v) {
    const uint32_t r = uint32_t(double(v) * s / 2.0 + 0.5) * 2;
    return r < 64 ? (v < 64 ? v : 64) : r;
  };
  *w = side(bw);
  *h = side(bh);
}

// Whether each presented frame gets one made before it, and with what
// history. Fed on the thread that records frames, once per Present.
class FrameGenPlanner {
 public:
  // Why a presented frame had no frame made before it.
  enum class Skip : uint8_t {
    None,       // one was made
    NoScene,    // the frame drew no scene with a camera (menus, loading, video)
    NoLast,     // the frame before it did not
    Cut,        // the camera cut (or the scene changed size) between them
    Gap,        // too long since the frame before (a hitch, a pause)
    Count
  };

  struct Frame {
    bool scene = false;   // its scene, depth and camera were taken at the composite
    bool cut = false;     // its camera cut from the last frame's
    uint32_t w = 0, h = 0;  // the scene's size as taken (a change is a cut)
    double t = 0;         // when it was presented, in seconds
  };

  struct Plan {
    bool make = false;   // make a frame between the last one and this one
    bool reset = false;  // MetalFX's history starts again (the last one made none)
    float dt = 0;        // seconds between the two frames
    Skip skip = Skip::None;
  };

  // max_gap: the longest time between two frames that are interpolated
  // (longer: a hitch or a pause, shown as it is).
  explicit FrameGenPlanner(double max_gap = 0.25) : max_gap_(max_gap) {}

  Plan Next(const Frame& f) {
    Plan p;
    if (!f.scene) p.skip = Skip::NoScene;
    else if (!last_.scene) p.skip = Skip::NoLast;
    else if (f.cut || f.w != last_.w || f.h != last_.h) p.skip = Skip::Cut;
    else if (!(f.t > last_.t) || f.t - last_.t > max_gap_) p.skip = Skip::Gap;
    if (p.skip == Skip::None) {
      p.make = true;
      p.reset = !made_last_;
      p.dt = float(f.t - last_.t);
    }
    made_last_ = p.make;
    last_ = f;
    counts_[size_t(p.skip)]++;
    return p;
  }

  // Frames planned since the last call, by outcome (Skip::None: made).
  void TakeCounts(uint64_t out[size_t(Skip::Count)]) {
    std::memcpy(out, counts_, sizeof counts_);
    std::memset(counts_, 0, sizeof counts_);
  }

 private:
  double max_gap_;
  Frame last_;
  bool made_last_ = false;
  uint64_t counts_[size_t(Skip::Count)] = {};
};

}  // namespace recomp::gfx
