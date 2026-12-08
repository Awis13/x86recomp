// Frame generation's plain parts (runtime/gfx/frame_gen.h): the camera's
// numbers for the interpolator from a projection, the made frames' size,
// and FrameGenPlanner's choice of the frames that get one made before
// them (and when the interpolator's history starts again).

#include <cmath>
#include <cstdio>

#include "runtime/gfx/frame_gen.h"

namespace {

int g_failures = 0;

void Check(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what);
    g_failures++;
  }
}

bool Near(double a, double b, double eps) { return std::fabs(a - b) <= eps; }

using recomp::gfx::FrameGenCamera;
using recomp::gfx::FrameGenCameraOf;
using recomp::gfx::FrameGenPlanner;
using recomp::gfx::FrameGenSize;
using Skip = FrameGenPlanner::Skip;

// A D3D perspective projection (row vectors) with w = k * view z.
void Perspective(double fov_deg, double aspect, double zn, double zf, double k, double out[16]) {
  for (int i = 0; i < 16; i++) out[i] = 0;
  const double ys = k / std::tan(fov_deg * 3.14159265358979323846 / 360.0);
  out[0] = ys / aspect;
  out[5] = ys;
  out[10] = k * zf / (zf - zn);
  out[11] = k;
  out[14] = -k * zn * zf / (zf - zn);
}

void Camera() {
  double p[16];
  FrameGenCamera c;
  Perspective(60.0, 16.0 / 9.0, 0.1, 1000.0, 1.0, p);
  Check(FrameGenCameraOf(p, 0.1, 1000.0, &c), "a perspective projection is taken");
  Check(Near(c.fov_y_deg, 60.0, 1e-3) && Near(c.aspect, 16.0 / 9.0, 1e-5), "its field of view and aspect");
  Check(Near(c.near_plane, 0.1, 1e-6) && Near(c.far_plane, 1000.0, 1e-3), "its near and far planes");
  // The scale of w does not change the angle.
  Perspective(45.0, 1.6, 0.05, 500.0, 2.5, p);
  Check(FrameGenCameraOf(p, 0.05, 500.0, &c) && Near(c.fov_y_deg, 45.0, 1e-3) && Near(c.aspect, 1.6, 1e-5),
        "w scaled: the same camera");
  // Mirrored (a negative scale): the same numbers.
  p[5] = -p[5];
  Check(FrameGenCameraOf(p, 0.05, 500.0, &c) && Near(c.fov_y_deg, 45.0, 1e-3), "y flipped: the same camera");
  // Not a perspective projection, or planes that make no sense.
  double o[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  Check(!FrameGenCameraOf(o, 0.1, 100.0, &c), "an orthographic projection is refused");
  Perspective(60.0, 1.0, 0.1, 100.0, 1.0, p);
  Check(!FrameGenCameraOf(p, 0.0, 100.0, &c), "no near plane: refused");
  Check(!FrameGenCameraOf(p, 10.0, 5.0, &c), "far before near: refused");
  Check(!FrameGenCameraOf(p, 0.1, INFINITY, &c), "an infinite far plane: refused");
}

void Size() {
  uint32_t w = 0, h = 0;
  FrameGenSize(1920, 1200, 0, 1440.0 * 900.0, &w, &h);
  Check(w == 1440 && h == 900, "auto: 1920x1200 made at 1440x900");
  FrameGenSize(2560, 1600, 0, 1440.0 * 900.0, &w, &h);
  Check(w == 1440 && h == 900, "auto: 2560x1600 made at 1440x900");
  FrameGenSize(1280, 800, 0, 1440.0 * 900.0, &w, &h);
  Check(w == 1280 && h == 800, "auto: a smaller back buffer at its own size");
  FrameGenSize(1470, 920, 0, 1440.0 * 900.0, &w, &h);
  Check(w == 1470 && h == 920, "auto: within 3% of the limit, the back buffer's size");
  FrameGenSize(1920, 1080, 1.0, 1440.0 * 900.0, &w, &h);
  Check(w == 1920 && h == 1080, "scale 1: the back buffer's size");
  FrameGenSize(1921, 1081, 0.5, 0, &w, &h);
  Check(w == 960 && h == 540, "scale 0.5: half, even");
  FrameGenSize(100, 60, 0.25, 0, &w, &h);
  Check(w == 64 && h == 60, "at least 64 (or the back buffer's side)");
}

FrameGenPlanner::Frame F(bool scene, double t, bool cut = false, uint32_t w = 1920, uint32_t h = 1200) {
  FrameGenPlanner::Frame f;
  f.scene = scene;
  f.t = t;
  f.cut = cut;
  f.w = w;
  f.h = h;
  return f;
}

void Planner() {
  FrameGenPlanner p(0.25);
  const double dt = 1.0 / 30.0;
  double t = 1.0;
  auto next = [&](bool scene, bool cut = false, uint32_t w = 1920) {
    t += dt;
    return p.Next(F(scene, t, cut, w));
  };
  FrameGenPlanner::Plan r = next(false);
  Check(!r.make && r.skip == Skip::NoScene, "a menu frame: none made");
  r = next(true);
  Check(!r.make && r.skip == Skip::NoLast, "the first frame with a scene: none (nothing before it)");
  r = next(true);
  Check(r.make && r.reset && Near(r.dt, dt, 1e-6), "the second: made, the history started");
  r = next(true);
  Check(r.make && !r.reset, "the third: made, with history");
  r = next(true, true);
  Check(!r.make && r.skip == Skip::Cut, "a camera cut: none");
  r = next(true);
  Check(r.make && r.reset, "after a cut: made, the history started again");
  r = next(true, false, 1280);
  Check(!r.make && r.skip == Skip::Cut, "the scene's size changed: none");
  r = next(true, false, 1280);
  Check(r.make && r.reset, "then made again at the new size");
  t += 0.5;
  r = next(true, false, 1280);
  Check(!r.make && r.skip == Skip::Gap, "after a hitch: none");
  r = p.Next(F(true, t, false, 1280));
  Check(!r.make && r.skip == Skip::Gap, "no time between two frames: none");
  r = next(true, false, 1280);
  Check(r.make && r.reset, "then made again");
  uint64_t c[size_t(Skip::Count)];
  p.TakeCounts(c);
  Check(c[size_t(Skip::None)] == 5 && c[size_t(Skip::NoScene)] == 1 && c[size_t(Skip::NoLast)] == 1 &&
            c[size_t(Skip::Cut)] == 2 && c[size_t(Skip::Gap)] == 2,
        "the counts by outcome");
  p.TakeCounts(c);
  uint64_t sum = 0;
  for (uint64_t v : c) sum += v;
  Check(sum == 0, "the counts start again once taken");
}

}  // namespace

int main() {
  Camera();
  Size();
  Planner();
  if (g_failures) {
    std::printf("%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("frame_gen: all passed\n");
  return 0;
}
