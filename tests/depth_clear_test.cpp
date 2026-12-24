// depth_clear_test: the three clear savings of the Metal backend
// (gfx/depth_clear.h): off unless their switch is exactly 1, and with them
// off every decision is the one the backend made before them.

#include <cstdio>
#include <initializer_list>

#include "runtime/gfx/depth_clear.h"

namespace {

using namespace recomp::gfx;

int failures = 0;
void Check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    failures++;
  }
}

}  // namespace

int main() {
  for (const char* off : {(const char*)nullptr, "", "0", "11", "yes", " 1"}) {
    const DepthClearOptions o = ParseDepthClearOptions(off, off, off);
    Check(!o.skip_cleared_copy && !o.depth_only_pass && !o.clear_pass_draw, "off unless the switch is 1");
  }
  const DepthClearOptions off{}, copy = ParseDepthClearOptions("1", nullptr, nullptr), pass = ParseDepthClearOptions(nullptr, "1", nullptr),
                          draw = ParseDepthClearOptions(nullptr, nullptr, "1");
  Check(copy.skip_cleared_copy && !copy.depth_only_pass && !copy.clear_pass_draw && pass.depth_only_pass && !pass.skip_cleared_copy &&
            !pass.clear_pass_draw && draw.clear_pass_draw && !draw.skip_cleared_copy && !draw.depth_only_pass,
        "each switch turns on its own saving");

  for (unsigned flags = 0; flags < 8; flags++)
    for (bool has_depth : {false, true})
      for (bool bare : {false, true}) {
        Check(!SkipProxyCopy(off, flags), "off: the proxy is always copied");
        Check(PassMakesProxy(off, bare), "off: every pass with a proxy makes it, bare or not");
        Check(!DepthOnlyClear(off, flags, has_depth), "off: a clear always opens the colour pass");
        Check(SkipProxyCopy(copy, flags) == ((flags & 2) != 0), "on: the copy left out only when depth is cleared");
        Check(PassMakesProxy(copy, bare) == !bare, "on: a bare pass makes no proxy");
        Check(DepthOnlyClear(pass, flags, has_depth) == (!(flags & 1) && (flags & 6) && has_depth),
              "on: depth or stencil alone, with a depth target, and no colour clear");
      }
  if (failures) {
    std::fprintf(stderr, "depth_clear_test: %d failed\n", failures);
    return 1;
  }
  std::printf("depth_clear_test: ok\n");
  return 0;
}
