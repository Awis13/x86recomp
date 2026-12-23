// The Metal device's frame pacing options (runtime/gfx/frame_pace_options.h):
// nothing changes until RECOMP_LOW_LATENCY=1, and each option set by itself
// wins over what low latency would choose.

#include "runtime/gfx/frame_pace_options.h"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <utility>

using recomp::gfx::FramePaceOptions;
using Display = FramePaceOptions::Display;

static int failures = 0;
#define CHECK(x) \
  do { \
    if (!(x)) { \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); \
      failures++; \
    } \
  } while (0)

static FramePaceOptions With(std::initializer_list<std::pair<const char*, const char*>> env) {
  for (const char* n : {"RECOMP_LOW_LATENCY", "RECOMP_FRAMES_IN_FLIGHT", "RECOMP_PACE_PRESENT", "RECOMP_DRAWABLES"})
    unsetenv(n);
  for (const auto& [n, v] : env) setenv(n, v, 1);
  return FramePaceOptions::FromEnv(4);
}

int main() {
  // Off by default, and with anything but 1.
  for (const FramePaceOptions& o : {With({}), With({{"RECOMP_LOW_LATENCY", "0"}}), With({{"RECOMP_LOW_LATENCY", ""}})}) {
    CHECK(!o.low_latency);
    CHECK(o.in_flight == 4 && !o.explicit_in_flight);
    CHECK(o.display == Display::Off && !o.PacesOnDisplay(true) && !o.PacesOnDisplay(false));
    CHECK(o.DrawablesFor(true) == 3 && o.DrawablesFor(false) == 3);
  }
  {
    const FramePaceOptions o = With({{"RECOMP_LOW_LATENCY", "1"}});
    CHECK(o.low_latency);
    CHECK(o.in_flight == 2 && !o.explicit_in_flight);
    CHECK(o.PacesOnDisplay(true) && !o.PacesOnDisplay(false));
    CHECK(o.DrawablesFor(true) == 3 && o.DrawablesFor(false) == 2);
  }
  // The other options by themselves, as before: low latency stays off.
  {
    const FramePaceOptions o = With({{"RECOMP_PACE_PRESENT", "1"}, {"RECOMP_FRAMES_IN_FLIGHT", "3"},
                                     {"RECOMP_DRAWABLES", "2"}});
    CHECK(!o.low_latency && o.in_flight == 3);
    CHECK(o.PacesOnDisplay(true) && o.PacesOnDisplay(false));
    CHECK(o.DrawablesFor(true) == 2 && o.DrawablesFor(false) == 2);
  }
  // And over low latency's choices.
  {
    const FramePaceOptions o = With({{"RECOMP_LOW_LATENCY", "1"}, {"RECOMP_PACE_PRESENT", "0"},
                                     {"RECOMP_FRAMES_IN_FLIGHT", "4"}, {"RECOMP_DRAWABLES", "3"}});
    CHECK(o.low_latency && o.in_flight == 4 && o.explicit_in_flight);
    CHECK(!o.PacesOnDisplay(true) && !o.PacesOnDisplay(false));
    CHECK(o.DrawablesFor(true) == 3 && o.DrawablesFor(false) == 3);
  }
  CHECK(With({{"RECOMP_FRAMES_IN_FLIGHT", "9"}}).in_flight == 4);
  CHECK(With({{"RECOMP_FRAMES_IN_FLIGHT", "0"}}).in_flight == 1);
  if (failures) return 1;
  std::puts("frame_pace_options_test: ok");
  return 0;
}
