#include <cmath>
#include <cstdio>
#include <vector>

#include "runtime/gfx/drs_control.h"

namespace {

int g_fail = 0;
#define CHECK(cond, msg)                                                   \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg); \
      g_fail++;                                                            \
    }                                                                      \
  } while (0)

void TestAllFourCaps() {
  // 100% cap -> multiple tiers ending at exact 1.00
  auto t100 = recomp::gfx::BuildDrsTiers(0.50f, 1.00f);
  CHECK(t100.size() >= 4, "100% cap should have multiple tiers");
  CHECK(std::fabs(t100.front() - 0.50f) < 1e-4f, "100% min tier should be 0.50");
  CHECK(std::fabs(t100.back() - 1.00f) < 1e-4f, "100% max tier should be exact 1.00");

  // 67% cap -> includes exact 0.67 at top and lower tiers below it
  auto t67 = recomp::gfx::BuildDrsTiers(0.50f, 0.67f);
  CHECK(t67.size() >= 2, "67% cap should have at least 2 tiers");
  CHECK(std::fabs(t67.back() - 0.67f) < 1e-4f, "67% max tier must be exact 0.67");

  // 58% cap -> includes exact 0.58 and 0.50
  auto t58 = recomp::gfx::BuildDrsTiers(0.50f, 0.58f);
  CHECK(t58.size() == 2, "58% cap with 0.50 min should have 2 tiers (0.50, 0.58)");
  CHECK(std::fabs(t58.front() - 0.50f) < 1e-4f && std::fabs(t58.back() - 0.58f) < 1e-4f,
        "58% tiers should be {0.50, 0.58}");

  // 50% cap -> fixed scale (1 tier), no stepping
  auto t50 = recomp::gfx::BuildDrsTiers(0.50f, 0.50f);
  CHECK(t50.size() == 1 && std::fabs(t50[0] - 0.50f) < 1e-4f,
        "50% cap at 0.50 hardware floor must report fixed single tier");
}

void TestSerialGatingOverloadAndRecovery() {
  recomp::gfx::DrsController c;
  c.Configure(0.50f, 0.67f, 0.67f);
  float scale = 0.67f;

  // Repeated same serial must be ignored even under overload
  for (int i = 0; i < 30; i++) {
    CHECK(!c.Step(1, 25.0, 60, &scale), "Repeated serial must never advance DRS");
  }
  // Invalid/zero GPU durations must be ignored
  CHECK(!c.Step(2, 0.0, 60, &scale), "Zero GPU time must be ignored");
  CHECK(!c.Step(3, 999.0, 60, &scale), "Out-of-range GPU time must be ignored");

  // Sustained GPU overload across distinct serials -> steps down from 0.67
  bool stepped_down = false;
  uint64_t serial = 10;
  for (int i = 0; i < 20; i++) {
    if (c.Step(++serial, 18.0, 60, &scale)) {
      stepped_down = true;
      break;
    }
  }
  CHECK(stepped_down && scale < 0.67f, "Sustained GPU overload should step down below 0.67");

  // Sustained low GPU load -> recovers all the way back to exact 0.67
  bool recovered = false;
  for (int i = 0; i < 120; i++) {
    if (c.Step(++serial, 5.0, 60, &scale)) {
      if (std::fabs(scale - 0.67f) < 1e-4f) {
        recovered = true;
        break;
      }
    }
  }
  CHECK(recovered, "DRS must recover all the way back to exact 0.67 cap");
}

}  // namespace

int main() {
  TestAllFourCaps();
  TestSerialGatingOverloadAndRecovery();
  if (g_fail) return 1;
  std::printf("ok\n");
  return 0;
}
