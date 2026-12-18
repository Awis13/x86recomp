#pragma once
// Dynamic Resolution Scaling (DRS) tier builder and hysteresis controller.
//
// Consumes pure GPU scene duration samples tagged with a monotonic frame serial
// (never end-to-end CPU+queue+display latency), counting each serial at most
// once, and steps cleanly across hardware-supported tiers that always include
// the exact configured cap.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace recomp::gfx {

// Build sorted ascending DRS scale tiers within [min_scale, max_scale], always
// including exact max_scale as the top tier. When max_scale <= min_scale + eps,
// returns a single-element vector {max_scale} (fixed scale, no stepping).
inline std::vector<float> BuildDrsTiers(float min_scale, float max_scale) {
  max_scale = std::clamp(max_scale, 0.25f, 1.0f);
  min_scale = std::clamp(min_scale, 0.25f, max_scale);
  std::vector<float> out;
  if (max_scale - min_scale < 0.025f) {
    out.push_back(max_scale);
    return out;
  }
  static constexpr float kAnchors[] = {0.33f, 0.42f, 0.50f, 0.58f, 0.67f, 0.77f, 0.88f, 1.00f};
  out.push_back(min_scale);
  for (float a : kAnchors) {
    if (a > out.back() + 0.03f && a < max_scale - 0.03f) out.push_back(a);
  }
  out.push_back(max_scale);
  return out;
}

struct DrsController {
  std::vector<float> tiers;
  int cur_tier = 0;
  uint64_t last_serial = 0;
  double ema_ms = 0.0;
  int over = 0;
  int under = 0;

  void Configure(float min_scale, float max_scale, float current_scale) {
    tiers = BuildDrsTiers(min_scale, max_scale);
    cur_tier = int(tiers.size()) - 1;
    float best_diff = 1e9f;
    for (int i = 0; i < int(tiers.size()); i++) {
      const float d = std::fabs(tiers[i] - current_scale);
      if (d < best_diff) {
        best_diff = d;
        cur_tier = i;
      }
    }
    over = 0;
    under = 0;
  }

  void ResetSamples() {
    ema_ms = 0.0;
    over = 0;
    under = 0;
  }

  // Feed one completed GPU scene sample. Returns true and writes *out_scale
  // when the controller decides to change tiers.
  bool Step(uint64_t sample_serial, double gpu_ms, int target_fps, float* out_scale) {
    if (tiers.size() <= 1 || target_fps <= 0) return false;
    if (sample_serial == 0 || sample_serial <= last_serial) return false;
    if (!(gpu_ms > 0.1 && gpu_ms < 500.0)) return false;

    last_serial = sample_serial;
    ema_ms = ema_ms <= 0.0 ? gpu_ms : (ema_ms * 0.85 + gpu_ms * 0.15);
    const double budget_ms = 0.85 * (1000.0 / double(target_fps));
    int next_tier = cur_tier;
    if (ema_ms > budget_ms * 1.08) {
      over++;
      under = 0;
      if (over >= 12 && cur_tier > 0) next_tier = cur_tier - 1;
    } else if (ema_ms < budget_ms * 0.72) {
      under++;
      over = 0;
      if (under >= 60 && cur_tier + 1 < int(tiers.size())) next_tier = cur_tier + 1;
    } else {
      over = 0;
      under = 0;
    }
    if (next_tier == cur_tier) return false;
    cur_tier = next_tier;
    over = 0;
    under = 0;
    if (out_scale) *out_scale = tiers[cur_tier];
    return true;
  }
};

}  // namespace recomp::gfx
