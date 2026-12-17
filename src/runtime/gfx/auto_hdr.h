#pragma once
// Auto HDR (RECOMP_HDR=1, macOS): the finished 8-bit frame, which the game
// tone-mapped for SDR, shown through an EDR layer (RGBA16Float, extended
// linear Display P3: the primaries the untagged SDR layer is shown with)
// with its highlights expanded into the display's headroom. Below a knee
// the colour is the SDR one exactly (1.0 = SDR white); above it the colour
// is scaled as a whole (its hue kept), driven by luminance and its largest
// channel (saturated lights lift too), with a smooth start. The blend of
// luminance and the largest channel is that of Pumbo's AdvancedAutoHDR
// ("By luminance and max channel", from MaxG3D), Shaders/Pumbo/
// AdvancedAutoHDR.fx in https://github.com/Filoppi/PumboAutoHDR, MIT,
// Copyright (c) 2023 Filippo Tarpini: see auto_hdr.LICENSE.txt. With TAA or an upscaler the HUD is left at SDR:
// the pixels that changed after the scene's composite (a copy taken then)
// are not lifted, and a frame without a 3D scene (menus, loading) not at
// all; without them (off, SMAA) the whole frame is. The peak is the
// screen's headroom at the time if that is lower (it follows the
// brightness).
//   RECOMP_HDR_PEAK=<x>       the highlights' peak, in SDR whites (default 4);
//   RECOMP_HDR_KNEE=<0..1>    the linear level the lift starts at (default 0.5);
//   RECOMP_HDR_SATURATION=<x> the highlights' saturation (default 0.95).

#include <algorithm>
#include <cstdlib>

namespace recomp::gfx {

struct AutoHdr {
  bool on = false;
  float peak = 4.0f;
  float knee = 0.5f;
  float saturation = 0.95f;
};

inline AutoHdr ParseAutoHdr() {
  AutoHdr h;
  const char* on = std::getenv("RECOMP_HDR");
  h.on = on && *on == '1';
  const auto num = [](const char* name, float def, float lo, float hi) {
    const char* s = std::getenv(name);
    if (!s || !*s) return def;
    char* end = nullptr;
    const float v = std::strtof(s, &end);
    return end != s ? std::clamp(v, lo, hi) : def;
  };
  h.peak = num("RECOMP_HDR_PEAK", h.peak, 1.0f, 16.0f);
  h.knee = num("RECOMP_HDR_KNEE", h.knee, 0.2f, 0.9f);
  h.saturation = num("RECOMP_HDR_SATURATION", h.saturation, 0.5f, 1.5f);
  return h;
}

// auto_hdr(perceptual colour 0..1, p, world): extended linear colour. p.x
// the peak in SDR whites (within the headroom), p.z the knee, p.w the
// highlights' saturation; world 0..1 how much of the lift applies (0: HUD).
inline constexpr const char kAutoHdrMsl[] = R"(
inline float3 srgb_to_linear(float3 c) {
  c = saturate(c);
  return select(pow((c + 0.055) / 1.055, 2.4), c / 12.92, c <= 0.04045);
}
inline float3 auto_hdr(float3 c, float4 p, float world) {
  const float3 lin = srgb_to_linear(c);
  const float y = dot(lin, float3(0.2126, 0.7152, 0.0722));
  const float m = max(lin.r, max(lin.g, lin.b));
  const float d = mix(m, y, 0.667);
  const float t = saturate((d - p.z) / (1.0 - p.z));
  const float w = t * t * world;  // zero slope at the knee
  float r = (d + (p.x - 1.0) * w) / max(d, 1.0e-5);
  r = min(r, p.x / max(m, 1.0e-5));  // no channel past the peak: no hue shift
  const float3 o = lin * r;
  return max(mix(float3(y * r), o, mix(1.0, p.w, w)), 0.0);
}
)";

}  // namespace recomp::gfx
