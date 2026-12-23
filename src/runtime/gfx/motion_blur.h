#pragma once
// The camera's motion blur on the finished scene, before the HUD is drawn on
// it (Composite in metal_device.mm). Off unless asked for:
//   RECOMP_MOTION_BLUR=0..2  how long the shutter is open, in 1/60 s (1: a
//                            film camera's 180 degrees at 30 frames a second,
//                            whatever the game's frame rate; never more than
//                            the frame itself).
//
// The blur is from the camera alone (each point's place in the last frame,
// from its depth), so what moves with the camera - the player, the car being
// driven - would be smeared where it stands still on the screen. All of that
// is near: nothing nearer than kBlurNear is blurred, the full blur starts at
// kBlurFull, and a sample that falls on something near does not count (no
// ghost of the car on the road behind it).

#include <algorithm>
#include <cmath>

namespace recomp::gfx {

inline constexpr float kBlurNear = 9.0f, kBlurFull = 18.0f;  // metres from the camera
inline constexpr float kBlurMost = 0.03f;                    // of the picture's width

struct MotionBlurParams {  // (MSL: MotionBlurParams)
  float m[16];  // this frame's clip space (the depth as stored) to the last frame's
  float size[2];
  float near_plane, far_plane;
  float shutter;  // the share of a frame it is open
  float reversed, pad[2];
};
static_assert(sizeof(MotionBlurParams) == 96);

// The depth value stored for a point z metres into the scene.
inline float StoredDepth(float z, float n, float f, bool reversed) {
  const float d = f / (f - n) * (1.0f - n / z);
  return reversed ? 1.0f - d : d;
}

// The furthest any of nine points of the screen moved since the last frame,
// in pixels, at kBlurFull and far away: under a pixel there is no blur to
// draw.
inline float MotionBlurReach(const MotionBlurParams& p) {
  float most = 0;
  for (float z : {std::min(kBlurFull, p.far_plane * 0.5f), p.far_plane * 0.99f}) {
    const float d = StoredDepth(z, p.near_plane, p.far_plane, p.reversed != 0);
    for (float x : {-0.95f, 0.0f, 0.95f})
      for (float y : {-0.95f, 0.0f, 0.95f}) {
        const float v[4] = {x, y, d, 1};
        float o[4] = {};
        for (int k = 0; k < 4; k++)
          for (int i = 0; i < 4; i++) o[k] += v[i] * p.m[i * 4 + k];
        if (!(o[3] > 1e-6f)) continue;
        most = std::max(most, std::hypot((o[0] / o[3] - x) * 0.5f * p.size[0], (o[1] / o[3] - y) * 0.5f * p.size[1]));
      }
  }
  return most;
}

// blur_fs reads a copy of the scene. A library of its own: only made when the
// blur is on.
inline constexpr const char kMotionBlurMsl[] = R"(
#include <metal_stdlib>
using namespace metal;
struct BlurOut { float4 pos [[position]]; float2 uv; };
struct MotionBlurParams {
  float4x4 m;
  float2 size;
  float near_plane, far_plane;
  float shutter, reversed;
  float2 pad;
};
constant float kNear = 9.0, kFull = 18.0, kMost = 0.03;
constant int kTaps = 10;

vertex BlurOut blur_vs(uint vid [[vertex_id]]) {
  float2 t = float2((vid << 1) & 2, vid & 2);
  BlurOut o;
  o.pos = float4(t * 2.0 - 1.0, 0.0, 1.0);
  o.uv = float2(t.x, 1.0 - t.y);
  return o;
}

// Interleaved gradient noise (Jimenez), 0..1.
static float grain(float2 p) { return fract(52.9829189 * fract(dot(p, float2(0.06711056, 0.00583715)))); }

static float metres(float d, constant MotionBlurParams& p) {
  if (p.reversed != 0.0) d = 1.0 - d;
  return p.near_plane * p.far_plane / max(p.far_plane - d * (p.far_plane - p.near_plane), 1e-6);
}

fragment float4 blur_fs(BlurOut in [[stage_in]], texture2d<float> scene [[texture(0)]],
                             depth2d<float> depth [[texture(1)]], constant MotionBlurParams& p [[buffer(0)]]) {
  constexpr sampler smooth(filter::linear, address::clamp_to_edge);
  constexpr sampler exact(filter::nearest, address::clamp_to_edge);
  const float4 here = scene.read(uint2(in.pos.xy));
  const float d = depth.sample(exact, in.uv);
  const float far = smoothstep(kNear, kFull, metres(d, p));
  float3 c = here.rgb;
  const float4 prev = p.m * float4(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0, d, 1.0);
  if (far > 0.0 && prev.w > 1e-6) {
    float2 v = (float2(prev.x, -prev.y) / prev.w * 0.5 + 0.5 - in.uv) * p.shutter * far;
    const float len = length(v * p.size), most = kMost * p.size.x;
    if (len > most) v *= most / len;
    if (len > 0.75) {
      const float turn = grain(in.pos.xy);
      float3 sum = c;
      float n = 1.0;
      for (int i = 0; i < kTaps; i++) {
        const float2 at = in.uv + v * ((float(i) + turn) / float(kTaps) - 0.5);
        if (any(at < 0.0) || any(at > 1.0)) continue;
        const float w = smoothstep(kNear, kFull, metres(depth.sample(exact, at), p));
        sum += scene.sample(smooth, at).rgb * w;
        n += w;
      }
      c = sum / n;
    }
  }
  return float4(c, here.a);
}
)";

}  // namespace recomp::gfx
