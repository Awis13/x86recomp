#pragma once
// Motion blur on the finished scene, before the HUD is drawn on it
// (Composite in metal_device.mm). Off unless asked for:
//   RECOMP_MOTION_BLUR=0..10  its strength. The shutter is open for a tenth
//                             of 1/60 s a step (10: a film camera's 180
//                             degrees at 30 frames a second), whatever the
//                             game's frame rate, never longer than the frame
//                             itself; no streak is longer than kBlurMost.
//
// The strengths and the longest streak are those measured in footage of a
// current open-world game at its settings 3 and 10: some 0.15 and 0.5 of a
// frame at 30 frames a second, and never more than 1% of the picture's width,
// which is what keeps signs and cars readable in a fast turn.
//
// Three passes:
//   blur_move_fs  how far each pixel moves while the shutter is open: from
//                 its depth and the two frames' cameras; in a mover's box
//                 (SceneMover, device.h: a vehicle) with the mover's own
//                 motion; in a `still` one (the player, the car being driven)
//                 none, while the road beside it streaks;
//   blur_tile_fs  the longest motion in each tile;
//   blur_fs       the scene along each pixel's own motion, then what is in
//                 front of it and moves across it (so a passing car's edge is
//                 as soft as the rest of it). What stands still on the screen
//                 gives no ghost beside it.

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "runtime/gfx/device.h"

namespace recomp::gfx {

inline constexpr float kBlurMost = 0.01f;  // of the picture's width: the longest streak
inline constexpr int kBlurMovers = 12;     // boxes a frame

struct MotionBlurParams {  // (MSL: MotionBlurParams)
  float m[16];  // this frame's clip space (the depth as stored) to the last frame's
  float size[2];
  float near_plane, far_plane;
  float shutter;  // the share of a frame it is open
  float reversed;
  float tile;     // pixels a side
  float movers;   // how many
};
static_assert(sizeof(MotionBlurParams) == 96);

struct BlurMover {  // (MSL: BlurMover)
  float box[16];  // clip space (the depth as stored) to the box, -1..1 in it
  float m[16];    // like MotionBlurParams::m, for what is in the box
  float still, pad[3];
};
static_assert(sizeof(BlurMover) == 144);

// The strength asked for as the share of a frame of `frame` seconds.
inline float BlurShutter(float strength, double frame) {
  return std::min(1.0f, strength * float(1.0 / 600 / frame));
}

// Tiles as large as the furthest a streak reaches to either side.
inline float BlurTile(float width) { return std::max(8.0f, std::ceil(width * kBlurMost * 0.5f)); }

// The depth value stored for a point z metres into the scene.
inline float StoredDepth(float z, float n, float f, bool reversed) {
  const float d = f / (f - n) * (1.0f - n / z);
  return reversed ? 1.0f - d : d;
}

// World space to a mover's box, -1..1 in it (row vectors). False for a box
// without a size.
inline bool WorldToBox(const SceneMover& b, double out[16]) {
  for (int i = 0; i < 3; i++) {
    const double half = (double(b.hi[i]) - b.lo[i]) * 0.5, mid = (double(b.hi[i]) + b.lo[i]) * 0.5;
    if (!(half > 1e-3)) return false;
    double at = 0;
    for (int r = 0; r < 3; r++) {
      out[r * 4 + i] = b.axis[i][r] / half;
      at += double(b.at[r]) * b.axis[i][r];
    }
    out[12 + i] = -(at + mid) / half;
  }
  out[3] = out[7] = out[11] = 0;
  out[15] = 1;
  return true;
}

// Where row vector v goes by m, on the screen (-1..1). False behind it.
inline bool BlurPoint(const float* m, const float v[4], float out[2]) {
  float o[4] = {};
  for (int k = 0; k < 4; k++)
    for (int i = 0; i < 4; i++) o[k] += v[i] * m[i * 4 + k];
  if (!(o[3] > 1e-6f)) return false;
  out[0] = o[0] / o[3];
  out[1] = o[1] / o[3];
  return true;
}

// The furthest any of nine points of the screen moved since the last frame,
// in pixels, 3 m from the camera and far away: under a pixel there is no blur
// to draw.
inline float MotionBlurReach(const MotionBlurParams& p) {
  float most = 0;
  for (float z : {std::min(3.0f, p.far_plane * 0.5f), p.far_plane * 0.99f}) {
    const float d = StoredDepth(z, p.near_plane, p.far_plane, p.reversed != 0);
    for (float x : {-0.95f, 0.0f, 0.95f})
      for (float y : {-0.95f, 0.0f, 0.95f}) {
        const float v[4] = {x, y, d, 1};
        float o[2];
        if (BlurPoint(p.m, v, o)) most = std::max(most, std::hypot((o[0] - x) * 0.5f * p.size[0], (o[1] - y) * 0.5f * p.size[1]));
      }
  }
  return most;
}

// A library of its own: only made when the blur is on.
inline constexpr const char kMotionBlurMsl[] = R"(
#include <metal_stdlib>
using namespace metal;
struct BlurOut { float4 pos [[position]]; float2 uv; };
struct MotionBlurParams {
  float4x4 m;
  float2 size;
  float near_plane, far_plane;
  float shutter, reversed, tile, movers;
};
struct BlurMover { float4x4 box; float4x4 m; float still, pad0, pad1, pad2; };
constant float kMost = 0.01;
constant int kOwnTaps = 8, kOverTaps = 6;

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

// The motion in pixels while the shutter is open, kMost at the most, and how
// far away the pixel is.
fragment half4 blur_move_fs(BlurOut in [[stage_in]], depth2d<float> depth [[texture(0)]],
                             constant MotionBlurParams& p [[buffer(0)]],
                             constant BlurMover* movers [[buffer(1)]]) {
  constexpr sampler exact(filter::nearest, address::clamp_to_edge);
  const float d = depth.sample(exact, in.uv);
  const float4 at = float4(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0, d, 1.0);
  const half4 none = half4(0.0, 0.0, half(metres(d, p)), 0.0);
  float4 prev = p.m * at;
  for (int i = 0; i < int(p.movers); i++) {
    const float4 q = movers[i].box * at;
    if (any(abs(q.xyz) > abs(q.w))) continue;
    if (movers[i].still != 0.0) return none;
    prev = movers[i].m * at;
    break;
  }
  if (!(prev.w > 1e-6)) return none;
  float2 v = (at.xy - prev.xy / prev.w) * float2(0.5, -0.5) * p.size * p.shutter;
  const float len = length(v), most = kMost * p.size.x;
  return half4(half2(len > most ? v * (most / len) : v), none.zw);
}

fragment float2 blur_tile_fs(BlurOut in [[stage_in]], texture2d<float> move [[texture(0)]],
                             constant MotionBlurParams& p [[buffer(0)]]) {
  const uint2 end = uint2(move.get_width(), move.get_height()), from = uint2(in.pos.xy) * uint(p.tile);
  float2 v = 0.0;
  for (uint y = 0; y < uint(p.tile); y += 2)
    for (uint x = 0; x < uint(p.tile); x += 2) {
      // (Every other pixel, the odd rows a step to the side.)
      const float2 o = move.read(min(from + uint2(x + (y >> 1 & 1), y), end - 1)).xy;
      if (dot(o, o) > dot(v, v)) v = o;
    }
  return v;
}

fragment float4 blur_fs(BlurOut in [[stage_in]], texture2d<float> scene [[texture(0)]],
                        texture2d<float> move [[texture(1)]], texture2d<float> tiles [[texture(2)]],
                        constant MotionBlurParams& p [[buffer(0)]]) {
  constexpr sampler smooth(filter::linear, address::clamp_to_edge);
  constexpr sampler exact(filter::nearest, address::clamp_to_edge);
  const uint2 px = uint2(in.pos.xy);
  const float4 here = scene.read(px);
  const int2 tile = int2(px / uint(p.tile)), last = int2(tiles.get_width(), tiles.get_height()) - 1;
  float2 far = 0.0;
  for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++) {
      const float2 o = tiles.read(uint2(clamp(tile + int2(x, y), int2(0), last))).xy;
      if (dot(o, o) > dot(far, far)) far = o;
    }
  const float reach = length(far);
  if (reach < 0.75) return here;
  const float3 self = move.read(px).xyz;
  const float2 v = self.xy;
  const float own = length(v), z = self.z, turn = grain(in.pos.xy);
  float3 c = here.rgb;
  // Along its own motion; not what is in front of it and moves less.
  if (own >= 0.75) {
    float n = 1.0;
    for (int i = 0; i < kOwnTaps; i++) {
      const float t = (float(i) + turn) / float(kOwnTaps) - 0.5;
      const float2 at = in.uv + v * t / p.size;
      if (any(at < 0.0) || any(at > 1.0)) continue;
      const float3 there = move.sample(exact, at).xyz;
      const float behind = saturate(2.0 - (z - there.z) / (0.05 * z));
      const float w = max(behind, saturate(length(there.xy) - abs(t) * own + 0.5));
      c += scene.sample(smooth, at).rgb * w;
      n += w;
    }
    c /= n;
  }
  // What is nearer and passes over it, as much of the time as it does.
  if (length(far - v) >= 0.75) {
    float3 over = 0.0;
    float share = 0.0;
    for (int i = 0; i < kOverTaps; i++) {
      const float t = (float(i) + turn) / float(kOverTaps) - 0.5;
      const float2 at = in.uv + far * t / p.size;
      if (any(at < 0.0) || any(at > 1.0)) continue;
      const float3 there = move.sample(exact, at).xyz;
      const float front = saturate((z - there.z) / (0.05 * z) - 1.0);
      const float w = front * saturate(length(there.xy) - abs(t) * reach + 0.5);
      over += scene.sample(smooth, at).rgb * w;
      share += w;
    }
    c = (over + c * (float(kOverTaps) - share)) / float(kOverTaps);
  }
  return float4(c, here.a);
}
)";

}  // namespace recomp::gfx
