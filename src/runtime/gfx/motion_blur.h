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
// Four passes, the first at half the picture's width and height:
//   blur_move_fs  how far each pixel moves while the shutter is open: from
//                 its depth and the two frames' cameras; then, over that and
//                 only where it is on the screen, blur_box_fs for each
//                 mover's box (SceneMover, device.h: a vehicle) with the
//                 mover's own motion, or none in a `still` one (the player,
//                 the car being driven), while the road beside it streaks;
//   blur_tile_cs  the longest motion in each tile, how much it varies and how
//                 near the nearest of it is;
//   blur_near_cs  the same with the tiles around it;
//   blur_fs       from the finished scene into a texture that takes its place:
//                 as it was in the tiles where nothing moves, elsewhere the
//                 scene along each pixel's own motion, then what is in front of it and moves
//                 across it (so a passing car's edge is as soft as the rest
//                 of it). What stands still on the screen gives no ghost
//                 beside it. Where everything around moves alike, or nothing
//                 around is nearer, there is no edge to look for, and it is
//                 just the first of these.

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
  float rect[4];  // where the box is on the screen: left, bottom, right, top, -1..1
  float still, pad[3];
};
static_assert(sizeof(BlurMover) == 160);

// The strength asked for as the share of a frame of `frame` seconds.
inline float BlurShutter(float strength, double frame) {
  return std::min(1.0f, strength * float(1.0 / 600 / frame));
}

// Tiles as large as the furthest a streak reaches to either side, even.
inline float BlurTile(float width) { return std::max(8.0f, 2.0f * std::ceil(width * kBlurMost * 0.25f)); }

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

// Where a mover's box is on the screen, for BlurMover::rect; all of the screen
// when some of it is behind the camera.
inline void BoxRect(const SceneMover& b, const double vp[16], float rect[4]) {
  float m[16];
  for (int i = 0; i < 16; i++) m[i] = float(vp[i]);
  rect[0] = rect[1] = 1;
  rect[2] = rect[3] = -1;
  for (int c = 0; c < 8; c++) {
    float v[4] = {b.at[0], b.at[1], b.at[2], 1}, o[2];
    for (int i = 0; i < 3; i++)
      for (int r = 0; r < 3; r++) v[r] += b.axis[i][r] * (c >> i & 1 ? b.hi[i] : b.lo[i]);
    if (!BlurPoint(m, v, o)) {
      rect[0] = rect[1] = -1;
      rect[2] = rect[3] = 1;
      return;
    }
    for (int i = 0; i < 2; i++) {
      rect[i] = std::max(-1.0f, std::min(rect[i], o[i]));
      rect[2 + i] = std::min(1.0f, std::max(rect[2 + i], o[i]));
    }
  }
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

// The drawn passes' functions; blur_box is drawn over blur_move, in the same
// pass. Between them and the blur: the two on the tiles, in one encoder.
inline constexpr int kBlurPipes = 3, kBlurKernels = 2;
inline constexpr const char* kBlurFunctions[kBlurPipes][2] = {
    {"blur_vs", "blur_move_fs"}, {"blur_box_vs", "blur_box_fs"}, {"blur_tile_vs", "blur_fs"}};
inline constexpr const char* kBlurKernelNames[kBlurKernels] = {"blur_tile_cs", "blur_near_cs"};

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
struct BlurMover { float4x4 box; float4x4 m; float4 rect; float still, pad0, pad1, pad2; };
constant float kMost = 0.01;
constant int kOwnTaps = 8, kOverTaps = 6;  // at the most: a tap for each two pixels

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
static half4 moved(float4 at, float4 prev, constant MotionBlurParams& p) {
  float2 v = 0.0;
  if (prev.w > 1e-6) v = (at.xy - prev.xy / prev.w) * float2(0.5, -0.5) * p.size * p.shutter;
  const float len = length(v), most = kMost * p.size.x;
  return half4(half2(len > most ? v * (most / len) : v), half(metres(at.z, p)), 0.0);
}

static float4 clip(float2 uv, depth2d<float> depth) {
  constexpr sampler exact(filter::nearest, address::clamp_to_edge);
  return float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth.sample(exact, uv), 1.0);
}

fragment half4 blur_move_fs(BlurOut in [[stage_in]], depth2d<float> depth [[texture(0)]],
                            constant MotionBlurParams& p [[buffer(0)]]) {
  const float4 at = clip(in.uv, depth);
  return moved(at, p.m * at, p);
}

struct BoxOut { float4 pos [[position]]; float2 uv; uint box [[flat]]; };

// The movers' boxes, the first last: where two meet it is the first's.
vertex BoxOut blur_box_vs(uint vid [[vertex_id]], uint i [[instance_id]], constant MotionBlurParams& p [[buffer(0)]],
                          constant BlurMover* movers [[buffer(1)]]) {
  BoxOut o;
  o.box = uint(p.movers) - 1 - i;
  const float4 r = movers[o.box].rect;
  o.pos = float4(vid & 1 ? r.z : r.x, vid & 2 ? r.w : r.y, 0.0, 1.0);
  o.uv = o.pos.xy * float2(0.5, -0.5) + 0.5;
  return o;
}

fragment half4 blur_box_fs(BoxOut in [[stage_in]], depth2d<float> depth [[texture(0)]],
                           constant MotionBlurParams& p [[buffer(0)]], constant BlurMover* movers [[buffer(1)]]) {
  const float4 at = clip(in.uv, depth);
  constant BlurMover& b = movers[in.box];
  const float4 q = b.box * at;
  if (any(abs(q.xyz) > abs(q.w))) discard_fragment();
  if (b.still != 0.0) return half4(0.0, 0.0, half(metres(at.z, p)), 0.0);
  return moved(at, b.m * at, p);
}

kernel void blur_tile_cs(uint2 g [[thread_position_in_grid]], texture2d<half> move [[texture(0)]],
                         texture2d<half, access::write> out [[texture(1)]], constant MotionBlurParams& p [[buffer(0)]]) {
  const uint n = uint(p.tile) / 2;
  const uint2 end = uint2(move.get_width(), move.get_height()) - 1, from = g * n;
  half2 v = 0.0, lo = HALF_MAX, hi = -HALF_MAX;
  half nearest = HALF_MAX;
  for (uint y = 0; y < n; y++)
    for (uint x = y & 1; x < n; x += 2) {  // every other pixel, the odd rows a step to the side
      const half3 at = move.read(min(from + uint2(x, y), end)).xyz;
      const half2 o = at.xy;
      if (dot(o, o) > dot(v, v)) v = o;
      lo = min(lo, o);
      hi = max(hi, o);
      nearest = min(nearest, at.z);
    }
  out.write(half4(v, length(hi - lo), nearest), g);
}

kernel void blur_near_cs(uint2 g [[thread_position_in_grid]], texture2d<half> tiles [[texture(0)]],
                         texture2d<half, access::write> out [[texture(1)]]) {
  const int2 tile = int2(g), last = int2(tiles.get_width(), tiles.get_height()) - 1;
  half4 t[9];
  half2 far = 0.0;
  half nearest = HALF_MAX;
  for (int i = 0; i < 9; i++) {
    t[i] = tiles.read(uint2(clamp(tile + int2(i % 3, i / 3) - 1, int2(0), last)));
    nearest = min(nearest, t[i].w);
    if (dot(t[i].xy, t[i].xy) > dot(far, far)) far = t[i].xy;
  }
  half varies = 0.0;
  for (int i = 0; i < 9; i++) varies = max(varies, length(t[i].xy - far) + t[i].z);
  out.write(half4(far, varies, nearest), g);
}

struct TileOut { float4 pos [[position]]; float4 near [[flat]]; };

// A square for each tile.
vertex TileOut blur_tile_vs(uint vid [[vertex_id]], uint i [[instance_id]], texture2d<float> near [[texture(0)]],
                            constant MotionBlurParams& p [[buffer(0)]]) {
  const uint2 tile = uint2(i % near.get_width(), i / near.get_width());
  TileOut o;
  o.near = near.read(tile);
  const float2 at = min((float2(tile) + float2(vid & 1, vid >> 1)) * p.tile / p.size, 1.0);
  o.pos = float4(at.x * 2.0 - 1.0, 1.0 - at.y * 2.0, 0.0, 1.0);
  return o;
}

// The scene along one motion, nothing left out.
static half3 along(texture2d<half> scene, float2 uv, float2 v, float turn, half3 c, constant MotionBlurParams& p) {
  constexpr sampler smooth(filter::linear, address::clamp_to_edge);
  const float own = length(v);
  if (own < 0.75) return c;
  const int taps = clamp(int(own * 0.5) + 2, 3, kOwnTaps);
  const float2 step = v / (float(taps) * p.size), from = uv + step * (turn - 0.5 * float(taps));
  for (int i = 0; i < taps; i++) c += scene.sample(smooth, from + step * float(i)).rgb;
  return c / half(taps + 1);
}

fragment half4 blur_fs(TileOut in [[stage_in]], texture2d<half> scene [[texture(0)]],
                        texture2d<float> move [[texture(1)]], depth2d<float> depth [[texture(2)]],
                        constant MotionBlurParams& p [[buffer(0)]]) {
  constexpr sampler smooth(filter::linear, address::clamp_to_edge);
  constexpr sampler exact(filter::nearest, address::clamp_to_edge);
  const float2 uv = in.pos.xy / p.size, far = in.near.xy;
  const half4 here = scene.read(uint2(in.pos.xy));
  if (length_squared(far) < 0.75 * 0.75) return here;
  const float turn = grain(in.pos.xy);
  if (in.near.z < 1.0) return half4(along(scene, uv, move.sample(smooth, uv).xy, turn, here.rgb, p), here.a);
  // Its own motion: of the four around it, the one as far away as it is.
  const float z = metres(depth.sample(exact, uv), p);
  const int2 last = int2(move.get_width(), move.get_height()) - 1, from = int2(floor(in.pos.xy * 0.5 - 0.5));
  float3 self = 0.0;
  float least = INFINITY;
  for (int i = 0; i < 4; i++) {
    const float3 o = move.read(uint2(clamp(from + int2(i & 1, i >> 1), int2(0), last))).xyz;
    if (abs(o.z - z) < least) {
      least = abs(o.z - z);
      self = o;
    }
  }
  const float2 v = self.xy;
  if (in.near.w > 0.95 * z) return half4(along(scene, uv, v, turn, here.rgb, p), here.a);
  const float own = length(v), reach = length(far);
  half3 c = here.rgb;
  // Along its own motion; not what is in front of it and moves less.
  if (own >= 0.75) {
    const int taps = clamp(int(own * 0.5) + 2, 3, kOwnTaps);
    float n = 1.0;
    for (int i = 0; i < taps; i++) {
      const float t = (float(i) + turn) / float(taps) - 0.5;
      const float2 at = uv + v * t / p.size;
      if (any(at < 0.0) || any(at > 1.0)) continue;
      const float3 there = move.sample(exact, at).xyz;
      const float behind = saturate(2.0 - (z - there.z) / (0.05 * z));
      const float w = max(behind, saturate(length(there.xy) - abs(t) * own + 0.5));
      c += scene.sample(smooth, at).rgb * half(w);
      n += w;
    }
    c /= half(n);
  }
  // What is nearer and passes over it, as much of the time as it does.
  if (length(far - v) >= 0.75) {
    const int taps = clamp(int(reach * 0.5) + 2, 3, kOverTaps);
    half3 over = 0.0;
    float share = 0.0;
    for (int i = 0; i < taps; i++) {
      const float t = (float(i) + turn) / float(taps) - 0.5;
      const float2 at = uv + far * t / p.size;
      if (any(at < 0.0) || any(at > 1.0)) continue;
      const float3 there = move.sample(exact, at).xyz;
      const float front = saturate((z - there.z) / (0.05 * z) - 1.0);
      const float w = front * saturate(length(there.xy) - abs(t) * reach + 0.5);
      over += scene.sample(smooth, at).rgb * half(w);
      share += w;
    }
    c = (over + c * half(float(taps) - share)) / half(taps);
  }
  return half4(c, here.a);
}
)";

}  // namespace recomp::gfx
