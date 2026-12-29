#pragma once
// Render passes that load or store less, the pixels the same (Metal
// backend), each off unless its switch is 1:
//   RECOMP_SKIP_COVERED_LOAD: a pass whose first draw is proven to write
//     every pixel of its colour targets does not load them. Proven on the
//     CPU: the draw's vertices are read, its vertex shader's position
//     computed (hlsl::PositionCode) and its one or two triangles checked
//     against every pixel centre. What cannot be proven is loaded.
//   RECOMP_SKIP_CLEARED_STORE: a pass does not store its depth or stencil
//     where the next pass on that buffer clears it whole. Known only while
//     both are in the recorded batch and nothing has sampled the buffer in
//     between: otherwise it is stored, as the scene's always is.

//   RECOMP_AVERAGE_IN_TILE: a pass that only averages the 2 x 2 texels of
//     the R32F target drawn just before into a part of an R16F one half its
//     size (a shadow map into its place in an atlas) becomes a tile function
//     at the end of that target's own pass, which has the texels at hand:
//     the pass, and the target's way out to memory and back, are saved. With
//     RECOMP_SKIP_COVERED_LOAD the target is then not stored either where a
//     later pass in the recorded batch writes it whole, nothing having read
//     it. Proven like the covered loads, from both shaders' bytecode
//     (hlsl::TexelAverage) and the draw's vertices and constants. Needs an
//     Apple GPU of family 4 or later (tile functions).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "runtime/gfx/device.h"
#include "runtime/hlsl/hlsl.h"

namespace recomp::gfx {

struct PassActionOptions {
  bool skip_covered_load = false;
  bool skip_cleared_store = false;
  bool average_in_tile = false;
};

inline PassActionOptions ParsePassActionOptions(const char* covered_load, const char* cleared_store,
                                                const char* average = nullptr) {
  auto on = [](const char* v) { return v && v[0] == '1' && !v[1]; };
  PassActionOptions o;
  o.skip_covered_load = on(covered_load);
  o.skip_cleared_store = on(cleared_store);
  o.average_in_tile = on(average);
  return o;
}

inline PassActionOptions PassActionOptionsFromEnv() {
  return ParsePassActionOptions(std::getenv("RECOMP_SKIP_COVERED_LOAD"), std::getenv("RECOMP_SKIP_CLEARED_STORE"),
                                std::getenv("RECOMP_AVERAGE_IN_TILE"));
}

// A number the GPU's float arithmetic is exact on, whatever order or fusing
// its compiler picks: a multiple of 2^-20 no larger than 4 (four such terms
// add up within a float's 24 bits).
inline bool ExactOnGpu(double v) {
  const double s = v * 1048576.0;
  return std::fabs(v) <= 4.0 && s == std::floor(s);
}

using Vec4d = std::array<double, 4>;

// The position `code` computes from the vertex's inputs and the float
// registers; false unless every number on the way is exact (ExactOnGpu).
inline bool ExactPosition(const hlsl::PositionCode& code, const Vec4d* inputs, const float (*c)[4], Vec4d* out) {
  using P = hlsl::PositionCode;
  std::array<Vec4d, 256> reg;  // (each lane read has been written: PositionCode's)
  for (const P::Op& o : code.ops) {
    Vec4d a[3]{};
    for (int k = 0; k < (o.op == P::kMov ? 1 : o.op == P::kMad ? 3 : 2); k++) {
      const P::Src& s = o.src[k];
      const uint32_t read = o.op == P::kDp3 ? 7u : o.op == P::kDp4 ? 0xFu : o.mask;
      if (s.kind == P::kConst && !c) return false;
      for (int l = 0; l < 4; l++) {
        if (!(read & (1u << l))) continue;
        const size_t from = (s.swizzle >> (l * 2)) & 3;
        const double v = s.kind == P::kTemp    ? reg[s.num][from]
                         : s.kind == P::kInput ? inputs[s.num][from]
                         : s.kind == P::kConst ? double(c[s.num][from])
                                               : double(code.literals[s.num][from]);
        if (!ExactOnGpu(v)) return false;
        a[k][size_t(l)] = s.negate ? -v : v;
      }
    }
    Vec4d r{};
    if (o.op == P::kDp3 || o.op == P::kDp4) {
      double sum = 0;
      for (size_t l = 0; l < (o.op == P::kDp3 ? 3u : 4u); l++) {
        const double t = a[0][l] * a[1][l];
        if (!ExactOnGpu(t)) return false;
        sum += t;
      }
      r.fill(sum);
    } else {
      for (size_t l = 0; l < 4; l++) {
        if (!(o.mask & (1u << l))) continue;
        const double t = a[0][l] * a[1][l];
        switch (o.op) {
          case P::kMov: r[l] = a[0][l]; break;
          case P::kAdd: r[l] = a[0][l] + a[1][l]; break;
          case P::kSub: r[l] = a[0][l] - a[1][l]; break;
          case P::kMul: r[l] = t; break;
          default:
            if (!ExactOnGpu(t)) return false;
            r[l] = t + a[2][l];
            break;
        }
      }
    }
    Vec4d& d = reg[o.dst];
    for (size_t l = 0; l < 4; l++) {
      if (!(o.mask & (1u << l))) continue;
      if (!ExactOnGpu(r[l])) return false;
      d[l] = r[l];
    }
  }
  *out = reg[hlsl::PositionCode::kPositionDst];
  return true;
}

// Whether one or two triangles (`count`, their corners' D3D9 clip-space
// positions, w 1) drawn with a viewport of w x h at 0, 0 write every pixel
// of it. `cull` is D3DRS_CULLMODE.
//
// The viewport puts D3D9's pixel centres on integers, so the usual full
// quad from -1 to 1 has the first column's and row's centres on its very
// edge: written by the rule that a left or top edge is inside, which holds
// where the edge's position is exact, as it is for a viewport whose sizes
// are powers of two. Anything else must be inside by 1/16 pixel, far more
// than a rasterizer's rounding.
inline bool CoversViewport(const Vec4d (*tri)[3], uint32_t count, uint32_t w, uint32_t h, uint32_t cull) {
  if (count < 1 || count > 2 || !w || !h || w > 16384 || h > 16384) return false;
  struct Point {
    double x, y;
    bool operator==(const Point&) const = default;
  };
  Point p[2][3];
  const bool exact = !(w & (w - 1)) && !(h & (h - 1));
  for (uint32_t t = 0; t < count; t++) {
    for (int k = 0; k < 3; k++) {
      const Vec4d& v = tri[t][k];
      if (v[3] != 1.0 || !(v[2] >= 0.0 && v[2] <= 1.0)) return false;  // (a clipped corner cuts the triangle)
      // In pixels, y down, centres on halves (the prelude's r_position).
      p[t][k] = {(v[0] + 1.0) * w * 0.5 + 0.5, (1.0 - v[1]) * h * 0.5 + 0.5};
    }
    const Point &a = p[t][0], &b = p[t][1], &c = p[t][2];
    const double area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);  // > 0: clockwise as seen
    if (area == 0 || (cull == 2 && area > 0) || (cull == 3 && area < 0)) return false;
  }
  // Every pixel centre on the side of the edge a-b that `in` is on.
  auto inside = [&](const Point& a, const Point& b, const Point& in) {
    double nx = a.y - b.y, ny = b.x - a.x;
    const double len = std::hypot(nx, ny);
    if (len == 0) return false;
    if (nx * (in.x - a.x) + ny * (in.y - a.y) < 0) nx = -nx, ny = -ny;
    for (int k = 0; k < 4; k++) {
      const double x = k & 1 ? w - 0.5 : 0.5, y = k & 2 ? h - 0.5 : 0.5;
      const double d = nx * (x - a.x) + ny * (y - a.y);
      const bool top_left = (ny == 0 && nx > 0) || (nx == 0 && ny > 0);
      if (d < len / 16 && !(d == 0 && exact && top_left)) return false;
    }
    return true;
  };
  if (count == 1) {
    for (int k = 0; k < 3; k++)
      if (!inside(p[0][k], p[0][(k + 1) % 3], p[0][(k + 2) % 3])) return false;
    return true;
  }
  // Two: with one edge in common and on its two sides. Then a centre inside
  // the four other edges is in the triangle on its side of the common one.
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      const Point &a = p[0][i], &b = p[0][(i + 1) % 3], &c = p[0][(i + 2) % 3];
      const Point &e = p[1][j], &f = p[1][(j + 1) % 3], &g = p[1][(j + 2) % 3];
      if (!((a == e && b == f) || (a == f && b == e))) continue;
      const double sc = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
      const double sg = (b.x - a.x) * (g.y - a.y) - (b.y - a.y) * (g.x - a.x);
      if (sc * sg >= 0) return false;
      return inside(b, c, a) && inside(c, a, b) && inside(f, g, e) && inside(g, e, f);
    }
  return false;
}

// The one or two triangles of a draw, as its vertices are now: their corners'
// positions and inputs (those the position is made of, and of `also`, a mask
// of input slots).
struct Corners {
  uint32_t triangles = 0;
  Vec4d pos[2][3];
  Vec4d in[2][3][16];
};

// Only positions of floats, and what ExactPosition takes; else false.
inline bool ReadCorners(const ShaderDraw& d, const hlsl::PositionCode& code, size_t inputs, uint32_t also, Corners* c) {
  if (d.prim < 4 || d.prim > 6 || d.primitives < 1 || d.primitives > 2 || inputs > 16) return false;
  if (d.instanced) return false;
  uint32_t used = also;
  for (const auto& o : code.ops)
    for (const auto& s : o.src)
      if (s.kind == hlsl::PositionCode::kInput) used |= 1u << s.num;
  c->triangles = d.primitives;
  for (uint32_t t = 0; t < d.primitives; t++) {
    const uint32_t odd = t & 1;
    const uint32_t of[3][3] = {{t * 3, t * 3 + 1, t * 3 + 2}, {t + odd, t + 1 - odd, t + 2}, {0, t + 1, t + 2}};
    for (int k = 0; k < 3; k++) {
      const uint32_t i = of[d.prim - 4][k];
      int64_t v = i;
      if (d.indices) {
        uint32_t at = 0;
        if (d.index_size != 2 && d.index_size != 4) return false;
        std::memcpy(&at, static_cast<const uint8_t*>(d.indices) + size_t(i) * d.index_size, d.index_size);
        v = at;
      }
      v += d.base_vertex;
      if (v < 0) return false;
      Vec4d(&in)[16] = c->in[t][k];
      for (size_t n = 0; n < inputs; n++) {
        if (!(used & (1u << n))) continue;
        in[n] = {0, 0, 0, 1};  // (D3D9's for what the declaration lacks)
        if (n >= d.input_count) continue;
        const VertexInput& e = d.inputs[n];
        if (e.type >= 17 || e.stream >= 16 || !d.streams[e.stream].data) continue;
        if (e.type > 3) return false;  // FLOAT1 to FLOAT4
        const VertexStream& s = d.streams[e.stream];
        float f[4];
        const size_t bytes = (e.type + 1) * sizeof(float), at = size_t(v) * s.stride + e.offset;
        if (at + bytes > s.size) return false;
        std::memcpy(f, s.data + at, bytes);
        for (size_t l = 0; l <= e.type; l++) in[n][l] = f[l];
      }
      if (!ExactPosition(code, in, d.vs_float, &c->pos[t][k])) return false;
    }
  }
  return true;
}

// Whether the triangles of draw `d` write every pixel of a w x h viewport at
// 0, 0, from its vertices as they are now (ReadCorners, CoversViewport).
inline bool DrawCovers(const ShaderDraw& d, const hlsl::PositionCode& code, size_t inputs, uint32_t w, uint32_t h,
                       uint32_t cull) {
  Corners c;
  return ReadCorners(d, code, inputs, 0, &c) && CoversViewport(c.pos, c.triangles, w, h, cull);
}

// Where such an average goes: the pixel of the target that texels 0, 0 to
// 1, 1 make, and the four in the order they are added (x + 2 y each).
struct TileAverage {
  uint32_t x = 0, y = 0;
  uint8_t order[4] = {};
};

// Whether draw `d`, of pixel shader `a` and a vertex shader (`code`, its
// position; `moved`, its varyings' lanes that are inputs') into a w x h
// viewport at 0, 0, writes a square of size / 2 pixels, each the average of
// "its" 2 x 2 texels of a size x size texture sampled at the nearest one,
// and nothing else. All sizes powers of two and every number exact
// (ExactOnGpu), as the coordinates may be a texel's very edge: Direct3D 9
// has pixels' centres, not texels', on integers.
inline bool AveragesInto(const ShaderDraw& d, const hlsl::PositionCode& code,
                         const std::vector<hlsl::MovedLane>& moved, size_t inputs, const hlsl::TexelAverage& a,
                         uint32_t size, uint32_t w, uint32_t h, uint32_t cull, TileAverage* out) {
  auto pow2 = [](uint32_t v) { return v && v <= 16384 && !(v & (v - 1)); };
  const uint32_t half = size / 2;
  if (!pow2(size) || !pow2(w) || !pow2(h) || half < 1 || half > w || half > h) return false;
  // The varying's two lanes, moved from the vertex.
  const hlsl::MovedLane* uv[2] = {};
  for (const hlsl::MovedLane& m : moved) {
    if (!(m.varying == a.varying) || m.input >= inputs || m.input >= 16) continue;
    if (m.lane == a.u) uv[0] = &m;
    if (m.lane == a.v) uv[1] = &m;
  }
  if (!uv[0] || !uv[1]) return false;
  Corners c;
  if (!ReadCorners(d, code, inputs, 1u << uv[0]->input | 1u << uv[1]->input, &c)) return false;
  // The square, in the pixels' own integers, y down.
  double lo[2] = {1e9, 1e9}, hi[2] = {-1e9, -1e9};
  auto pixel = [&](const Vec4d& p, int k) { return k ? (1.0 - p[1]) * h * 0.5 : (p[0] + 1.0) * w * 0.5; };
  for (uint32_t t = 0; t < c.triangles; t++)
    for (const Vec4d& p : c.pos[t])
      for (int k = 0; k < 2; k++) {
        lo[k] = std::min(lo[k], pixel(p, k));
        hi[k] = std::max(hi[k], pixel(p, k));
      }
  for (int k = 0; k < 2; k++)
    if (hi[k] - lo[k] != half || lo[k] != std::floor(lo[k]) || lo[k] < 0 || hi[k] > (k ? h : w)) return false;
  // Its corners', and two texels further with each pixel: `at` those of its
  // first pixel.
  double at[2] = {};
  Vec4d local[2][3];
  for (uint32_t t = 0; t < c.triangles; t++)
    for (int i = 0; i < 3; i++) {
      for (int k = 0; k < 2; k++) {
        const double p = pixel(c.pos[t][i], k), v = c.in[t][i][uv[k]->input][uv[k]->input_lane];
        if ((p != lo[k] && p != hi[k]) || !ExactOnGpu(v)) return false;
        const double first = v * size - 2.0 * (p - lo[k]);
        if ((t || i) && first != at[k]) return false;
        at[k] = first;
      }
      local[t][i] = c.pos[t][i];
      local[t][i][0] = (pixel(c.pos[t][i], 0) - lo[0]) / half * 2.0 - 1.0;
      local[t][i][1] = 1.0 - (pixel(c.pos[t][i], 1) - lo[1]) / half * 2.0;
    }
  if (!CoversViewport(local, c.triangles, half, half, cull)) return false;
  // The four texels the first pixel reads.
  uint32_t seen = 0;
  for (int i = 0; i < 4; i++) {
    uint32_t xy = 0;
    for (int k = 0; k < 2; k++) {
      const hlsl::TexelAverage::Offset& o = k ? a.tap[i].v : a.tap[i].u;
      if (o.reg >= 0 && !d.ps_float) return false;
      const double off = double(o.k) * (o.reg >= 0 ? double(d.ps_float[o.reg][o.lane]) : 1.0);
      const double texel = std::floor(at[k] + off * size);
      if (!ExactOnGpu(off) || (texel != 0.0 && texel != 1.0)) return false;
      xy |= uint32_t(texel) << k;
    }
    out->order[i] = uint8_t(xy);
    seen |= 1u << xy;
  }
  out->x = uint32_t(lo[0]);
  out->y = uint32_t(lo[1]);
  return seen == 0xF;
}

}  // namespace recomp::gfx
