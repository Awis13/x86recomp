// The proof behind RECOMP_SKIP_COVERED_LOAD (gfx/pass_actions.h): the
// position a vertex shader computes, followed from its bytecode
// (hlsl::PositionCode), and whether a draw's triangles write every pixel;
// that behind RECOMP_AVERAGE_IN_TILE: a pixel shader that averages four
// texels (hlsl::TexelAverage), and whether a draw of it halves a texture
// into a place of its target; and the switches. Portable, no GPU.

#include <cstdint>
#include <cstdio>
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

#include "runtime/gfx/pass_actions.h"

namespace {

using namespace recomp;
using namespace recomp::gfx;

int g_failed = 0;
void Check(const char* what, bool got, bool want) {
  if (got == want) return;
  std::printf("FAIL %s: %d, want %d\n", what, int(got), int(want));
  g_failed++;
}

enum Reg : uint32_t { R = 0, V = 1, C = 2, O = 6, OC = 8, S = 10 };
enum Op : uint32_t { MOV = 1, ADD = 2, MAD = 4, MUL = 5, RCP = 6, DP4 = 9, KILL = 65, TEX = 66, DEF = 81 };
uint32_t TypeBits(uint32_t t) { return ((t & 7) << 28) | ((t & 0x18) << 8); }
uint32_t Dst(uint32_t t, uint32_t n, uint32_t mask = 0xF) { return 0x80000000u | n | TypeBits(t) | mask << 16; }
uint32_t Src(uint32_t t, uint32_t n, uint32_t swz = 0xE4) { return 0x80000000u | n | TypeBits(t) | swz << 16; }
struct Asm {
  std::vector<uint32_t> t{0xFFFE0300u};
  Asm() {
    I(31, {0x80000000u, Dst(V, 0)});
    I(31, {0x80000000u, Dst(O, 0)});
  }
  struct Pixel {};
  explicit Asm(Pixel) : t{0xFFFF0300u} {}
  void I(uint32_t op, std::initializer_list<uint32_t> p) {
    t.push_back(op | uint32_t(p.size()) << 24);
    t.insert(t.end(), p);
  }
  hlsl::Program End() {
    t.push_back(0xFFFF);
    hlsl::Program p;
    std::string err;
    if (!hlsl::TranslateBytecode(t.data(), t.size(), &p, &err)) {
      std::printf("FAIL translate: %s\n", err.c_str());
      g_failed++;
    }
    return p;
  }
};

struct Vtx {
  float x, y, z;
};
bool Covers(const hlsl::Program& vs, std::vector<Vtx> v, uint32_t prim, uint32_t w, uint32_t h, uint32_t cull = 1,
            const float (*c)[4] = nullptr, const uint16_t* idx = nullptr, uint32_t count = 0) {
  if (!vs.position_code) return false;
  VertexInput in{0, 0, 2};
  ShaderDraw d;
  d.prim = prim;
  d.primitives = count ? count : prim == 4 ? uint32_t(v.size() / 3) : uint32_t(v.size() - 2);
  d.inputs = &in;
  d.input_count = 1;
  d.streams[0].data = reinterpret_cast<const uint8_t*>(v.data());
  d.streams[0].size = uint32_t(v.size() * sizeof(Vtx));
  d.streams[0].stride = sizeof(Vtx);
  d.indices = idx;
  d.vs_float = c;
  return DrawCovers(d, *vs.position_code, vs.inputs.size(), w, h, cull);
}

// How the shader below is spoilt, one thing at a time.
enum Spoil {
  kNone, kThirdOfSum, kTapTwice, kGreen, kKill, kSaturate, kSampleScaled, kFlow, kOneIsTwo, kSecondTexture, kProjected,
};
// 0.25 * (the four texels of s2 at v3 + (+-0.5, +-0.5) * c7), the texels
// added in the order --, +-, -+, ++, each through a register of its own.
hlsl::Program AverageShader(Spoil spoil = kNone) {
  Asm a{Asm::Pixel{}};
  a.I(31, {0x80000005u, Dst(V, 3, 3)});
  a.I(31, {0x80000000u | 2u << 27, Dst(S, 2)});
  a.I(31, {0x80000000u | 2u << 27, Dst(S, 4)});
  a.I(DEF, {Dst(C, 1), 0x3F000000u, 0xBF000000u, 0x3F800000u, 0x3E800000u});  // 0.5, -0.5, 1, 0.25
  if (spoil == kFlow) a.I(40, {Src(14, 0)}), a.I(43, {});  // (if b0, endif)
  const uint32_t swz[4] = {0x55, 0x54, 0x51, 0x50};  // c1's yy, xy, yx, xx
  for (uint32_t i = 0; i < 4; i++) {
    a.I(MAD, {Dst(R, 1, 3), Src(C, 7), Src(C, 1, swz[spoil == kTapTwice && i == 3 ? 2 : i]), Src(V, 3)});
    a.I(TEX | (spoil == kProjected && i == 1 ? 1u << 16 : 0), {Dst(R, 1), Src(R, 1), Src(S, spoil == kSecondTexture && i == 2 ? 4 : 2)});
    if (spoil == kSampleScaled && i == 0) a.I(MUL, {Dst(R, 1), Src(R, 1), Src(C, 1, 0x00)});
    a.I(MOV, {Dst(R, 5, 1u << i), Src(R, 1, spoil == kGreen ? 0x55 : 0x00)});
  }
  if (spoil == kKill) a.I(KILL, {Dst(R, 5)});
  a.I(DP4, {Dst(R, 0, 2), Src(R, 5), Src(C, 1, spoil == kOneIsTwo ? 0xEA : 0xAA)});
  a.I(MUL, {Dst(OC, 0) | (spoil == kSaturate ? 1u << 20 : 0), Src(R, 0, 0x55), Src(C, 1, spoil == kThirdOfSum ? 0x00 : 0xFF)});
  return a.End();
}

// A draw of `ps` from a 1024 x 1024 texture (`size`) into a 4096 x 512
// target, by default as Direct3D 9 needs it for the fifth eighth: a list of
// two triangles, the texture's coordinates half a texel further.
struct Halving {
  float x0 = 0, y0 = 1, x1 = 0.25f, y1 = -1, u0 = 0.5f / 1024, v0 = 0.5f / 1024, u1 = 1 + 0.5f / 1024, v1 = 1 + 0.5f / 1024;
  float step[2] = {1.0f / 1024, 1.0f / 1024};
  uint32_t size = 1024, w = 4096, h = 512, cull = 1, triangles = 2;
};
bool Averages(const hlsl::Program& ps, const std::function<void(Halving&)>& change, TileAverage* out) {
  if (!ps.texel_average) return false;
  Asm v;
  v.I(31, {0x80000005u, Dst(V, 1)});
  v.I(31, {0x80000005u, Dst(O, 1)});
  v.I(MOV, {Dst(O, 0), Src(V, 0)});
  v.I(MOV, {Dst(R, 2), Src(V, 1)});
  v.I(MOV, {Dst(O, 1, 3), Src(R, 2)});
  const hlsl::Program vs = v.End();
  if (!vs.position_code) return false;
  Halving q;
  if (change) change(q);
  const float at[4][5] = {{q.x0, q.y0, 0, q.u0, q.v0}, {q.x1, q.y0, 0, q.u1, q.v0},
                          {q.x0, q.y1, 0, q.u0, q.v1}, {q.x1, q.y1, 0, q.u1, q.v1}};
  const uint16_t idx[] = {0, 1, 2, 2, 1, 3};
  float c[8][4] = {};
  c[7][0] = q.step[0], c[7][1] = q.step[1];
  const VertexInput in[2] = {{0, 0, 2}, {0, 12, 1}};
  ShaderDraw d;
  d.prim = 4;
  d.primitives = q.triangles;
  d.inputs = in;
  d.input_count = 2;
  d.streams[0].data = reinterpret_cast<const uint8_t*>(at);
  d.streams[0].size = sizeof at;
  d.streams[0].stride = sizeof at[0];
  d.indices = idx;
  d.ps_float = c;
  return AveragesInto(d, *vs.position_code, vs.moved_lanes, vs.inputs.size(), *ps.texel_average, q.size, q.w, q.h, q.cull,
                      out);
}

std::vector<Vtx> Strip(float x0, float y0, float x1, float y1, float z = 0) {
  return {{x0, y0, z}, {x1, y0, z}, {x0, y1, z}, {x1, y1, z}};
}

}  // namespace

int main() {
  Check("load off by default", ParsePassActionOptions(nullptr, nullptr).skip_covered_load, false);
  Check("store off by default", ParsePassActionOptions(nullptr, nullptr).skip_cleared_store, false);
  Check("load on alone", ParsePassActionOptions("1", "0").skip_covered_load, true);
  Check("load on alone (store)", ParsePassActionOptions("1", "0").skip_cleared_store, false);
  Check("store on alone", ParsePassActionOptions("", "1").skip_cleared_store, true);
  Check("only 1", ParsePassActionOptions("10", "2").skip_covered_load, false);

  Asm pass;
  pass.I(MOV, {Dst(O, 0), Src(V, 0)});
  const hlsl::Program p = pass.End();
  Check("a moved position is followed", p.position_code != nullptr, true);

  Check("the full quad", Covers(p, Strip(-1, 1, 1, -1), 5, 4096, 4096), true);
  Check("upside down", Covers(p, Strip(-1, -1, 1, 1), 5, 4096, 4096), true);
  Check("the full quad, sizes not powers of two", Covers(p, Strip(-1, 1, 1, -1), 5, 1286, 804), false);
  Check("a larger quad there", Covers(p, Strip(-1.25f, 1.25f, 1.25f, -1.25f), 5, 1286, 804), true);
  Check("a quarter", Covers(p, Strip(-1, 1, 0, -1), 5, 8192, 2048), false);
  Check("a column short", Covers(p, Strip(-1, 1, 1 - 2.0f / 512, -1), 5, 512, 512), false);
  Check("a column late", Covers(p, Strip(-1 + 2.0f / 512, 1, 1, -1), 5, 512, 512), false);
  Check("a row short", Covers(p, Strip(-1, 1, 1, -1 + 2.0f / 512), 5, 512, 512), false);
  Check("1/256 pixel late", Covers(p, Strip(-1 + 1.0f / 65536, 1, 1, -1), 5, 512, 512), false);
  Check("not a multiple of 2^-20", Covers(p, Strip(-1.0000001f, 1, 1, -1), 5, 512, 512), false);
  Check("behind the far plane", Covers(p, Strip(-1, 1, 1, -1, 1.5f), 5, 512, 512), false);
  Check("before the near plane", Covers(p, Strip(-1, 1, 1, -1, -0.5f), 5, 512, 512), false);
  Check("a quad culled (clockwise)", Covers(p, Strip(-1, 1, 1, -1), 5, 512, 512, 2), false);
  Check("the same, the others culled", Covers(p, Strip(-1, 1, 1, -1), 5, 512, 512, 3), true);
  Check("one large triangle", Covers(p, {{-1, 1, 0}, {3, 1, 0}, {-1, -3, 0}}, 4, 512, 512), true);
  Check("one half", Covers(p, {{-1, 1, 0}, {1, 1, 0}, {-1, -1, 0}}, 4, 512, 512), false);
  Check("a fan", Covers(p, {{-1, 1, 0}, {1, 1, 0}, {1, -1, 0}, {-1, -1, 0}}, 6, 512, 512), true);
  Check("a list", Covers(p, {{-1, 1, 0}, {1, 1, 0}, {-1, -1, 0}, {-1, -1, 0}, {1, 1, 0}, {1, -1, 0}}, 4, 512, 512), true);
  Check("the same half twice",
        Covers(p, {{-1, 1, 0}, {1, 1, 0}, {-1, -1, 0}, {-1, 1, 0}, {1, 1, 0}, {-1, -1, 0}}, 4, 512, 512), false);
  Check("halves with a gap",
        Covers(p, {{-1, 1, 0}, {1, 1, 0}, {-1, -1, 0}, {-0.5f, -1, 0}, {1, 1, 0}, {1, -1, 0}}, 4, 512, 512), false);
  const uint16_t idx[] = {0, 1, 2, 2, 1, 3}, bad[] = {0, 1, 2, 2, 1, 9};
  Check("indexed", Covers(p, Strip(-1, 1, 1, -1), 4, 512, 512, 1, nullptr, idx, 2), true);
  Check("an index past the buffer", Covers(p, Strip(-1, 1, 1, -1), 4, 512, 512, 1, nullptr, bad, 2), false);

  // Through a matrix, dp4 and mad; and what is not followed.
  const float id[8][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
  const float half[8][4] = {{0.5f, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
  const float persp[8][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 1, 1}};
  Asm dp;
  for (uint32_t k = 0; k < 4; k++) dp.I(DP4, {Dst(O, 0, 1u << k), Src(V, 0), Src(C, k)});
  const hlsl::Program pd = dp.End();
  Check("dp4 by the identity", Covers(pd, Strip(-1, 1, 1, -1), 5, 512, 512, 1, id), true);
  Check("dp4 to half the width", Covers(pd, Strip(-1, 1, 1, -1), 5, 512, 512, 1, half), false);
  Check("w not 1", Covers(pd, Strip(-1, 1, 1, -1, 0.5f), 5, 512, 512, 1, persp), false);
  Check("no registers", Covers(pd, Strip(-1, 1, 1, -1), 5, 512, 512), false);
  Asm mad;
  mad.I(MUL, {Dst(R, 0), Src(V, 0, 0x55), Src(C, 1)});
  mad.I(MAD, {Dst(R, 0), Src(V, 0, 0x00), Src(C, 0), Src(R, 0)});
  mad.I(MAD, {Dst(R, 0), Src(V, 0, 0xAA), Src(C, 2), Src(R, 0)});
  mad.I(ADD, {Dst(O, 0), Src(R, 0), Src(C, 3)});
  const hlsl::Program pm = mad.End();
  Check("rows by mad", Covers(pm, Strip(-1, 1, 1, -1), 5, 512, 512, 1, id), true);
  Asm def;
  def.I(DEF, {Dst(C, 0), 0x40000000u, 0xC0000000u, 0xBF800000u, 0x3F800000u});  // 2, -2, -1, 1
  def.I(MAD, {Dst(O, 0, 3), Src(V, 0), Src(C, 0), Src(C, 0, 0x5E)});            // xy * (2, -2) + (-1, 1)
  def.I(MOV, {Dst(O, 0, 4), Src(V, 0)});
  def.I(MOV, {Dst(O, 0, 8), Src(C, 0)});
  // (0x5E: x from z, y from w.)
  const hlsl::Program pf = def.End();
  Check("texture coordinates scaled by a def", Covers(pf, Strip(0, 0, 1, 1), 5, 512, 512), true);
  Check("and a part of them", Covers(pf, Strip(0, 0, 0.5f, 1), 5, 512, 512), false);
  Asm rcp;
  rcp.I(RCP, {Dst(R, 0), Src(V, 0, 0xFF)});
  rcp.I(MUL, {Dst(O, 0), Src(V, 0), Src(R, 0)});
  Check("a reciprocal is not followed", rcp.End().position_code != nullptr, false);
  Asm part;
  part.I(MOV, {Dst(O, 0, 7), Src(V, 0)});
  Check("w never written", part.End().position_code != nullptr, false);

  // ---- averages (RECOMP_AVERAGE_IN_TILE)
  Check("averages off by default", ParsePassActionOptions("1", "1").average_in_tile, false);
  Check("averages on alone", ParsePassActionOptions(nullptr, nullptr, "1").average_in_tile, true);
  const hlsl::Program av = AverageShader();
  Check("an average of four texels is known", av.texel_average != nullptr, true);
  if (!av.texel_average) return 1;
  Check("its sampler", av.texel_average->sampler == 2, true);
  Check("its varying", av.texel_average->varying == hlsl::Semantic{hlsl::kTexcoord, 0}, true);
  for (const auto& [spoil, what] : std::initializer_list<std::pair<Spoil, const char*>>{
           {kThirdOfSum, "half the sum"}, {kGreen, "another channel"}, {kKill, "a texkill"}, {kSaturate, "a saturated result"},
           {kSampleScaled, "a texel scaled"}, {kFlow, "a branch"}, {kOneIsTwo, "a sum weighted"},
           {kSecondTexture, "two textures"}, {kProjected, "a projected sample"}})
    Check(what, AverageShader(spoil).texel_average != nullptr, false);

  TileAverage to;
  auto takes = [&](const std::function<void(Halving&)>& change) { return Averages(av, change, &to); };
  Check("the fifth eighth", takes(nullptr), true);
  Check("at 2048, 0", to.x == 2048 && to.y == 0, true);
  Check("in the shader's order", to.order[0] == 0 && to.order[1] == 1 && to.order[2] == 2 && to.order[3] == 3, true);
  auto uv = [](Halving& q, float o) { q.u0 = q.v0 = o / 1024, q.u1 = q.v1 = 1 + o / 1024; };
  Check("at the texels' centres", takes([&](Halving& q) { uv(q, 1); }), true);
  Check("a texel off", takes([&](Halving& q) { uv(q, 0); }), false);
  Check("two texels off", takes([&](Halving& q) { uv(q, 2.5f); }), false);
  Check("steps the other way", takes([](Halving& q) { q.step[0] = -q.step[0]; }), true);
  Check("in the order they come then", to.order[0] == 1 && to.order[1] == 0 && to.order[2] == 3 && to.order[3] == 2, true);
  Check("no step (registers not set yet)", takes([](Halving& q) { q.step[0] = q.step[1] = 0; }), false);
  Check("steps for another size", takes([](Halving& q) { q.step[0] = q.step[1] = 3.0f / 1024; }), false);
  Check("half as high", takes([](Halving& q) { q.y0 = 0; }), false);
  Check("a square lower down", takes([](Halving& q) { q.h = 2048, q.y0 = 0.25f, q.y1 = -0.25f; }), true);
  Check("at 2048, 768", to.x == 2048 && to.y == 768, true);
  Check("a pixel further", takes([](Halving& q) { q.x0 += 2.0f / 4096, q.x1 += 2.0f / 4096; }) && to.x == 2049, true);
  Check("half a pixel further", takes([](Halving& q) { q.x0 += 1.0f / 4096, q.x1 += 1.0f / 4096; }), false);
  Check("a pixel wider", takes([](Halving& q) { q.x1 += 2.0f / 4096; }), false);
  Check("past the target's edge", takes([](Halving& q) { q.x0 = 0.9375f, q.x1 = 1.1875f; }), false);
  Check("mirrored", takes([](Halving& q) { std::swap(q.u0, q.u1); }), false);
  Check("turned", takes([](Halving& q) { std::swap(q.x0, q.x1), std::swap(q.u0, q.u1); }), true);
  Check("a part of the texture", takes([](Halving& q) { q.u1 = 0.5f + 0.5f / 1024; }), false);
  Check("sizes not powers of two", takes([](Halving& q) { q.size = 768; }), false);
  Check("one triangle", takes([](Halving& q) { q.triangles = 1; }), false);
  Check("culled", takes([](Halving& q) { q.cull = 2; }), false);
  const hlsl::Program twice = AverageShader(kTapTwice);
  Check("a texel twice", Averages(twice, nullptr, &to), false);

  if (g_failed) return 1;
  std::printf("ok\n");
  return 0;
}
