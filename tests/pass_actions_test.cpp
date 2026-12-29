// The proof behind RECOMP_SKIP_COVERED_LOAD (gfx/pass_actions.h): the
// position a vertex shader computes, followed from its bytecode
// (hlsl::PositionCode), and whether a draw's triangles write every pixel;
// and the switches. Portable, no GPU.

#include <cstdint>
#include <cstdio>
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

enum Reg : uint32_t { R = 0, V = 1, C = 2, O = 6 };
enum Op : uint32_t { MOV = 1, ADD = 2, MAD = 4, MUL = 5, RCP = 6, DP4 = 9, DEF = 81 };
uint32_t TypeBits(uint32_t t) { return ((t & 7) << 28) | ((t & 0x18) << 8); }
uint32_t Dst(uint32_t t, uint32_t n, uint32_t mask = 0xF) { return 0x80000000u | n | TypeBits(t) | mask << 16; }
uint32_t Src(uint32_t t, uint32_t n, uint32_t swz = 0xE4) { return 0x80000000u | n | TypeBits(t) | swz << 16; }
struct Asm {
  std::vector<uint32_t> t{0xFFFE0300u};
  Asm() {
    I(31, {0x80000000u, Dst(V, 0)});
    I(31, {0x80000000u, Dst(O, 0)});
  }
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

  if (g_failed) return 1;
  std::printf("ok\n");
  return 0;
}
