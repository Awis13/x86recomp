// Render passes that load or store less (gfx/pass_actions.h) through the
// Metal device itself, with a hidden window: the same frames drawn with
// RECOMP_SKIP_COVERED_LOAD and RECOMP_SKIP_CLEARED_STORE off, each on, and
// both on must read back the same pixels, and each scene says how many
// loads and stores are to be left out. The scenes: shadow cascades into an
// atlas, first draws that do not cover their target, depth and stencil
// read by a later pass, kept over a recorded batch's and a frame's end,
// cleared in part; then random passes over a few targets.
//
//   metal_pass_actions_test   (skipped, exit 77, without a Metal device or
//                              a window)

#include <SDL3/SDL.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "runtime/gfx/device.h"
#include "runtime/hlsl/hlsl.h"

namespace {

using namespace recomp;
using namespace recomp::gfx;

int g_failed = 0;

// ---- hand-assembled shaders (as tests/metal_depth_test.mm)
enum Reg : uint32_t { R = 0, V = 1, C = 2, O = 6, OC = 8, S = 10 };
enum Op : uint32_t { MOV = 1, MAD = 4, KILL = 65, TEX = 66 };
uint32_t TypeBits(uint32_t t) { return ((t & 7) << 28) | ((t & 0x18) << 8); }
uint32_t Dst(uint32_t t, uint32_t n, uint32_t mask = 0xF) { return 0x80000000u | n | TypeBits(t) | mask << 16; }
uint32_t Src(uint32_t t, uint32_t n, uint32_t swz = 0xE4) { return 0x80000000u | n | TypeBits(t) | swz << 16; }
struct Asm {
  std::vector<uint32_t> t;
  explicit Asm(bool pixel) { t.push_back(pixel ? 0xFFFF0300u : 0xFFFE0300u); }
  Asm& I(uint32_t op, std::initializer_list<uint32_t> p) {
    t.push_back(op | uint32_t(p.size()) << 24);
    t.insert(t.end(), p);
    return *this;
  }
  Asm& Dcl(uint32_t usage, uint32_t dst) { return I(31, {0x80000000u | usage, dst}); }
  ShaderId Make(Device& d) {
    t.push_back(0xFFFF);
    hlsl::Program p;
    std::string err;
    if (!hlsl::TranslateBytecode(t.data(), t.size(), &p, &err)) {
      std::printf("FAIL translate: %s\n", err.c_str());
      std::exit(1);
    }
    return d.CreateShader(p);
  }
};

struct Counts {
  double loads = 0, depth = 0, stencil = 0;
};

// A draw's render states.
struct State {
  uint32_t ztest = 0, zwrite = 0, zfunc = 4, blend = 0, mask = 0xF, scissor = 0, cull = 1;
  uint32_t alpha_test = 0, stencil = 0, sfunc = 8, sref = 0, spass = 1;
};

// The drawing side: a device, its shaders, and the pixels read back.
struct Rig {
  std::unique_ptr<Device> d;
  ShaderId vs = 0, flat = 0, two = 0, copy = 0, kill = 0;
  std::vector<std::vector<uint32_t>> images;

  explicit Rig(SDL_Window* win) : d(CreateMetalDevice(win)) {
    if (!d) return;
    d->EnablePerfStats();
    d->ResetSwapChain(64, 64, false);
    vs = Asm(false).Dcl(0, Dst(V, 0)).Dcl(5, Dst(V, 1)).Dcl(0, Dst(O, 0)).Dcl(5, Dst(O, 1))
             .I(MOV, {Dst(O, 0), Src(V, 0)}).I(MOV, {Dst(O, 1), Src(V, 1)}).Make(*d);
    flat = Asm(true).I(MOV, {Dst(OC, 0), Src(C, 0)}).Make(*d);
    two = Asm(true).I(MOV, {Dst(OC, 0), Src(C, 0)}).I(MOV, {Dst(OC, 1), Src(C, 1)}).Make(*d);
    // The texel times c1 plus c2.
    copy = Asm(true).Dcl(5, Dst(V, 0)).I(31, {0x80000000u | 2u << 27, Dst(S, 0)})
               .I(TEX, {Dst(R, 0), Src(V, 0), Src(S, 0)})
               .I(MAD, {Dst(OC, 0), Src(R, 0), Src(C, 1), Src(C, 2)}).Make(*d);
    // Cut out where u is below 1/2.
    kill = Asm(true).Dcl(5, Dst(V, 0)).I(MAD, {Dst(R, 0), Src(V, 0, 0), Src(C, 1), Src(C, 2)})
               .I(KILL, {Dst(R, 0)}).I(MOV, {Dst(OC, 0), Src(C, 0)}).Make(*d);
  }

  void Bind(TextureId t, DepthId z, uint32_t w, uint32_t h) {
    d->SetRenderTarget(t, z);
    d->SetViewport({0, 0, w, h, 0.0f, 1.0f});
  }
  void Clear(uint32_t flags, uint32_t color = 0, float z = 1.0f, uint32_t stencil = 0) {
    d->Clear(0, nullptr, flags, color, z, stencil);
  }

  // A rectangle in clip space (y0 the top) at depth z in colour `c`, as a
  // strip of two triangles; with `tex` its texels.
  void Quad(float x0, float y0, float x1, float y1, float z, std::initializer_list<float> c, State s = {},
            ShaderId ps = 0, TextureId tex = 0, std::initializer_list<float> scale = {1, 1, 1, 1},
            std::initializer_list<float> bias = {0, 0, 0, 0}) {
    const float v[4][5] = {{x0, y0, z, 0, 0}, {x1, y0, z, 1, 0}, {x0, y1, z, 0, 1}, {x1, y1, z, 1, 1}};
    static float vc[256][4], pc[224][4];
    static int32_t ints[16][4];
    static uint32_t bools[16];
    static uint32_t samplers[20][14];
    for (auto& r : samplers) r[1] = r[2] = r[3] = 3, r[5] = r[6] = 1;  // clamp, point
    std::copy(c.begin(), c.end(), pc[0]);
    std::copy(scale.begin(), scale.end(), pc[1]);
    std::copy(bias.begin(), bias.end(), pc[2]);
    const uint32_t states[][2] = {{7, s.ztest},   {14, s.zwrite},  {23, s.zfunc},  {27, s.blend},   {19, 2},
                                  {20, 2},        {171, 1},        {168, s.mask},  {174, s.scissor}, {22, s.cull},
                                  {15, s.alpha_test}, {25, 5},     {24, 128},      {52, s.stencil}, {56, s.sfunc},
                                  {57, s.sref},   {58, 0xFF},      {59, 0xFF},     {53, 1},         {54, 1},
                                  {55, s.spass},  {190, 0xF}};
    const VertexInput in[2] = {{0, 0, 2}, {0, 12, 1}};
    ShaderDraw q;
    q.vs = vs;
    q.ps = ps ? ps : flat;
    q.prim = 5;
    q.primitives = 2;
    q.inputs = in;
    q.input_count = 2;
    q.streams[0].data = reinterpret_cast<const uint8_t*>(v);
    q.streams[0].size = sizeof v;
    q.streams[0].stride = sizeof v[0];
    q.vertex_count = 4;
    q.vs_float = vc;
    q.ps_float = pc;
    q.vs_int = q.ps_int = ints;
    q.vs_bool = q.ps_bool = bools;
    q.textures[0] = tex;
    q.sampler_states = samplers;
    q.states = states;
    q.state_count = uint32_t(std::size(states));
    d->DrawShader(q);
  }
  void Full(float z, std::initializer_list<float> c, State s = {}, ShaderId ps = 0, TextureId tex = 0) {
    Quad(-1, 1, 1, -1, z, c, s, ps, tex);
  }

  // Colour target `t`'s pixels, kept to compare (ends the frame).
  void Read(TextureId t, int w, int h) {
    images.emplace_back(size_t(w) * size_t(h));
    d->SetRenderTarget(t, 0);
    d->ReadBack({0, 0, w, h}, images.back().data(), uint32_t(w) * 4, Format::A8R8G8B8);
    d->SetRenderTarget(0, 0);
  }

  // What the options left out since the last call.
  Counts Take() {
    d->Present();
    const std::string s = d->TakePerfStats();
    Counts c;
    const size_t at = s.find(" of those covered for sure");
    if (at != std::string::npos) {
      const size_t from = s.rfind("; ", at);
      c.loads = std::atof(s.c_str() + from + 2);
      const size_t st = s.find("stores left out before a clear: ", at);
      c.depth = std::atof(s.c_str() + st + 32);
      c.stencil = std::atof(s.c_str() + s.find(" depth, ", st) + 8);
    }
    return c;
  }
};

struct Scene {
  const char* name;
  Counts want;  // with both on
  std::function<void(Rig&)> draw;
};

constexpr int kN = 512;
constexpr uint32_t U = uint32_t(kN);

std::vector<Scene> Scenes() {
  using St = State;
  std::vector<Scene> v;
  const St z{.ztest = 1, .zwrite = 1};
  // Four cascades a frame drawn into one map, each averaged into its
  // quarter of an atlas; the map's and the atlas's passes load nothing they
  // need not, a quarter's pass keeps the others. The map stays bound from
  // its copy while the next cascade fills it, whose shader reads no texture.
  // The map's depth a plain buffer, then a texture that nothing samples.
  for (const bool texture : {false, true})
    v.push_back({texture ? "cascades, the depth a texture" : "cascades", {12, 9, 9}, [z, texture](Rig& r) {
                 const TextureId map = r.d->CreateTexture(kN, kN, 1, Format::R32F, true);
                 const TextureId atlas = r.d->CreateTexture(kN * 2, kN / 2, 1, Format::A8R8G8B8, true);
                 DepthId depth = 0;
                 if (texture) r.d->CreateDepthTexture(kN, kN, &depth);
                 else depth = r.d->CreateDepth(kN, kN, Format::D24S8);
                 for (int f = 0; f < 3; f++) {
                   for (int c = 0; c < 4; c++) {
                     r.Bind(map, depth, U, U);
                     r.Clear(6);
                     r.Full(0, {-100, 0, 0, 0}, {}, 0, map);
                     const float o = float(c) * 0.1f + float(f) * 0.05f;
                     r.Quad(-0.8f + o, 0.7f, 0.1f + o, -0.2f, 0.5f, {5, 0, 0, 0}, z);
                     r.Quad(-0.3f + o, 0.3f, 0.4f + o, -0.6f, 0.3f, {20, 0, 0, 0}, z);
                     r.Quad(-0.5f + o, 0.9f, 0.3f + o, -0.9f, 0.7f, {12, 0, 0, 0}, z);
                     r.Bind(atlas, 0, U * 2, U / 2);
                     const float x = -1.0f + 0.5f * float(c);
                     r.Quad(x, 1, x + 0.5f, -1, 0, {}, {}, r.copy, map, {1 / 128.f, 0, 0, 0},
                            {100 / 128.f, 0.25f, 0, 1});
                   }
                   r.Read(atlas, kN * 2, kN / 2);
                 }
               }});
  // First draws that leave some pixels: what was there stays.
  v.push_back({"first draws that do not cover", {0, 0, 0}, [](Rig& r) {
                 const TextureId t = r.d->CreateTexture(kN, kN, 1, Format::A8R8G8B8, true);
                 const TextureId other = r.d->CreateTexture(kN, kN, 1, Format::A8R8G8B8, true);
                 const TextureId odd = r.d->CreateTexture(300, 200, 1, Format::A8R8G8B8, true);
                 const float px = 2.0f / kN;
                 auto over = [&](const std::function<void()>& draw) {
                   r.Bind(t, 0, U, U);
                   r.Clear(1, 0xFF3060A0);
                   r.Quad(-0.5f, 0.5f, 0.5f, -0.5f, 0, {1, 0.5f, 0, 1});
                   r.Bind(other, 0, U, U);
                   r.Clear(1, 0xFF00FF00);
                   r.Bind(t, 0, U, U);
                   draw();
                   r.Read(t, kN, kN);
                 };
                 const std::initializer_list<float> c = {0, 0, 1, 1};
                 over([&] { r.Quad(-1, 1, 0.25f, -1, 0, c); });
                 over([&] { r.Quad(-1, 1, 1 - px, -1, 0, c); });
                 over([&] { r.Quad(-1 + px, 1, 1, -1, 0, c); });
                 over([&] { r.Quad(-1, 1 - px, 1, -1, 0, c); });
                 over([&] { r.Full(0, c, St{.blend = 1}); });
                 over([&] { r.Full(0, c, St{.mask = 7}); });
                 over([&] { r.Full(0, {0, 0, 1, 0.25f}, St{.alpha_test = 1}); });
                 over([&] { r.Full(0, c, St{.cull = 2}); });
                 over([&] { r.Full(1.5f, c); });
                 over([&] { r.Quad(-1, 1, 1, -1, 0, c, {}, r.kill, 0, {1, 1, 1, 1}, {-0.5f, -0.5f, -0.5f, -0.5f}); });
                 over([&] {
                   r.d->SetScissor({10, 10, 100, 100});
                   r.Full(0, c, St{.scissor = 1});
                 });
                 over([&] {
                   r.d->SetViewport({0, 0, U / 2, U, 0.0f, 1.0f});
                   r.Full(0, c);
                 });
                 // (Two targets, the shader writing one; and sizes for which
                 // the quad's edge is not exact.)
                 over([&] {
                   const ColorTarget both[4] = {{t, 0}, {other, 0}};
                   r.d->SetRenderTargets(both, 0);
                   r.d->SetViewport({0, 0, U, U, 0.0f, 1.0f});
                   r.Full(0, c);
                 });
                 r.Bind(odd, 0, 300, 200);
                 r.Full(0, c);
                 r.Read(odd, 300, 200);
                 // (One that reads the target it covers: only counted, what
                 // it reads is not defined.)
                 r.Bind(t, 0, U, U);
                 r.Full(0, {}, {}, r.copy, t);
               }});
  // First draws that cover, over something else.
  v.push_back({"first draws that cover", {5, 0, 0}, [z](Rig& r) {
                 const TextureId t = r.d->CreateTexture(kN, kN, 1, Format::A8R8G8B8, true);
                 const TextureId other = r.d->CreateTexture(kN, kN, 1, Format::A8R8G8B8, true);
                 const TextureId odd = r.d->CreateTexture(300, 200, 1, Format::A8R8G8B8, true);
                 const DepthId depth = r.d->CreateDepth(kN, kN, Format::D24S8);
                 r.Bind(other, 0, U, U);
                 r.Clear(1, 0xFF808080);
                 r.Quad(-0.5f, 0.5f, 0.5f, -0.5f, 0, {1, 0.5f, 0, 1});
                 for (TextureId a : {t, odd}) {
                   r.Bind(a, 0, a == t ? U : 300, a == t ? U : 200);
                   r.Clear(1, 0xFF3060A0);
                 }
                 r.Bind(t, 0, U, U);  // 1
                 r.Full(0, {}, {}, r.copy, other);
                 r.Quad(-0.2f, 0.9f, 0.9f, 0.1f, 0, {0.2f, 0, 0, 0}, St{.blend = 1});
                 r.Read(t, kN, kN);
                 r.Bind(odd, 0, 300, 200);  // 2
                 r.Quad(-1.5f, 1.5f, 1.5f, -1.5f, 0, {0, 1, 0, 1});
                 r.Read(odd, 300, 200);
                 r.Bind(t, depth, U, U);  // 3: over its own depth clear
                 r.Clear(6);
                 r.Full(0.75f, {1, 0, 1, 1}, z);
                 r.Quad(-0.5f, 0.5f, 0.5f, -0.5f, 0.9f, {1, 1, 1, 1}, z);
                 r.Read(t, kN, kN);
                 r.Bind(t, depth, U, U);  // (the same test, over a depth not known)
                 r.Full(0.8f, {0, 0, 0, 1}, z);
                 r.Read(t, kN, kN);
                 const ColorTarget both[4] = {{t, 0}, {other, 0}};
                 r.d->SetRenderTargets(both, 0);  // 4
                 r.d->SetViewport({0, 0, U, U, 0.0f, 1.0f});
                 r.Quad(-1, 1, 1, -1, 0, {1, 0, 0, 1}, {}, r.two, 0, {0, 0, 1, 1});
                 r.Read(t, kN, kN);
                 r.Read(other, kN, kN);
                 r.Bind(t, 0, U, U);  // 5: a pass of nothing else
                 r.Full(0, {0.5f, 0.25f, 0, 1});
                 r.Read(t, kN, kN);
               }});
  // Depth and stencil that a later pass reads, in every way a pass does.
  v.push_back({"depth and stencil read later", {0, 1, 0}, [z](Rig& r) {
                 const TextureId t = r.d->CreateTexture(kN, kN, 1, Format::A8R8G8B8, true);
                 const TextureId other = r.d->CreateTexture(kN, kN, 1, Format::A8R8G8B8, true);
                 const DepthId depth = r.d->CreateDepth(kN, kN, Format::D24S8);
                 const St write{.ztest = 1, .zwrite = 1, .stencil = 1, .sref = 7, .spass = 3};
                 auto away = [&] {
                   r.Bind(other, 0, U, U);
                   r.Clear(1, 0xFF112233);
                 };
                 auto first = [&] {
                   r.Bind(t, depth, U, U);
                   r.Clear(7, 0xFF000000, 1.0f, 1);
                   r.Quad(-0.5f, 0.5f, 0.5f, -0.5f, 0.25f, {1, 0, 0, 1}, write);
                 };
                 // Loaded by the next pass, in the frame and in the next one.
                 first();
                 away();
                 r.Bind(t, depth, U, U);
                 r.Full(0.5f, {0, 1, 0, 1}, z);
                 r.Read(t, kN, kN);
                 r.Bind(t, depth, U, U);
                 r.Full(0.4f, {0, 0, 1, 1}, z);
                 r.Full(0.1f, {1, 1, 0, 1}, St{.stencil = 1, .sfunc = 3, .sref = 7});
                 r.Read(t, kN, kN);
                 // Depth cleared alone: the stencil is still read.
                 first();
                 away();
                 r.Bind(t, depth, U, U);
                 r.Clear(2);
                 r.Full(0.9f, {0, 1, 1, 1}, St{.ztest = 1, .zwrite = 1, .stencil = 1, .sfunc = 3, .sref = 7});
                 r.Read(t, kN, kN);
               }});
  // Clears that are not of the whole buffer, or come too late to be known.
  v.push_back({"clears in part, a batch's and a frame's end", {0, 1, 1}, [z](Rig& r) {
                 const TextureId t = r.d->CreateTexture(kN, kN, 1, Format::A8R8G8B8, true);
                 const TextureId small = r.d->CreateTexture(kN / 2, kN / 2, 1, Format::A8R8G8B8, true);
                 const DepthId depth = r.d->CreateDepth(kN, kN, Format::D24S8);
                 auto first = [&](float zz) {
                   r.Bind(t, depth, U, U);
                   r.Clear(7, 0xFF000000);
                   r.Quad(-0.75f, 0.75f, 0.75f, -0.75f, zz, {1, 0, 0, 1}, z);
                 };
                 auto test = [&] {
                   r.Bind(t, depth, U, U);
                   r.Full(0.5f, {0, 1, 0, 1}, z);
                   r.Read(t, kN, kN);
                 };
                 // One rectangle of it.
                 first(0.25f);
                 r.Bind(small, 0, U / 2, U / 2);
                 r.Clear(1, 0xFF445566);
                 r.Bind(t, depth, U, U);
                 const Rect part{100, 100, 300, 300};
                 r.d->Clear(1, &part, 2, 0, 1.0f, 0);
                 test();
                 // As far as a smaller colour target reaches.
                 first(0.25f);
                 r.Bind(small, depth, U / 2, U / 2);
                 r.Clear(6);
                 r.Full(0.9f, {0, 0, 1, 1}, z);
                 test();
                 // A pass, more work than a batch holds, then the clear.
                 first(0.25f);
                 r.Bind(small, 0, U / 2, U / 2);
                 for (int i = 0; i < 1500; i++) {
                   const float x = -1.0f + float(i % 40) * 0.05f;
                   r.Quad(x, 1, x + 0.04f, -1, 0, {float(i % 7) / 7, float(i % 5) / 5, 0, 1}, St{.blend = uint32_t(i & 1)});
                 }
                 first(0.6f);
                 test();
                 // A pass longer than a batch, its end in the clear's.
                 first(0.25f);
                 for (int i = 0; i < 1500; i++)
                   r.Quad(-0.5f, 0.5f, 0.5f, -0.5f, 0.2f, {float(i % 7) / 7, 0, 1, 1}, St{.ztest = 1, .blend = uint32_t(i & 1)});
                 r.Bind(small, 0, U / 2, U / 2);
                 r.Clear(1, 0xFF665544);
                 first(0.6f);
                 test();
               }});
  // The same buffer cleared pass after pass; and a depth texture: sampled
  // before its clear (stored), bound to a shader that reads no texture (not
  // stored), and sampled by its own pass (stored).
  v.push_back({"one buffer again and again, one sampled", {0, 8, 8}, [z](Rig& r) {
                 const TextureId t[2] = {r.d->CreateTexture(kN, kN, 1, Format::A8R8G8B8, true),
                                         r.d->CreateTexture(kN, kN, 1, Format::A8R8G8B8, true)};
                 const DepthId depth = r.d->CreateDepth(kN, kN, Format::D24S8);
                 for (int i = 0; i < 8; i++) {
                   r.Bind(t[i & 1], depth, U, U);
                   r.Clear(7, 0xFF000000 + uint32_t(i) * 0x10);
                   r.Quad(-0.5f, 0.5f, 0.5f, -0.5f, float(i) / 10, {float(i) / 8, 0, 1, 1}, z);
                   r.Full(0.35f, {0, float(i) / 8, 0, 1}, z);
                 }
                 r.Read(t[0], kN, kN);
                 r.Read(t[1], kN, kN);
                 DepthId sampled = 0;
                 const TextureId st = r.d->CreateDepthTexture(kN, kN, &sampled);
                 for (int i = 0; i < 2; i++) {
                   r.Bind(t[0], sampled, U, U);
                   r.Clear(7, 0xFF000000);
                   r.Quad(-0.5f, 0.5f, 0.5f, -0.5f, 0.25f + 0.25f * float(i), {1, 0, 0, 1}, z);
                   r.Bind(t[1], 0, U, U);  // (each in its own half, both read back)
                   const float x = float(i) - 1;
                   r.Quad(x, 0.9f, x + 0.9f, -0.9f, 0, {}, {}, r.copy, st);
                 }
                 r.Read(t[1], kN, kN);
                 for (int i = 0; i < 4; i++) {
                   r.Bind(t[0], sampled, U, U);
                   r.Clear(7, 0xFF000000);
                   r.Quad(-0.5f, 0.5f, 0.5f, -0.5f, 0.25f + 0.125f * float(i), {1, 0, 0, 1}, z);
                   if (i == 1) r.Quad(0.6f, 0.9f, 0.9f, 0.6f, 0, {}, {}, r.copy, st, {0, 0, 0, 0}, {0, 1, 0, 1});
                   r.Bind(t[1], 0, U, U);
                   const float x = float(i) / 2 - 1;
                   r.Quad(x, 0.9f, x + 0.45f, -0.9f, 0, {0, 0, 1, 1}, {}, i == 0 ? 0 : i == 1 ? r.flat : r.copy, st);
                 }
                 r.Read(t[0], kN, kN);
                 r.Read(t[1], kN, kN);
               }});
  return v;
}

// Random passes over three colour targets and three depth buffers; what a
// quarter of them left in a target or in the depth texture is sampled into
// a tile of its own of a fourth, which nothing draws over.
void Random(Rig& r, uint32_t seed) {
  using St = State;
  std::mt19937 g(seed);
  auto below = [&](uint32_t n) { return uint32_t(g() % n); };
  constexpr int kS = 128;
  TextureId t[3];
  for (TextureId& x : t) x = r.d->CreateTexture(kS, kS, 1, Format::A8R8G8B8, true);
  DepthId z[4] = {0, r.d->CreateDepth(kS, kS, Format::D24S8), r.d->CreateDepth(kS, kS, Format::D24X8), 0};
  const TextureId zt = r.d->CreateDepthTexture(kS, kS, &z[3]);
  const TextureId seen = r.d->CreateTexture(kN, kN, 1, Format::A8R8G8B8, true);
  r.Bind(seen, 0, U, U);
  r.Clear(1, 0);
  for (TextureId x : t)
    for (DepthId y : z) {
      r.Bind(x, y, kS, kS);
      r.Clear(7, 0xFF000000 | g());
    }
  for (int pass = 0; pass < 400; pass++) {
    const uint32_t to = below(3);
    const uint32_t depth = below(4);
    r.Bind(t[to], z[depth], kS, kS);
    if (below(3)) {
      const uint32_t flags = 1 + below(7);
      const Rect part{int32_t(below(64)), int32_t(below(64)), int32_t(64 + below(65)), int32_t(64 + below(65))};
      const bool whole = below(4) != 0;
      r.d->Clear(whole ? 0 : 1, whole ? nullptr : &part, flags, 0xFF000000 | g(), float(below(5)) / 4, below(3));
    }
    for (uint32_t n = below(4); n > 0; n--) {
      St s{.ztest = below(2), .zwrite = below(2), .zfunc = below(3) ? 4u : 1 + below(8), .blend = below(4) == 0};
      s.cull = 1 + below(3);
      s.stencil = below(3) == 0;
      s.sfunc = 1 + below(8);
      s.sref = below(3);
      s.spass = 1 + below(3);
      const float c = float(below(256)) / 255, e = float(below(256)) / 255, zz = float(below(9)) / 8;
      const bool full = below(2);
      const float x = full ? -1.0f : float(below(8)) / 8 - 1, y = full ? 1.0f : float(below(8)) / 8;
      const bool tex = below(3) == 0;
      r.Quad(x, y, full ? 1.0f : x + 1, full ? -1.0f : y - 1, zz, {c, e, 1 - c, 1}, s, tex ? r.copy : 0,
             !tex ? 0 : depth != 3 && below(2) ? zt : t[(to + 1) % 3]);
    }
    if (below(4) == 0) {
      r.Bind(seen, 0, U, U);
      const float x = float(pass % 20) / 10 - 1, y = 1 - float(pass / 20) / 10;
      r.Quad(x, y, x + 0.1f, y - 0.1f, 0, {}, {}, r.copy, below(2) ? zt : t[below(3)]);
    }
    if (below(8) == 0) r.d->StretchRect({t[to], 0}, {0, 0, kS, kS}, {t[(to + 1) % 3], 0}, {0, 0, kS, kS / 2}, false);
    if (below(12) == 0) r.d->Present();
    if (below(25) == 0) r.Read(t[below(3)], kS, kS);
  }
  for (TextureId x : t) r.Read(x, kS, kS);
  r.Read(seen, kN, kN);
}

}  // namespace

int main() {
  SDL_SetHint(SDL_HINT_MAC_BACKGROUND_APP, "1");
  if (!SDL_Init(SDL_INIT_VIDEO)) {
    std::printf("no video: skipped (%s)\n", SDL_GetError());
    return 77;
  }
  SDL_Window* win = SDL_CreateWindow("metal_pass_actions_test", 64, 64, SDL_WINDOW_HIDDEN | SDL_WINDOW_METAL);
  if (!win) {
    std::printf("no window: skipped (%s)\n", SDL_GetError());
    return 77;
  }
  const std::vector<Scene> scenes = Scenes();
  constexpr uint32_t kSeeds = 6;
  std::vector<std::vector<uint32_t>> want[16];
  double random_loads = 0, random_depth = 0, random_stencil = 0;
  for (int mode = 0; mode < 4; mode++) {  // bit 0: loads, 1: stores
    setenv("RECOMP_SKIP_COVERED_LOAD", mode & 1 ? "1" : "0", 1);
    setenv("RECOMP_SKIP_CLEARED_STORE", mode & 2 ? "1" : "0", 1);
    Rig r(win);
    if (!r.d) {
      std::printf("no Metal device: skipped\n");
      return 77;
    }
    r.Take();
    auto compare = [&](size_t at, const char* name) {
      if (!mode) {
        want[at] = std::move(r.images);
      } else {
        for (size_t i = 0; i < want[at].size(); i++) {
          size_t bad = 0;
          for (size_t k = 0; k < want[at][i].size(); k++) bad += r.images[i][k] != want[at][i][k];
          if (!bad) continue;
          std::printf("FAIL %s, image %zu, mode %d: %zu pixels differ\n", name, i, mode, bad);
          g_failed++;
        }
      }
      r.images.clear();
    };
    for (size_t i = 0; i < scenes.size(); i++) {
      scenes[i].draw(r);
      compare(i, scenes[i].name);
      const Counts got = r.Take();
      const Counts w{mode & 1 ? scenes[i].want.loads : 0, mode & 2 ? scenes[i].want.depth : 0,
                     mode & 2 ? scenes[i].want.stencil : 0};
      if (got.loads != w.loads || got.depth != w.depth || got.stencil != w.stencil) {
        std::printf("FAIL %s, mode %d: %.0f loads, %.0f depth and %.0f stencil stores left out, want %.0f, %.0f, %.0f\n",
                    scenes[i].name, mode, got.loads, got.depth, got.stencil, w.loads, w.depth, w.stencil);
        g_failed++;
      }
    }
    for (uint32_t s = 0; s < kSeeds; s++) {
      Random(r, 100 + s);
      compare(scenes.size() + s, "random passes");
      if (mode == 3) {
        const Counts got = r.Take();
        random_loads += got.loads, random_depth += got.depth, random_stencil += got.stencil;
      }
    }
  }
  if (!random_loads || !random_depth || !random_stencil) {
    std::printf("FAIL random passes: nothing left out\n");
    g_failed++;
  }
  SDL_DestroyWindow(win);
  SDL_Quit();
  if (g_failed) return 1;
  std::printf("ok (random passes, a frame: %.2f loads, %.2f depth and %.2f stencil stores left out)\n",
              random_loads / kSeeds, random_depth / kSeeds, random_stencil / kSeeds);
  return 0;
}
