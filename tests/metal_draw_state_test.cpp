// What one draw leaves bound must not reach the next. The Metal device
// remembers what its encoder has bound (uniforms by the change counters a
// draw carries, textures, samplers, vertex data, the pipeline) and skips
// what a draw does not change. Random draws, each changing a little of the
// last one's state, are made twice:
//   - as a game's: one after another, the counters telling what changed;
//   - each on its own: in a render pass of its own (a read back ends the
//     last one), every state given again, without counters.
// Every pixel of every render target must be the same after each frame.
// On the way textures are filled again, textures and shaders destroyed and
// made anew, and parts of the targets cleared. What both ways would get
// wrong alike (a slot never bound) a first check finds: a white texture in
// each sampler's slot in turn, black ones in the others.
//
//   metal_draw_state_test [frames [seed [-v]]]   ("-v": a hash of each
//       frame's pixels, to compare two builds; skipped, exit 77, without a
//       Metal device or a window)

#include <SDL3/SDL.h>
#include <sys/mman.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "runtime/gfx/device.h"
#include "runtime/hlsl/hlsl.h"

namespace {

using namespace recomp::gfx;
namespace hlsl = recomp::hlsl;

constexpr int kSize = 96, kTargets = 3, kMeshes = 10, kDraws = 90;
constexpr int kTextures = 14, kRefilled = 4;  // the first ones change during a frame
constexpr Rect kAll{0, 0, kSize, kSize};
constexpr Viewport kWhole{0, 0, kSize, kSize, 0.0f, 1.0f};
constexpr uint32_t kSamplers[] = {0, 1, 2, 3, 4, 5, 6, 7, 16};  // what the shaders below read

// Each places its vertex with c0-c3 alone, which may be a perspective: the
// device then makes the depth from w (SetDepthFromW).
const char kVsHead[] = R"(
float4x4 m : register(c0);
struct I { float3 p : POSITION; float2 t : TEXCOORD0; float4 c : COLOR0; };
struct O { float4 p : POSITION; float2 t : TEXCOORD0; float4 c : COLOR0; };
)";
const char* const kVs[] = {
    // A float register.
    R"(float4 off : register(c8);
O main(I i) { O o; o.p = mul(m, float4(i.p + off.xyz * 0.25, 1)); o.t = i.t * 1.5; o.c = i.c; return o; })",
    // Int and bool registers.
    R"(float4 k[4] : register(c10); int n : register(i0); bool b : register(b1);
O main(I i) {
  float4 s = 0;
  for (int a = 0; a < n; a++) s += k[a] * 0.2;
  if (b) s = s.wzyx;
  O o; o.p = mul(m, float4(i.p, 1)); o.t = i.t + s.xy; o.c = saturate(i.c * 0.7 + s * 0.3); return o;
})",
    // A vertex texture.
    R"(sampler2D h : register(s0);
O main(I i) {
  float4 d = tex2Dlod(h, float4(i.t, 0, 0));
  O o; o.p = mul(m, float4(i.p + d.xyz * 0.1, 1)); o.t = i.t; o.c = (d + i.c) * 0.5; return o;
})",
};
// Samplers: none, one, two with a gap, a cube and one more, eight.
const char kPsHead[] = "struct I { float2 t : TEXCOORD0; float4 c : COLOR0; };\n";
const char* const kPs[] = {
    R"(float4 k : register(c0);
float4 main(I i) : COLOR0 { return i.c * k; })",
    R"(sampler2D a : register(s0); float4 k : register(c1);
float4 main(I i) : COLOR0 { return tex2D(a, i.t) * i.c + k * 0.1; })",
    R"(sampler2D a : register(s0); sampler2D b : register(s3); float4 k[8] : register(c2);
float4 main(I i) : COLOR0 { return lerp(tex2D(a, i.t), tex2D(b, i.t.yx * 2), saturate(k[5])) * i.c; })",
    R"(samplerCUBE e : register(s1); sampler2D a : register(s2); bool on : register(b0); int n : register(i0);
float4 k[4] : register(c0);
float4 main(I i) : COLOR0 {
  float4 r = texCUBE(e, float3(i.t * 2 - 1, 0.5));
  if (on) r *= tex2D(a, i.t);
  for (int j = 0; j < n; j++) r += k[j] * 0.05;
  return r;
})",
    R"(sampler2D s0 : register(s0); sampler2D s1 : register(s1); sampler2D s2 : register(s2); sampler2D s3 : register(s3);
sampler2D s4 : register(s4); sampler2D s5 : register(s5); sampler2D s6 : register(s6); sampler2D s7 : register(s7);
float4 k[8] : register(c4);
float4 main(I i) : COLOR0 {
  float4 r = tex2D(s0, i.t) * k[0] + tex2D(s1, i.t * 2) * k[1] + tex2D(s2, i.t.yx) * k[2] + tex2D(s3, i.t * 3) * k[3];
  r += tex2D(s4, i.t + 0.5) * k[4] + tex2D(s5, -i.t) * k[5] + tex2D(s6, i.t * 0.5) * k[6] + tex2D(s7, i.t.yx * 4) * k[7];
  return r * 0.3 + i.c * 0.1;
})",
};

// Render states: the least value each takes here, how many, and how often it
// changes, in percent. (Values that leave most draws visible; few of those
// that need another pipeline.)
constexpr uint32_t kStates[][4] = {
    {7, 0, 2, 10},     // ZENABLE
    {14, 0, 2, 10},    // ZWRITEENABLE
    {23, 4, 5, 10},    // ZFUNC: LESSEQUAL to ALWAYS
    {24, 0, 100, 10},  // ALPHAREF
    {25, 5, 3, 10},    // ALPHAFUNC: GREATER, NOTEQUAL, GREATEREQUAL
    {22, 1, 3, 10},    // CULLMODE
    {174, 0, 2, 10},   // SCISSORTESTENABLE
    {27, 0, 2, 5},     // ALPHABLENDENABLE
    {19, 5, 2, 5},     // SRCBLEND
    {20, 5, 2, 5},     // DESTBLEND
    {168, 6, 2, 5},    // COLORWRITEENABLE: all but red or all
};

struct Mesh {
  VertexInput inputs[3];  // position, UV, colour
  VertexStream streams[2];
  uint32_t verts = 0, tris = 0, index_size = 0;  // 0: not indexed
  int32_t base = 0;
  const uint8_t* indices = nullptr;
};

class Scene {
 public:
  Scene(Device& d, uint32_t seed) : d_(d), seed_(seed), rng_(seed) {}

  bool Make() {
    for (size_t i = 0; i < std::size(kVs); i++)
      if (!MakeShader(i, true)) return false;
    for (size_t i = 0; i < std::size(kPs); i++)
      if (!MakeShader(i, false)) return false;
    for (int i = 0; i < kTextures; i++) MakeTexture(i);
    cube_ = d_.CreateCubeTexture(16, 1, Format::A8R8G8B8);
    for (int face = 0; face < 6; face++) d_.UpdateCubeTexture(cube_, face, 0, {0, 0, 16, 16}, Noise(1024), 64);
    MakeMeshes();
    for (int i = 0; i < kTargets; i++) {
      targets_[i] = d_.CreateTexture(kSize, kSize, 1, Format::A8R8G8B8, true);
      if (i) depths_[i] = d_.CreateDepth(kSize, kSize, Format::D24S8);
    }
    depth_texture_ = d_.CreateDepthTexture(kSize, kSize, &depths_[0]);
    d_.SetDepthFromW(0, nullptr);
    // The alpha test always on: draws that cannot discard hide the ones
    // under them, and the GPU then picks other texture levels at the edges
    // of what is left.
    d_.SetRenderState(15, 1);
    draw_.prim = 4;
    draw_.vs_float = vs_f_, draw_.vs_int = vs_i_, draw_.vs_bool = vs_b_;
    draw_.ps_float = ps_f_, draw_.ps_int = ps_i_, draw_.ps_bool = ps_b_;
    draw_.sampler_states = rows_;
    return true;
  }

  // Whether a white texture shows in the slot of each sampler the shaders
  // read, with black ones in all others.
  bool SlotsRead() {
    TextureId black_white[2];
    for (uint32_t i = 0; i < 2; i++) {
      const uint32_t texel = i ? 0xFFFFFFFF : 0xFF000000;
      black_white[i] = d_.CreateTexture(1, 1, 1, Format::A8R8G8B8, false);
      d_.UpdateTexture(black_white[i], 0, {0, 0, 1, 1}, &texel, 4);
    }
    // One triangle over the whole target: positions, and zeros for a UV and
    // a black colour.
    const float v[3][6] = {{-9, -9}, {0, 9}, {9, -9}};
    const VertexInput inputs[] = {{0, 0, 2}, {0, 12, 1}, {0, 20, 4}};
    const uint32_t states[][2] = {{7, 0}, {25, 8}, {22, 1}, {27, 0}, {168, 15}, {174, 0}};
    float vs[256][4] = {{1}, {0, 1}, {0, 0, 1}, {0, 0, 0, 1}}, ps[224][4];
    for (auto& r : ps) for (float& x : r) x = 1;
    ShaderDraw d = draw_;
    d.vs_float = vs, d.ps_float = ps, d.sampler_states = nullptr;
    d.inputs = inputs, d.input_count = 3;
    d.streams[0].data = reinterpret_cast<const uint8_t*>(v), d.streams[0].size = sizeof v, d.streams[0].stride = sizeof v[0];
    d.vertex_count = 3, d.primitives = 1;
    d.states = states, d.state_count = uint32_t(std::size(states));
    bool ok = true;
    d_.SetRenderTarget(targets_[0], 0);
    d_.SetViewport(kWhole);
    for (uint32_t s : kSamplers) {
      d.vs = vs_[s == 16 ? 2 : 0], d.ps = ps_[s == 16 ? 0 : 4];
      for (uint32_t other : kSamplers) d.textures[other] = black_white[other == s];
      uint32_t px;
      d_.DrawShader(d);
      d_.ReadBack({0, 0, 1, 1}, &px, 4, Format::A8R8G8B8);
      if ((px & 255) < 64) std::printf("FAIL: the texture of sampler %u is not read (%08x)\n", s, px), ok = false;
    }
    return ok;
  }

  // Frame `n`'s draws, the same ones each time: one after another or
  // (`alone`) each on its own. Returns the pixels of every target.
  std::vector<uint32_t> Frame(uint32_t n, bool alone) {
    rng_.seed(seed_ * 1000 + n);
    for (int i = 0; i < kRefilled; i++) MakeTexture(i);
    for (auto& r : vs_f_) for (float& x : r) x = F();
    for (auto& r : ps_f_) for (float& x : r) x = F();
    d_.SetRenderState(174, 0);  // (a clear keeps to the scissor)
    d_.SetViewport(kWhole);
    for (int i = 0; i < kTargets; i++) {
      d_.SetRenderTarget(targets_[i], depths_[i]);
      d_.Clear(0, nullptr, 7, 0xFF000000 | R(1 << 24), 1.0f, 0);
    }
    uint32_t target = 0;
    bool depth = true;
    for (int i = 0; i < kDraws; i++) {
      // What changes before this draw: everything before the first one.
      auto change = [&](uint32_t percent) { return !i || P(percent); };
      const bool other_target = change(12);
      if (other_target) target = R(kTargets), depth = P(80);
      if (change(20)) draw_.vs = vs_[R(std::size(kVs))];
      if (change(20)) draw_.ps = ps_[R(std::size(kPs))];
      if (change(50)) SetMesh(meshes_[R(kMeshes)]);
      if (change(60)) SetMatrix(), draw_.vs_float_version = ++counter_;
      if (change(20)) vs_f_[8 + R(6)][R(4)] = F(), draw_.vs_float_version = ++counter_;
      if (change(40)) ps_f_[R(12)][R(4)] = F(), draw_.ps_float_version = ++counter_;
      if (change(15)) draw_.ps_float_version = ++counter_;  // the same values set again
      if (change(8)) vs_i_[0][0] = int32_t(R(5)), vs_b_[1] = R(2), draw_.vs_ib_version = ++counter_;
      if (change(8)) ps_i_[0][0] = int32_t(R(5)), ps_b_[0] = R(2), draw_.ps_ib_version = ++counter_;
      for (uint32_t s : kSamplers) {
        if (change(12)) SetTexture(s);
        if (change(4)) SetSampler(s), row_versions_[s] = ++counter_;
      }
      if (P(4)) FillTexture(int(R(kRefilled)));
      if (P(4)) MakeTexture(int(R(kRefilled)));
      if (const uint32_t s = R(std::size(kPs)); P(1) && !alone) {  // (the same ones made anew)
        MakeShader(s % std::size(kVs), true);
        MakeShader(s, false);
      }
      // No target is read while it is drawn to.
      for (TextureId& t : draw_.textures)
        if (t == targets_[target] || (!target && t == depth_texture_)) t = textures_[kRefilled].id;

      ShaderDraw d = draw_;
      std::vector<uint32_t> states;
      for (size_t s = 0; s < std::size(kStates); s++) {
        const auto [state, least, count, percent] = kStates[s];
        const bool changed = change(percent);
        if (changed) states_[s] = least + R(count);
        if (changed || alone) states.insert(states.end(), {state, states_[s]});
      }
      d.states = reinterpret_cast<const uint32_t(*)[2]>(states.data());
      d.state_count = uint32_t(states.size() / 2);
      if (change(8)) viewport_ = P(40) ? kWhole : Viewport{R(40), R(40), 20 + R(36), 20 + R(36), 0, 1}, d.viewport = &viewport_;
      if (change(8)) scissor_ = RandomRect(), d.scissor = &scissor_;
      d.sampler_versions = row_versions_;
      if (P(5) || alone) {  // (now and then one without counters)
        d.vs_float_version = d.ps_float_version = d.vs_ib_version = d.ps_ib_version = 0;
        d.sampler_versions = nullptr;
      }
      if (alone) {
        uint32_t px;
        d_.ReadBack({0, 0, 1, 1}, &px, 4, Format::A8R8G8B8);  // ends the pass
        d.viewport = &viewport_, d.scissor = &scissor_;
      }
      if (other_target || alone) d_.SetRenderTarget(targets_[target], depth ? depths_[target] : 0);
      if (P(4)) {
        const Rect r = RandomRect();
        d_.Clear(1, &r, 1 + R(3), R(~0u), F(), 0);
      }
      d_.DrawShader(d);
    }
    std::vector<uint32_t> px(size_t(kTargets) * kSize * kSize);
    for (int i = 0; i < kTargets; i++) {
      d_.SetRenderTarget(targets_[i], 0);
      d_.ReadBack(kAll, &px[size_t(i) * kSize * kSize], kSize * 4, Format::A8R8G8B8);
    }
    d_.SetRenderTarget(0, 0);
    d_.Present();
    return px;
  }

 private:
  struct Texture {
    TextureId id = 0;
    Format format{};
    int w = 0, h = 0, levels = 0;
  };

  uint32_t R(size_t n) { return uint32_t(rng_()) % uint32_t(n); }
  bool P(uint32_t percent) { return R(100) < percent; }
  float F() { return float(R(1001)) / 1000.0f; }
  Rect RandomRect() {
    const int32_t x = int32_t(R(40)), y = int32_t(R(40));
    return {x, y, x + 16 + int32_t(R(40)), y + 16 + int32_t(R(40))};
  }
  // Random bytes; as half floats 0.1 to 0.9.
  const void* Noise(size_t bytes, bool halves = false) {
    noise_.resize(bytes);
    for (size_t i = 0; i < bytes; i++) noise_[i] = uint8_t(halves && i % 2 ? 0x30 + R(11) : R(256));
    return noise_.data();
  }

  bool MakeShader(size_t i, bool vertex) {
    ShaderId& id = vertex ? vs_[i] : ps_[i];
    hlsl::Program p;
    std::string err;
    const std::string source = vertex ? std::string(kVsHead) + kVs[i] : std::string(kPsHead) + kPs[i];
    if (!hlsl::Compile(source, {}, "main", vertex ? "vs_3_0" : "ps_3_0", 0, &p, &err)) {
      std::printf("FAIL: a shader does not compile: %s\n", err.c_str());
      return false;
    }
    if (vertex) p.position_matrix = 0;  // (found in bytecode only)
    const ShaderId old = id;
    if (old) d_.DestroyShader(old);
    id = d_.CreateShader(p);
    if (draw_.vs == old) draw_.vs = id;
    if (draw_.ps == old) draw_.ps = id;
    return id != 0;
  }

  // Texture `i` made, or destroyed and made anew, with other contents.
  void MakeTexture(int i) {
    static constexpr Format kFormats[] = {Format::A8R8G8B8, Format::X8R8G8B8, Format::R5G6B5, Format::DXT1,
                                          Format::DXT5,     Format::A8,       Format::A16B16G16R16F};
    Texture& t = textures_[i];
    const TextureId old = t.id;
    if (old) d_.DestroyTexture(old);
    t = {0, kFormats[i % 7], 8 << R(4), 8 << R(4), 1 + int(R(4))};
    t.id = d_.CreateTexture(t.w, t.h, t.levels, t.format, false);
    for (TextureId& b : draw_.textures)
      if (b && b == old) b = t.id;
    FillTexture(i);
  }
  void FillTexture(int i) {
    const Texture& t = textures_[i];
    for (int l = 0; l < t.levels; l++) {
      const int w = std::max(1, t.w >> l), h = std::max(1, t.h >> l);
      const uint32_t pitch = RowPitch(t.format, uint32_t(w));
      d_.UpdateTexture(t.id, l, {0, 0, w, h},
                       Noise(size_t(pitch) * RowCount(t.format, uint32_t(h)), IsFloat(t.format)), pitch);
    }
  }

  // Random triangles: odd meshes in memory the device reads in place, the
  // others copied at each draw; the first a big one, so that a frame's
  // copies outgrow one of the device's buffers (32 MB).
  void MakeMeshes() {
    constexpr size_t kHalf = 16 << 20;
    auto* mem = static_cast<uint8_t*>(mmap(nullptr, 2 * kHalf, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0));
    if (d_.SharesMemory()) d_.MapSharedMemory(mem, kHalf);
    // -1 to 1 everywhere: positions, UVs and (the bits of one) a colour.
    for (size_t i = 0; i < 2 * kHalf; i += 4) {
      const float f = F() * 2 - 1;
      std::memcpy(mem + i, &f, 4);
    }
    uint8_t* next[2] = {mem + kHalf, mem};
    for (int i = 0; i < kMeshes; i++) {
      Mesh& m = meshes_[i];
      uint8_t*& p = next[i % 2];
      auto take = [&p](size_t bytes) { return std::exchange(p, p + ((bytes + 255) & ~size_t(255))); };
      const uint32_t stride = 24 + 4 * R(4);
      m.verts = i ? 30 + 3 * R(20) : 200000;
      m.tris = m.verts / 3;
      m.index_size = !i || P(35) ? 4 : P(60) ? 2 : 0;
      m.base = m.index_size && P(50) ? int32_t(R(6)) : 0;
      const uint32_t all = m.verts + uint32_t(m.base);
      m.inputs[0] = {0, 0, 2};   // FLOAT3
      m.inputs[1] = {0, 12, 1};  // FLOAT2
      m.inputs[2] = {0, 20, 4};  // D3DCOLOR
      m.streams[0].data = take(all * stride), m.streams[0].size = all * stride, m.streams[0].stride = stride;
      if (P(40)) {
        m.inputs[2] = {1, 0, 4};
        m.streams[1].data = take(all * 4), m.streams[1].size = all * 4, m.streams[1].stride = 4;
      }
      if (!m.index_size) continue;
      m.tris = 20 + R(20);
      uint8_t* indices = take(m.tris * 3 * m.index_size);
      for (uint32_t k = 0; k < m.tris * 3; k++) {
        const uint32_t v = R(m.verts);
        std::memcpy(indices + k * m.index_size, &v, m.index_size);
      }
      m.indices = indices;
    }
  }

  // Up to 12 triangles of a mesh.
  void SetMesh(const Mesh& m) {
    const uint32_t first = R(m.tris);
    draw_.primitives = 1 + R(std::min(m.tris - first, 12u));
    draw_.inputs = m.inputs, draw_.input_count = 3;
    std::copy(std::begin(m.streams), std::end(m.streams), draw_.streams);
    draw_.indices = m.indices ? m.indices + first * 3 * m.index_size : nullptr;
    draw_.index_size = m.index_size;
    draw_.base_vertex = m.indices ? m.base : int32_t(first * 3);
    draw_.vertex_count = m.indices ? m.verts : draw_.primitives * 3;
  }
  // Turned, scaled and moved, in a perspective (z = 1.01 (w - n)) or not.
  void SetMatrix() {
    const float a = F() * 6.28318f, c = std::cos(a) * (0.3f + F()), s = std::sin(a) * (0.3f + F());
    float m[4][4] = {{c, s, 0, 0}, {-s, c, 0, 0}, {0, 0, 0.4f, 0}, {F() * 1.6f - 0.8f, F() * 1.6f - 0.8f, F() * 0.6f, 1}};
    if (P(50)) {
      const float n = P(50) ? 0.3f : 0.4f, w[4] = {F() * 0.3f, F() * 0.3f, 0.5f, 1.4f + F()};
      for (int i = 0; i < 4; i++) m[i][2] = 1.01f * (w[i] - (i == 3 ? n : 0)), m[i][3] = w[i];
    }
    std::memcpy(vs_f_, m, sizeof m);
  }
  void SetTexture(uint32_t s) {
    draw_.textures[s] = P(6)              ? 0
                        : P(8)            ? depth_texture_
                        : P(15)           ? targets_[R(kTargets)]
                        : s == 1 && P(60) ? cube_
                                          : textures_[R(kTextures)].id;
  }
  // D3DSAMP_ADDRESSU (1) to MAXANISOTROPY (10).
  void SetSampler(uint32_t s) {
    uint32_t* r = rows_[s];
    r[1] = 1 + R(4), r[2] = 1 + R(4), r[3] = 1 + R(3);
    r[4] = P(50) ? 0u : P(50) ? 0xFF000000u : 0xFFFFFFFFu;
    r[5] = 1 + R(3), r[6] = 1 + R(3), r[7] = R(3);
    const float bias = P(70) ? 0.0f : F() * 2 - 1;
    std::memcpy(&r[8], &bias, 4);
    r[9] = P(80) ? 0 : R(3), r[10] = 1 + R(8);
  }

  Device& d_;
  const uint32_t seed_;
  std::mt19937 rng_;
  std::vector<uint8_t> noise_;
  ShaderId vs_[std::size(kVs)] = {}, ps_[std::size(kPs)] = {};
  Texture textures_[kTextures];
  Mesh meshes_[kMeshes];
  TextureId targets_[kTargets] = {}, cube_ = 0, depth_texture_ = 0;
  DepthId depths_[kTargets] = {};
  // The next draw's state. As a game's: registers and sampler rows stay
  // where they are, a counter moving with their contents.
  ShaderDraw draw_;
  uint64_t counter_ = 0, row_versions_[20] = {};
  float vs_f_[256][4] = {}, ps_f_[224][4] = {};
  int32_t vs_i_[16][4] = {}, ps_i_[16][4] = {};
  uint32_t vs_b_[16] = {}, ps_b_[16] = {}, rows_[20][14] = {};
  uint32_t states_[std::size(kStates)] = {};
  Viewport viewport_ = kWhole;
  Rect scissor_ = kAll;
};

}  // namespace

int main(int argc, char** argv) {
  const int frames = argc > 1 ? std::atoi(argv[1]) : 40;
  const uint32_t seed = argc > 2 ? uint32_t(std::atoi(argv[2])) : 1;
  const bool print = argc > 3 && !std::strcmp(argv[3], "-v");
  SDL_SetHint(SDL_HINT_MAC_BACKGROUND_APP, "1");
  if (!SDL_Init(SDL_INIT_VIDEO)) {
    std::printf("no video: skipped (%s)\n", SDL_GetError());
    return 77;
  }
  SDL_Window* win = SDL_CreateWindow("metal_draw_state_test", 64, 64, SDL_WINDOW_HIDDEN | SDL_WINDOW_METAL);
  if (!win) {
    std::printf("no window: skipped (%s)\n", SDL_GetError());
    return 77;
  }
  int failed = 0;
  {
    std::unique_ptr<Device> d = CreateMetalDevice(win);
    if (!d) {
      std::printf("no Metal device: skipped\n");
      return 77;
    }
    d->ResetSwapChain(64, 64, false);
    Scene scene(*d, seed);
    if (!scene.Make() || !scene.SlotsRead()) return 1;
    for (int f = 0; f < frames; f++) {
      const std::vector<uint32_t> px = scene.Frame(uint32_t(f), false), alone = scene.Frame(uint32_t(f), true);
      size_t bad = 0;
      uint64_t hash = 14695981039346656037ull;
      for (size_t i = 0; i < px.size(); i++) {
        bad += px[i] != alone[i];
        hash = (hash ^ px[i]) * 1099511628211ull;
      }
      const bool empty = std::set<uint32_t>(px.begin(), px.end()).size() < 50;
      if (print) std::printf("frame %d %016llx\n", f, (unsigned long long)hash);
      if (bad) std::printf("FAIL frame %d: %zu pixels are not the ones of the draws made alone\n", f, bad);
      if (empty) std::printf("FAIL frame %d: next to nothing was drawn\n", f);
      failed += bad || empty;
    }
  }
  SDL_DestroyWindow(win);
  SDL_Quit();
  if (failed) return 1;
  std::printf("ok: %d frames of %d draws\n", frames, kDraws);
  return 0;
}
