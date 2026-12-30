// d3d9_instancing_test: SetStreamSourceFreq's instanced draws as they reach
// gfx::Device. The same random calls (streams, offsets, strides and
// frequencies, instances past a buffer's end, plain draws between the
// instanced ones) go to four Direct3D 9 devices over recording ones: one
// that draws instances at once (HasHardwareInstancing), one that cannot,
// one that can but traces rays (that captures the vertices of a draw, so it
// needs a draw per instance), and one that asks for buffer versions without
// tracing rays, which still draws them at once. Every draw recorded is
// expanded to what each of its instances reads: the lists must be the
// same, and that of a reference written here from Direct3D 9's rules.

#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "runtime/hle/d3d9_impl.h"
#include "runtime/hle/hle.h"
#include "runtime/hle/kernel32_state.h"
#include "runtime/runtime.h"

using namespace recomp;

namespace {

constexpr uint32_t kIndexedData = 0x40000000, kInstanceData = 0x80000000;  // D3DSTREAMSOURCE_*

// What an instance reads of a stream: vertex 0 (or its element), how far
// apart vertices are (0: every vertex the same element) and the bytes left.
struct Read {
  const uint8_t* at = nullptr;
  uint32_t stride = 0, left = 0;
  bool operator==(const Read&) const = default;
};
struct Instance {
  uint32_t prim = 0, primitives = 0, index_size = 0, min_index = 0, vertex_count = 0;
  int32_t base_vertex = 0;
  const void* indices = nullptr;
  std::array<Read, 16> streams{};
  bool operator==(const Instance&) const = default;
};

class Recorder final : public gfx::Device {
 public:
  Recorder(bool at_once, bool versions, bool rays) : at_once_(at_once), versions_(versions), rays_(rays) {}
  std::vector<Instance> instances;
  size_t draws = 0, states = 0;

  bool HasHardwareInstancing() const override { return at_once_; }
  bool TracksBufferContents() const override { return versions_; }
  bool RayTracingOn() const override { return rays_; }
  void DrawShader(const gfx::ShaderDraw& d) override {
    draws++;
    states += d.state_count;
    if (d.instance_count > 1 && !d.vs_program) return;  // (nothing to draw them with: missing in the list)
    for (uint32_t i = 0; i < d.instance_count; i++) {
      Instance n{d.prim, d.primitives, d.index_size, d.min_index, d.vertex_count, d.base_vertex, d.indices, {}};
      for (int s = 0; s < 16; s++) {
        const gfx::VertexStream& v = d.streams[s];
        if (!v.data) continue;
        const uint32_t at = v.instance_divisor ? i / v.instance_divisor * v.stride : 0;
        n.streams[size_t(s)] = {v.data + at, v.instance_divisor ? 0 : v.stride, v.size - at};
      }
      instances.push_back(n);
    }
  }

  void ResetSwapChain(int, int, bool) override {}
  gfx::TextureId CreateTexture(int, int, int, gfx::Format, bool) override { return 1; }
  void DestroyTexture(gfx::TextureId) override {}
  void FillTexture(gfx::TextureId, const gfx::Rect&, uint32_t) override {}
  void UpdateTexture(gfx::TextureId, int, const gfx::Rect&, const void*, uint32_t) override {}
  gfx::TextureId CreateCubeTexture(int, int, gfx::Format) override { return 1; }
  void UpdateCubeTexture(gfx::TextureId, int, int, const gfx::Rect&, const void*, uint32_t) override {}
  gfx::DepthId CreateDepth(int, int, gfx::Format) override { return 1; }
  void DestroyDepth(gfx::DepthId) override {}
  void SetRenderTarget(gfx::TextureId, gfx::DepthId) override {}
  void SetRenderTargets(const gfx::ColorTarget*, gfx::DepthId) override {}
  void StretchRect(gfx::ColorTarget, const gfx::Rect&, gfx::ColorTarget, const gfx::Rect&, bool) override {}
  gfx::ShaderId CreateShader(const hlsl::Program&) override { return 1; }
  void DestroyShader(gfx::ShaderId) override {}
  void Blit(const void*, uint32_t, gfx::Format, const gfx::Rect&, const gfx::Rect&, bool, uint32_t) override {}
  void ReadBack(const gfx::Rect&, void*, uint32_t, gfx::Format) override {}
  void BlitBlend(const void*, uint32_t, const gfx::Rect&, const gfx::Rect&) override {}
  uint32_t StartReadBack(const gfx::Rect&) override { return 1; }
  void FinishReadBack(uint32_t, void*, uint32_t, gfx::Format) override {}
  void BlitFront(const void*, uint32_t, gfx::Format, const gfx::Rect&, const gfx::Rect&) override {}
  void ReadBackFront(const gfx::Rect&, void*, uint32_t, gfx::Format) override {}
  void PresentFront() override {}
  void SetRenderState(uint32_t, uint32_t) override {}
  void SetTextureStageState(uint32_t, uint32_t, uint32_t) override {}
  void SetTexture(uint32_t, gfx::TextureId) override {}
  void SetTransform(uint32_t, const float*) override {}
  void SetViewport(const gfx::Viewport&) override {}
  void SetScissor(const gfx::Rect&) override {}
  void SetMaterial(const gfx::Material&) override {}
  void SetLight(uint32_t, const gfx::Light&) override {}
  void LightEnable(uint32_t, bool) override {}
  void SetClipPlane(uint32_t, const float*) override {}
  void Clear(uint32_t, const gfx::Rect*, uint32_t, uint32_t, float, uint32_t) override {}
  void BeginScene() override {}
  void EndScene() override {}
  void Draw(uint32_t, uint32_t, const void*, uint32_t, uint32_t, const uint16_t*, uint32_t) override {}
  Mapped MapDraw(uint32_t, uint32_t, uint32_t) override { return {}; }
  void DrawMapped(uint32_t, uint32_t) override {}
  void Present() override {}

 private:
  bool at_once_, versions_, rays_;
};

// The guest thread: registers and a stack.
Ctx g_ctx{};
uint32_t g_stack_top = 0;

// A stdcall to a method, as guest code makes it.
uint32_t Call(const char* method, const std::vector<uint32_t>& args) {
  uint32_t sp = g_stack_top - 4 * uint32_t(args.size());
  for (size_t i = 0; i < args.size(); i++) Wr32(sp + 4 * uint32_t(i), args[i]);
  Wr32(sp -= 4, 0x00401000);
  g_ctx.esp = sp;
  hle::CallThunk(g_ctx, hle::ImportThunk("d3d9.dll", std::string("IDirect3DDevice9::") + method));
  return g_ctx.eax;
}

struct Stream {
  uint32_t buffer = 0, length = 0, offset = 0, stride = 0, freq = 1;
  const uint8_t* data = nullptr;  // the buffer's
};

// What the instances of a draw read, from Direct3D 9's rules: a stream with
// INSTANCEDATA | n its element i / n for instance i (past its buffer, which
// Direct3D 9 leaves open: the last that starts in it), others by vertex.
void Expect(const Stream (&streams)[4], bool indexed, Instance base, std::vector<Instance>* out) {
  const bool instanced = indexed && (streams[0].freq & kIndexedData);
  const uint32_t n = instanced ? std::max(streams[0].freq & 0x3FFFFFFFu, 1u) : 1;
  for (uint32_t i = 0; i < n; i++) {
    for (int s = 0; s < 4; s++) {
      const Stream& st = streams[s];
      if (!st.buffer || st.offset >= st.length) continue;
      const uint32_t size = st.length - st.offset;
      if (!instanced || !(st.freq & kInstanceData)) {
        base.streams[size_t(s)] = {st.data + st.offset, st.stride, size};
        continue;
      }
      uint32_t e = i / std::max(st.freq & 0x3FFFFFFFu, 1u);
      while (e * st.stride >= size) e--;
      base.streams[size_t(s)] = {st.data + st.offset + e * st.stride, 0, size - e * st.stride};
    }
    out->push_back(base);
  }
}

}  // namespace

int main() {
  g_proc = new Process;
  g_proc->game.id = "d3d9instancingtest";
  if (!g_proc->mem.Reserve(32)) return 1;
  g_proc->mem.Commit(kThunkBase, kThunkRegionSize, Prot::R);
  g_proc->mem.Commit(kPebVa, 0x1000, Prot::RW);
  g_proc->vm.Init(&g_proc->mem, 0x00010000, kThunkBase);
  InitKernel32State();
  const uint32_t stack = uint32_t(g_proc->vm.Reserve(0, 0x10000));
  g_proc->vm.Commit(stack, 0x10000, Prot::RW);
  const uint32_t scratch = stack;
  g_stack_top = stack + 0x10000 - 0x100;

  // The devices: at once, one at a time, with ray tracing (and the buffer
  // versions it asks for), and with buffer versions alone.
  Recorder* rec[4];
  uint32_t dev[4];
  for (int k = 0; k < 4; k++) {
    auto d = std::make_shared<d3d9::Device>();
    auto r = std::make_unique<Recorder>(k != 1, k >= 2, k == 2);
    rec[k] = r.get();
    d->gfx = std::move(r);
    d->buffer_versions = d->gfx->TracksBufferContents();
    dev[k] = com::Publish(d, 0);
  }

  // Shaders with one input per stream, and their declaration.
  hlsl::Program vp, pp;
  std::string err;
  if (!hlsl::Compile("float4 main(float4 p : POSITION, float4 a : TEXCOORD0, float4 b : TEXCOORD1,"
                     " float4 c : TEXCOORD2) : POSITION { return p + a + b + c; }",
                     {}, "main", "vs_3_0", 0, &vp, &err) ||
      !hlsl::Compile("float4 main() : COLOR0 { return 1; }", {}, "main", "ps_3_0", 0, &pp, &err)) {
    std::printf("FAIL: a shader does not compile: %s\n", err.c_str());
    return 1;
  }
  uint32_t shader[2];
  for (int k = 0; k < 2; k++) {
    auto s = std::make_shared<d3d9::Shader>();
    s->pixel = k == 1;
    s->program = std::make_shared<const hlsl::Program>(k ? pp : vp);
    s->id = 1;
    shader[k] = com::Publish(s, 0);
  }
  const guest::D3DVERTEXELEMENT9 elements[5] = {
      {0, 0, 2, 0, 0, 0}, {1, 0, 3, 0, 5, 0}, {2, 0, 3, 0, 5, 1}, {3, 0, 3, 0, 5, 2}, {0xFF, 0, 17, 0, 0, 0}};
  std::memcpy(GPtr(scratch), elements, sizeof elements);
  Call("CreateVertexDeclaration", {dev[2], scratch, scratch + 64});
  const uint32_t decl = Rd32(scratch + 64);

  std::mt19937 rng(1);
  auto R = [&](uint32_t n) { return uint32_t(rng()) % n; };
  std::vector<Stream> buffers(24);
  for (Stream& b : buffers) {
    b.length = 1 + R(1500);
    Call("CreateVertexBuffer", {dev[2], b.length, 0, 0, 0, scratch, 0});
    b.buffer = Rd32(scratch);
    b.data = static_cast<const uint8_t*>(GPtr(com::As<d3d9::Buffer>(b.buffer)->mem));
  }
  uint32_t ib[2];
  for (uint32_t k = 0; k < 2; k++) {
    Call("CreateIndexBuffer", {dev[2], 4096, 0, k ? d3d9::D3DFMT_INDEX32 : d3d9::D3DFMT_INDEX16, 0, scratch, 0});
    ib[k] = Rd32(scratch);
  }
  for (uint32_t d : dev) {
    Call("SetVertexShader", {d, shader[0]});
    Call("SetPixelShader", {d, shader[1]});
    Call("SetVertexDeclaration", {d, decl});
  }

  Stream streams[4];
  uint32_t index = 0;
  int failed = 0;
  size_t drawn = 0, at_once = 0, split = 0, instances = 0;
  auto each = [&](const char* method, std::vector<uint32_t> args) {
    args.insert(args.begin(), 0);
    for (uint32_t d : dev) args[0] = d, Call(method, args);
  };
  each("SetIndices", {ib[0]});
  for (int step = 0; step < 20000 && failed < 5; step++) {
    for (uint32_t s = 0; s < 4; s++) {
      Stream& st = streams[s];
      if (R(100) < 20) {
        const uint32_t freq = st.freq;
        st = R(12) ? buffers[R(uint32_t(buffers.size()))] : Stream{};
        st.freq = freq;
        st.offset = R(3) ? 0 : R(st.length + 20), st.stride = R(8) ? 4 * R(12) + R(2) * R(4) : 0;
        each("SetStreamSource", {s, st.buffer, st.offset, st.stride});
      }
      if (R(100) < 15) {
        st.freq = R(3) == 0 ? 1 : s == 0 || R(6) == 0 ? kIndexedData | R(40) : kInstanceData | (R(3) ? R(3) : R(60));
        each("SetStreamSourceFreq", {s, st.freq});
      }
    }
    if (R(100) < 5) index = R(2), each("SetIndices", {ib[index]});
    if (R(100) < 30) each("SetRenderState", {R(200), R(3)});
    Instance want;
    want.prim = 1 + R(6), want.primitives = 1 + R(20);
    const uint32_t n = want.prim == 1   ? want.primitives
                       : want.prim == 2 ? want.primitives * 2
                       : want.prim == 3 ? want.primitives + 1
                       : want.prim == 4 ? want.primitives * 3
                                        : want.primitives + 2;
    const bool indexed = R(10) != 0;
    if (indexed) {
      const uint32_t first = R(200);
      want.base_vertex = int32_t(R(50)), want.min_index = R(10), want.vertex_count = 1 + R(50);
      want.index_size = index ? 4 : 2;
      want.indices = static_cast<const uint8_t*>(GPtr(com::As<d3d9::Buffer>(ib[index])->mem)) + first * want.index_size;
      each("DrawIndexedPrimitive",
           {want.prim, uint32_t(want.base_vertex), want.min_index, want.vertex_count, first, want.primitives});
    } else {
      want.base_vertex = int32_t(R(50)), want.vertex_count = n, want.index_size = 2;
      each("DrawPrimitive", {want.prim, uint32_t(want.base_vertex), want.primitives});
    }
    std::vector<Instance> expected;
    Expect(streams, indexed, want, &expected);
    for (int k = 0; k < 4; k++) {
      const char* const names[4] = {"at once", "one at a time", "with ray tracing", "with buffer versions"};
      if (rec[k]->instances != expected) {
        std::printf("FAIL step %d, %s: %zu instances in %zu draws, expected %zu instances\n", step, names[k],
                    rec[k]->instances.size(), rec[k]->draws, expected.size());
        failed++;
      }
      // One at a time: a draw per instance, unless they can be drawn at once.
      // Buffer versions alone make no difference to that.
      if (k == 3 ? rec[k]->draws != rec[0]->draws : rec[k]->draws != expected.size() && (k || rec[k]->draws != 1)) {
        std::printf("FAIL step %d, %s: %zu draws for %zu instances\n", step, names[k], rec[k]->draws, expected.size());
        failed++;
      }
      // The state that changed, once.
      if (rec[k]->states != rec[1]->states) {
        std::printf("FAIL step %d, %s: %zu states, expected %zu\n", step, names[k], rec[k]->states, rec[1]->states);
        failed++;
      }
    }
    drawn++, instances += expected.size();
    if (expected.size() > 1) (rec[0]->draws == 1 ? at_once : split)++;
    for (Recorder* r : rec) r->instances.clear(), r->draws = 0, r->states = 0;
  }
  // Both ways must have come up.
  if (!at_once || !split) std::printf("FAIL: %zu draws at once, %zu not\n", at_once, split), failed++;
  if (failed) return 1;
  std::printf("ok: %zu draws of %zu instances; of the instanced ones %zu at once, %zu not (a buffer too short)\n",
              drawn, instances, at_once, split);
  return 0;
}
