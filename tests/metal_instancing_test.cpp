// Hardware instancing through the Metal device (ShaderDraw::instance_count
// and VertexStream::instance_divisor): draws 4 instances of a quad in one
// DrawShader call (both indexed and non-indexed, and with base_vertex != 0),
// with stream 1 using instance_divisor = 1 (per-instance position offset)
// and stream 2 using instance_divisor = 2 (shared colour per pair of
// instances), and reads back the render target to verify every quadrant.
// Then random draws of instances, each frame drawn twice: at once, and one
// instance at a time as front ends draw them for a device that cannot
// (streams of stride 0 at the instance's element). Every pixel must be the
// same: blended in order, tested against the depth and stencil the
// instances before left, with vertices and indices of every kind. And no
// vertex shader but the variant made for such draws reads the instance id:
// each draw of one that does costs more.
//
//   metal_instancing_test   (skipped, exit 77, without a Metal device
//                            or a window)

#include <SDL3/SDL.h>
#include <sys/mman.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "runtime/gfx/device.h"
#include "runtime/gfx/metal_prelude.h"
#include "runtime/hlsl/hlsl.h"

namespace {

using namespace recomp::gfx;
namespace hlsl = recomp::hlsl;

constexpr int kW = 256, kH = 256;
constexpr uint32_t kD3DPT_TRIANGLELIST = 4;
constexpr uint32_t kD3DDECLTYPE_FLOAT2 = 1;
constexpr uint32_t kD3DDECLTYPE_FLOAT4 = 3;
int g_failed = 0;

void CheckPixel(const char* what, const std::vector<uint32_t>& px, int x, int y, uint32_t want_rgb) {
  const uint32_t got = px[size_t(y) * kW + size_t(x)] & 0xFFFFFFu;
  if (got != want_rgb) {
    std::printf("FAIL %s at (%d,%d): got %06X, expected %06X\n", what, x, y, got, want_rgb);
    g_failed++;
  }
}

void VerifyQuadrants(const char* what, Device& d, TextureId rt) {
  std::vector<uint32_t> px(size_t(kW) * kH, 0x00ABCDEF);
  d.SetRenderTarget(rt, 0);
  d.ReadBack({0, 0, kW, kH}, px.data(), uint32_t(kW) * 4, Format::A8R8G8B8);
  d.SetRenderTarget(0, 0);
  // Instance 0: (-0.5, +0.5) -> screen (64, 64), color[0] = red
  CheckPixel(what, px, 64, 64, 0xFF0000);
  // Instance 1: (+0.5, +0.5) -> screen (192, 64), color[0] = red (divisor 2)
  CheckPixel(what, px, 192, 64, 0xFF0000);
  // Instance 2: (-0.5, -0.5) -> screen (64, 192), color[1] = green (divisor 2)
  CheckPixel(what, px, 64, 192, 0x00FF00);
  // Instance 3: (+0.5, -0.5) -> screen (192, 192), color[1] = green (divisor 2)
  CheckPixel(what, px, 192, 192, 0x00FF00);
  // Center background untouched: black
  CheckPixel(what, px, 128, 128, 0x000000);
}

// Random draws of instances: stream 0 the vertices (position FLOAT3), 1 and
// 2 the instances' (place FLOAT4: offset, depth, size; colour FLOAT4).
class RandomDraws {
 public:
  RandomDraws(Device& d, const hlsl::Program& program, ShaderId ps) : d_(d), program_(program), ps_(ps) {
    target_ = d.CreateTexture(kW, kH, 1, Format::A8R8G8B8, true);
    d.CreateDepthTexture(kW, kH, &depth_);
    shared_ = static_cast<uint8_t*>(mmap(nullptr, kShared, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0));
    maps_ = shared_ != MAP_FAILED && d.SharesMemory() && d.MapSharedMemory(shared_, kShared);
    for (const hlsl::Semantic& in : program.inputs)
      inputs_.push_back(in.usage == hlsl::kPosition   ? VertexInput{0, 0, 2}
                        : in.usage == hlsl::kTexcoord ? VertexInput{1, 0, 3}
                                                      : VertexInput{2, 0, 3});
  }

  void Frame(ShaderId vs) {
    struct Batch {
      ShaderDraw draw;
      std::vector<std::vector<uint8_t>> memory;
      std::vector<std::array<uint32_t, 2>> states;
    };
    std::vector<Batch> batches(1 + R(4));
    size_t used = 0;
    for (Batch& b : batches) {
      const bool in_place = maps_ && R(2);
      auto memory = [&](size_t bytes) {
        if (in_place && used + bytes <= kShared) {
          uint8_t* p = shared_ + used;
          used += (bytes + 15) & ~size_t(15);
          return p;
        }
        return b.memory.emplace_back(bytes).data();
      };
      ShaderDraw& sd = b.draw;
      sd.vs = vs, sd.ps = ps_, sd.vs_program = &program_, sd.instanced = true;
      sd.inputs = inputs_.data(), sd.input_count = uint32_t(inputs_.size());
      sd.prim = 4 + R(3), sd.primitives = 1 + R(12);  // a list, strip or fan
      sd.instance_count = R(8) ? 2 + R(40) : 1;
      const uint32_t n = sd.prim == 4 ? sd.primitives * 3 : sd.primitives + 2;
      const bool indexed = R(6);
      sd.base_vertex = int32_t(R(6)), sd.min_index = indexed ? R(5) : 0, sd.vertex_count = indexed ? 3 + R(30) : n;
      const uint32_t vertices = uint32_t(sd.base_vertex) + sd.min_index + sd.vertex_count;
      if (indexed) {
        sd.index_size = 2 + 2 * R(2);
        const uint32_t skip = R(4);  // (not always on 4 bytes)
        uint8_t* p = memory(size_t(n + skip) * sd.index_size) + size_t(skip) * sd.index_size;
        for (uint32_t i = 0; i < n; i++) {
          const uint32_t v = sd.min_index + R(sd.vertex_count);
          std::memcpy(p + size_t(i) * sd.index_size, &v, sd.index_size);
        }
        sd.indices = p;
      }
      auto stream = [&](int s, uint32_t elements, uint32_t floats, uint32_t stride, float low) {
        const uint32_t size = (elements - 1) * stride + floats * 4;
        uint8_t* p = memory(size);
        for (uint32_t i = 0; i < elements; i++)
          for (uint32_t f = 0; f < floats; f++) {
            const float v = low + (1 - low) * float(R(1001)) / 1000.0f;
            std::memcpy(p + size_t(i) * stride + f * 4, &v, 4);
          }
        sd.streams[s].data = p, sd.streams[s].size = size, sd.streams[s].stride = stride;
      };
      stream(0, vertices, 3, 12 + 4 * R(3), -1);
      for (int s = 1; s <= 2; s++) {
        // (Strides of 0, and shorter than an element, too.)
        static const uint32_t kStrides[] = {16, 16, 20, 32, 12, 8, 0}, kDivisors[] = {1, 1, 1, 2, 3, 7, 100};
        const uint32_t divisor = kDivisors[R(7)];
        stream(s, (sd.instance_count - 1) / divisor + 1 + R(2), 4, kStrides[R(7)], s == 1 ? -1 : 0);
        sd.streams[s].instance_divisor = divisor;
      }
      const uint32_t blend = R(4) != 0, stencil = R(2);
      b.states = {{{7, R(4) != 0}},   {{14, 1}},          {{23, 1 + R(8)}},  {{22, 1 + R(3)}}, {{15, 0}},
                  {{168, 15}},        {{27, blend}},      {{19, 1 + R(11)}}, {{20, 1 + R(11)}}, {{171, 1 + R(5)}},
                  {{52, stencil}},    {{53, 1 + R(8)}},   {{54, 1 + R(8)}},  {{55, 1 + R(8)}},  {{56, 1 + R(8)}},
                  {{57, R(4)}},       {{58, 0xFF}},       {{59, 0xFF}},      {{193, uint32_t(rng_())}}};
      draws_++, in_place_ += in_place, instances_ += sd.instance_count;
    }
    std::vector<uint32_t> px[2];
    for (int way = 0; way < 2; way++) {
      d_.SetRenderTarget(target_, depth_);
      const Viewport vp{0, 0, uint32_t(kW), uint32_t(kH), 0.0f, 1.0f};
      d_.SetViewport(vp);
      d_.Clear(0, nullptr, 7, 0xFF203040, 1.0f, 0);
      for (const Batch& b : batches) {
        ShaderDraw sd = b.draw;
        sd.states = reinterpret_cast<const uint32_t(*)[2]>(b.states.data()), sd.state_count = uint32_t(b.states.size());
        if (way == 0) {
          d_.DrawShader(sd);
          continue;
        }
        sd.instance_count = 1, sd.vs_program = nullptr;
        for (uint32_t i = 0; i < b.draw.instance_count; i++) {
          for (int s = 1; s <= 2; s++) {
            const VertexStream& all = b.draw.streams[s];
            const uint32_t at = i / all.instance_divisor * all.stride;
            sd.streams[s] = {all.data + at, all.size - at, 0};
          }
          d_.DrawShader(sd);
          sd.states = nullptr, sd.state_count = 0;
        }
      }
      px[way].resize(size_t(kW) * kH);
      d_.ReadBack({0, 0, kW, kH}, px[way].data(), uint32_t(kW) * 4, Format::A8R8G8B8);
      d_.SetRenderTarget(0, 0);
      d_.Present();
    }
    size_t differ = 0;
    for (size_t i = 0; i < px[0].size(); i++) {
      differ += px[0][i] != px[1][i];
      drawn_ += px[1][i] != 0xFF203040;
    }
    if (differ && g_failed++ < 5) std::printf("FAIL random draws, frame %zu: %zu pixels differ\n", frames_, differ);
    frames_++;
  }

  void Report() const {
    std::printf("%zu random frames: %zu draws (%zu with vertices in place) of %zu instances, %zu pixels drawn\n",
                frames_, draws_, in_place_, instances_, drawn_);
    if (!drawn_) g_failed++;
  }

 private:
  static constexpr size_t kShared = 1 << 20;
  uint32_t R(uint32_t n) { return uint32_t(rng_()) % n; }

  Device& d_;
  const hlsl::Program& program_;
  ShaderId ps_;
  TextureId target_ = 0;
  DepthId depth_ = 0;
  uint8_t* shared_ = nullptr;
  bool maps_ = false;
  std::vector<VertexInput> inputs_;
  std::mt19937 rng_{1};
  size_t frames_ = 0, draws_ = 0, in_place_ = 0, instances_ = 0, drawn_ = 0;
};

}  // namespace

int main() {
  if (MetalShaderPrelude(hlsl::Stage::Vertex).find("gl_InstanceIndex") != std::string::npos ||
      MetalInstancedPrelude().find("gl_InstanceIndex") == std::string::npos) {
    std::printf("FAIL: the instance id is for the variant of draws with instances only\n");
    return 1;
  }
  SDL_SetHint(SDL_HINT_MAC_BACKGROUND_APP, "1");
  if (!SDL_Init(SDL_INIT_VIDEO)) {
    std::printf("no video: skipped (%s)\n", SDL_GetError());
    return 77;
  }
  SDL_Window* win =
      SDL_CreateWindow("metal_instancing_test", 64, 64, SDL_WINDOW_HIDDEN | SDL_WINDOW_METAL);
  if (!win) {
    std::printf("no window: skipped (%s)\n", SDL_GetError());
    return 77;
  }
  {
    std::unique_ptr<Device> d = CreateMetalDevice(win);
    if (!d) {
      std::printf("no Metal device: skipped\n");
      return 77;
    }
    d->ResetSwapChain(64, 64, false);
    if (!d->HasHardwareInstancing()) {
      std::printf("FAIL: MetalDevice::HasHardwareInstancing() returned false\n");
      return 1;
    }

    const char* kVsSrc = R"(
struct VSIn {
  float2 pos : POSITION0;
  float2 off : TEXCOORD0;
  float4 col : COLOR0;
};
struct VSOut {
  float4 pos : POSITION0;
  float4 col : COLOR0;
};
VSOut main(VSIn v) {
  VSOut o;
  o.pos = float4(v.pos + v.off, 0.0, 1.0);
  o.col = v.col;
  return o;
}
)";
    const char* kPsSrc = R"(
struct PSIn {
  float4 col : COLOR0;
};
float4 main(PSIn p) : COLOR0 {
  return p.col;
}
)";

    hlsl::Program vs_prog, ps_prog;
    std::string err;
    if (!hlsl::Compile(kVsSrc, {}, "main", "vs_3_0", 0, &vs_prog, &err)) {
      std::printf("FAIL vs compile: %s\n", err.c_str());
      return 1;
    }
    if (!hlsl::Compile(kPsSrc, {}, "main", "ps_3_0", 0, &ps_prog, &err)) {
      std::printf("FAIL ps compile: %s\n", err.c_str());
      return 1;
    }
    const ShaderId vs = d->CreateShader(vs_prog);
    const ShaderId ps = d->CreateShader(ps_prog);
    if (!vs || !ps) {
      std::printf("FAIL CreateShader\n");
      return 1;
    }

    // Build VertexInput mapping matching vs_prog.inputs order.
    std::vector<VertexInput> inputs(vs_prog.inputs.size());
    for (size_t i = 0; i < vs_prog.inputs.size(); i++) {
      const auto& sem = vs_prog.inputs[i];
      if (sem.usage == hlsl::kPosition) {
        inputs[i] = {0, 0, kD3DDECLTYPE_FLOAT2};
      } else if (sem.usage == hlsl::kTexcoord) {
        inputs[i] = {1, 0, kD3DDECLTYPE_FLOAT2};
      } else if (sem.usage == hlsl::kColor) {
        inputs[i] = {2, 0, kD3DDECLTYPE_FLOAT4};
      }
    }

    // Stream 0: base_vertex padding (2 dummy verts) + 4 corners of a 0.4x0.4 quad.
    const float quad_verts[] = {
        9.0f,  9.0f,   9.0f,  9.0f,   // dummy verts for base_vertex=2 test
        -0.2f, -0.2f,  0.2f,  -0.2f,  // v0, v1
        0.2f,  0.2f,   -0.2f, 0.2f,   // v2, v3
    };
    const uint16_t quad_idx[] = {0, 1, 2, 0, 2, 3};

    // Non-indexed quad (6 verts).
    const float quad_nonidx[] = {
        -0.2f, -0.2f, 0.2f, -0.2f, 0.2f,  0.2f,
        -0.2f, -0.2f, 0.2f, 0.2f,  -0.2f, 0.2f,
    };

    // Stream 1 (divisor 1): 4 quadrant centers.
    const float offsets[] = {
        -0.5f, 0.5f,   // instance 0: top-left
        0.5f,  0.5f,   // instance 1: top-right
        -0.5f, -0.5f,  // instance 2: bottom-left
        0.5f,  -0.5f,  // instance 3: bottom-right
    };

    // Stream 2 (divisor 2): 2 colours shared across 4 instances.
    const float colors[] = {
        1.0f, 0.0f, 0.0f, 1.0f,  // instances 0, 1: red
        0.0f, 1.0f, 0.0f, 1.0f,  // instances 2, 3: green
    };

    const TextureId rt = d->CreateTexture(kW, kH, 1, Format::A8R8G8B8, true);
    const Viewport vp{0, 0, uint32_t(kW), uint32_t(kH), 0.0f, 1.0f};
    const uint32_t states[][2] = {
        {7, 0},   // ZENABLE = FALSE
        {22, 1},  // CULLMODE = NONE
        {27, 0},  // ALPHABLENDENABLE = FALSE
        {15, 0},  // ALPHATESTENABLE = FALSE
        {168, 0xF},  // COLORWRITEENABLE = RGBA
    };

    auto make_base_draw = [&]() {
      ShaderDraw sd;
      sd.vs = vs;
      sd.ps = ps;
      sd.vs_program = &vs_prog;
      sd.prim = kD3DPT_TRIANGLELIST;
      sd.primitives = 2;
      sd.inputs = inputs.data();
      sd.input_count = uint32_t(inputs.size());
      sd.instanced = true;
      sd.instance_count = 4;
      sd.streams[1].data = reinterpret_cast<const uint8_t*>(offsets);
      sd.streams[1].size = sizeof(offsets);
      sd.streams[1].stride = 8;
      sd.streams[1].instance_divisor = 1;
      sd.streams[2].data = reinterpret_cast<const uint8_t*>(colors);
      sd.streams[2].size = sizeof(colors);
      sd.streams[2].stride = 16;
      sd.streams[2].instance_divisor = 2;
      sd.states = states;
      sd.state_count = uint32_t(sizeof(states) / sizeof(states[0]));
      sd.viewport = &vp;
      return sd;
    };

    // Case 1: Indexed draw with base_vertex = 2, divisor 1 & divisor 2.
    d->SetRenderTarget(rt, 0);
    d->SetViewport(vp);
    d->Clear(0, nullptr, 1, 0xFF000000, 1.0f, 0);
    {
      ShaderDraw sd = make_base_draw();
      sd.streams[0].data = reinterpret_cast<const uint8_t*>(quad_verts);
      sd.streams[0].size = sizeof(quad_verts);
      sd.streams[0].stride = 8;
      sd.base_vertex = 2;
      sd.min_index = 0;
      sd.vertex_count = 4;
      sd.indices = quad_idx;
      sd.index_size = 2;
      d->DrawShader(sd);
    }
    VerifyQuadrants("indexed instanced (base_vertex=2, div=1&2)", *d, rt);

    // Case 2: Non-indexed draw, divisor 1 & divisor 2.
    d->SetRenderTarget(rt, 0);
    d->SetViewport(vp);
    d->Clear(0, nullptr, 1, 0xFF000000, 1.0f, 0);
    {
      ShaderDraw sd = make_base_draw();
      sd.streams[0].data = reinterpret_cast<const uint8_t*>(quad_nonidx);
      sd.streams[0].size = sizeof(quad_nonidx);
      sd.streams[0].stride = 8;
      sd.base_vertex = 0;
      sd.vertex_count = 6;
      sd.indices = nullptr;
      d->DrawShader(sd);
    }
    VerifyQuadrants("non-indexed instanced (div=1&2)", *d, rt);

    // Random draws (their shader: a triangle of its own place, depth, size
    // and colour for each instance).
    hlsl::Program place;
    if (!hlsl::Compile(R"(
struct VSIn { float3 pos : POSITION0; float4 place : TEXCOORD0; float4 col : COLOR0; };
struct VSOut { float4 pos : POSITION0; float4 col : COLOR0; };
VSOut main(VSIn v) {
  VSOut o;
  o.pos = float4(v.pos.xy * v.place.w * 0.5 + v.place.xy, saturate(v.pos.z * 0.2 + v.place.z), 1.0);
  o.col = v.col;
  return o;
}
)",
                       {}, "main", "vs_3_0", 0, &place, &err)) {
      std::printf("FAIL vs compile: %s\n", err.c_str());
      return 1;
    }
    RandomDraws random(*d, place, ps);
    for (int round = 0; round < 2; round++) {  // (the second with the shader made anew)
      const ShaderId place_vs = d->CreateShader(place);
      for (int i = 0; i < 75; i++) random.Frame(place_vs);
      d->DestroyShader(place_vs);
    }
    random.Report();

    d->DestroyShader(vs);
    d->DestroyShader(ps);
    d->DestroyTexture(rt);
  }
  SDL_DestroyWindow(win);
  SDL_Quit();
  if (g_failed) return 1;
  std::printf("ok\n");
  return 0;
}
