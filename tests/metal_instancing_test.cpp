// Hardware instancing through the Metal device (ShaderDraw::instance_count
// and VertexStream::instance_divisor): draws 4 instances of a quad in one
// DrawShader call (both indexed and non-indexed, and with base_vertex != 0),
// with stream 1 using instance_divisor = 1 (per-instance position offset)
// and stream 2 using instance_divisor = 2 (shared colour per pair of
// instances), and reads back the render target to verify every quadrant.
//
//   metal_instancing_test   (skipped, exit 77, without a Metal device
//                            or a window)

#include <SDL3/SDL.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "runtime/gfx/device.h"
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

}  // namespace

int main() {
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

    // Micro-benchmark: 200 instances x 200 batches: hardware instancing vs CPU loop.
    constexpr uint32_t kInst = 200;
    constexpr int kBatches = 200;
    std::vector<float> big_off(kInst * 2, 0.0f);
    std::vector<float> big_col(kInst * 4, 1.0f);
    d->SetRenderTarget(rt, 0);
    d->SetViewport(vp);
    auto t0 = std::chrono::steady_clock::now();
    for (int b = 0; b < kBatches; b++) {
      ShaderDraw sd = make_base_draw();
      sd.streams[0].data = reinterpret_cast<const uint8_t*>(quad_verts);
      sd.streams[0].size = sizeof(quad_verts);
      sd.streams[0].stride = 8;
      sd.streams[1].data = reinterpret_cast<const uint8_t*>(big_off.data());
      sd.streams[1].size = uint32_t(big_off.size() * sizeof(float));
      sd.streams[1].instance_divisor = 1;
      sd.streams[2].data = reinterpret_cast<const uint8_t*>(big_col.data());
      sd.streams[2].size = uint32_t(big_col.size() * sizeof(float));
      sd.streams[2].instance_divisor = 1;
      sd.base_vertex = 2;
      sd.vertex_count = 4;
      sd.indices = quad_idx;
      sd.index_size = 2;
      sd.instance_count = kInst;
      d->DrawShader(sd);
    }
    auto t1 = std::chrono::steady_clock::now();
    for (int b = 0; b < kBatches; b++) {
      for (uint32_t i = 0; i < kInst; i++) {
        ShaderDraw sd = make_base_draw();
        sd.streams[0].data = reinterpret_cast<const uint8_t*>(quad_verts);
        sd.streams[0].size = sizeof(quad_verts);
        sd.streams[0].stride = 8;
        sd.streams[1].data = reinterpret_cast<const uint8_t*>(big_off.data() + i * 2);
        sd.streams[1].size = 8;
        sd.streams[1].stride = 0;
        sd.streams[1].instance_divisor = 0;
        sd.streams[2].data = reinterpret_cast<const uint8_t*>(big_col.data() + i * 4);
        sd.streams[2].size = 16;
        sd.streams[2].stride = 0;
        sd.streams[2].instance_divisor = 0;
        sd.base_vertex = 2;
        sd.vertex_count = 4;
        sd.indices = quad_idx;
        sd.index_size = 2;
        sd.instance_count = 1;
        d->DrawShader(sd);
      }
    }
    auto t2 = std::chrono::steady_clock::now();
    const double hw_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double cpu_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::printf("instancing bench (%u instances x %d batches): hw=%.2f ms, cpu_loop=%.2f ms (%.1fx speedup)\n",
                kInst, kBatches, hw_ms, cpu_ms, cpu_ms / (hw_ms > 0.001 ? hw_ms : 0.001));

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
