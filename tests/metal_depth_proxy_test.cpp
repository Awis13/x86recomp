// Regression test for stale DepthProxy when a scaled depth buffer is written
// after an earlier proxy pass (e.g., start-of-frame Clear on full-res
// backbuffer + scaled depth, followed by internal-res G-buffer writes, then a
// full-res pass testing depth against the scaled depth buffer).
//
//   metal_depth_proxy_test   (skipped, exit 77, without a Metal device
//                             or a window)

#include <SDL3/SDL.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "runtime/gfx/device.h"
#include "runtime/hlsl/hlsl.h"

namespace {

using namespace recomp::gfx;
namespace hlsl = recomp::hlsl;

constexpr int kW = 192, kH = 108;
constexpr uint32_t kD3DPT_TRIANGLELIST = 4;
constexpr uint32_t kD3DDECLTYPE_FLOAT3 = 2;
constexpr uint32_t kD3DDECLTYPE_FLOAT4 = 3;

struct Vert {
  float x, y, z;
  float r, g, b, a;
};

void DrawQuad(Device& d, ShaderId vs, ShaderId ps, float x0, float y0, float x1, float y1, float z, float r, float g,
              float b) {
  const Vert verts[6] = {
      {x0, y1, z, r, g, b, 1.0f}, {x1, y1, z, r, g, b, 1.0f}, {x1, y0, z, r, g, b, 1.0f},
      {x0, y1, z, r, g, b, 1.0f}, {x1, y0, z, r, g, b, 1.0f}, {x0, y0, z, r, g, b, 1.0f},
  };
  const VertexInput inputs[2] = {
      {0, 0, kD3DDECLTYPE_FLOAT3},
      {0, 12, kD3DDECLTYPE_FLOAT4},
  };
  ShaderDraw sd{};
  sd.vs = vs;
  sd.ps = ps;
  sd.prim = kD3DPT_TRIANGLELIST;
  sd.primitives = 2;
  sd.vertex_count = 6;
  sd.streams[0].data = reinterpret_cast<const uint8_t*>(verts);
  sd.streams[0].size = sizeof verts;
  sd.streams[0].stride = sizeof(Vert);
  sd.inputs = inputs;
  sd.input_count = 2;
  d.DrawShader(sd);
}

}  // namespace

int main() {
  setenv("RECOMP_UPSCALER", "bilinear", 1);
  setenv("RECOMP_RENDER_SCALE", "0.67", 1);
  SDL_SetHint(SDL_HINT_MAC_BACKGROUND_APP, "1");
  if (!SDL_Init(SDL_INIT_VIDEO)) {
    std::printf("no video: skipped (%s)\n", SDL_GetError());
    return 77;
  }
  SDL_Window* win =
      SDL_CreateWindow("metal_depth_proxy_test", kW, kH, SDL_WINDOW_HIDDEN | SDL_WINDOW_METAL);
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
    d->ResetSwapChain(kW, kH, false);

    const char* kVsSrc = R"(
struct VSIn {
  float3 pos : POSITION0;
  float4 col : COLOR0;
};
struct VSOut {
  float4 pos : POSITION0;
  float4 col : COLOR0;
};
VSOut main(VSIn v) {
  VSOut o;
  o.pos = float4(v.pos, 1.0);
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
    if (!hlsl::Compile(kVsSrc, {}, "main", "vs_3_0", 0, &vs_prog, &err) ||
        !hlsl::Compile(kPsSrc, {}, "main", "ps_3_0", 0, &ps_prog, &err)) {
      std::printf("FAIL compile: %s\n", err.c_str());
      return 1;
    }
    const ShaderId vs = d->CreateShader(vs_prog);
    const ShaderId ps = d->CreateShader(ps_prog);

    const TextureId scene_rt = d->CreateTexture(kW, kH, 1, Format::A8R8G8B8, true);
    const DepthId scene_depth = d->CreateDepth(kW, kH, Format::D24S8);

    // 1. Start-of-frame Clear on full-res backbuffer (0) + scaled depth:
    //    triggers DepthProxy BEFORE the G-buffer writes scene_depth.
    d->SetRenderTarget(0, scene_depth);
    d->SetViewport({0, 0, uint32_t(kW), uint32_t(kH), 0.0f, 1.0f});
    d->Clear(0, nullptr, 7, 0xFF0000FF, 1.0f, 0);

    // 2. Scene pass on scaled scene_rt + scaled scene_depth:
    //    draws a solid near green wall at z = 0.25 in the center [-0.5, 0.5].
    d->SetRenderTarget(scene_rt, scene_depth);
    d->SetViewport({0, 0, uint32_t(kW), uint32_t(kH), 0.0f, 1.0f});
    d->Clear(0, nullptr, 7, 0xFF000000, 1.0f, 0);
    d->SetRenderState(7, 1);   // D3DRS_ZENABLE = TRUE
    d->SetRenderState(14, 1);  // D3DRS_ZWRITEENABLE = TRUE
    d->SetRenderState(23, 4);  // D3DRS_ZFUNC = D3DCMP_LESSEQUAL
    d->SetRenderState(22, 1);  // D3DRS_CULLMODE = NONE
    DrawQuad(*d, vs, ps, -0.5f, -0.5f, 0.5f, 0.5f, 0.25f, 0.0f, 1.0f, 0.0f);

    // 3. Full-viewport composite draw to backbuffer (sets composited_ = true),
    //    painting background blue without touching depth.
    d->SetRenderTarget(0, scene_depth);
    d->SetViewport({0, 0, uint32_t(kW), uint32_t(kH), 0.0f, 1.0f});
    d->SetRenderState(7, 0);   // D3DRS_ZENABLE = FALSE
    d->SetRenderState(14, 0);  // D3DRS_ZWRITEENABLE = FALSE
    DrawQuad(*d, vs, ps, -1.0f, -1.0f, 1.0f, 1.0f, 0.9f, 0.0f, 0.0f, 1.0f);

    // 4. Post-composite full-res 3D draw on backbuffer + scaled scene_depth:
    //    draws a far red quad at z = 0.75 across the whole screen with depth test.
    //    DepthProxy MUST refresh from Step 2's scene_depth so the center is occluded!
    d->SetRenderState(7, 1);   // D3DRS_ZENABLE = TRUE
    d->SetRenderState(14, 0);  // D3DRS_ZWRITEENABLE = FALSE
    d->SetRenderState(23, 4);  // D3DRS_ZFUNC = D3DCMP_LESSEQUAL
    DrawQuad(*d, vs, ps, -1.0f, -1.0f, 1.0f, 1.0f, 0.75f, 1.0f, 0.0f, 0.0f);

    std::vector<uint32_t> px(size_t(kW) * kH, 0);
    d->ReadBack({0, 0, kW, kH}, px.data(), uint32_t(kW) * 4, Format::A8R8G8B8);

    const uint32_t center = px[size_t(kH / 2) * kW + size_t(kW / 2)] & 0xFFFFFFu;
    const uint32_t corner = px[size_t(8) * kW + size_t(8)] & 0xFFFFFFu;
    std::printf("center=%06X (want blue 0000FF, occluded), corner=%06X (want red FF0000, visible)\n", center, corner);
    if (center != 0x0000FFu) {
      std::printf("FAIL: far red quad bled through near wall in DepthProxy (stale depth proxy!)\n");
      failed++;
    }
    if (corner != 0xFF0000u) {
      std::printf("FAIL: far red quad was unexpectedly occluded outside near wall\n");
      failed++;
    }

    d->DestroyDepth(scene_depth);
    d->DestroyTexture(scene_rt);
    d->DestroyShader(ps);
    d->DestroyShader(vs);
  }
  SDL_DestroyWindow(win);
  SDL_Quit();
  if (failed) return 1;
  std::printf("ok\n");
  return 0;
}
