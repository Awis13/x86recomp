// The full-size copy of the scene's depth buffer (DepthProxy in
// gfx/metal_device.mm) through the Metal device itself, with a hidden
// window: the scene at an internal resolution below the back buffer's,
// then draws to the back buffer that are tested against the scene's depth.
// The copy has to hold what the scene drew, also where the frame started
// with a clear of the back buffer with the scene's depth buffer bound,
// which wants the copy before there is a scene; and what was drawn into
// the copy has to stay there while nothing writes the scene's depth.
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
int g_failed = 0;

struct Vert {
  float x, y, z;
  float r, g, b, a;
};

struct Quad {
  float x0, y0, x1, y1, z;  // in clip space
  float r, g, b;
};

void Draw(Device& d, ShaderId vs, ShaderId ps, const Quad& q, bool test, bool write) {
  const Vert v[6] = {
      {q.x0, q.y1, q.z, q.r, q.g, q.b, 1}, {q.x1, q.y1, q.z, q.r, q.g, q.b, 1}, {q.x1, q.y0, q.z, q.r, q.g, q.b, 1},
      {q.x0, q.y1, q.z, q.r, q.g, q.b, 1}, {q.x1, q.y0, q.z, q.r, q.g, q.b, 1}, {q.x0, q.y0, q.z, q.r, q.g, q.b, 1},
  };
  const VertexInput inputs[2] = {{0, 0, 2 /* FLOAT3 */}, {0, 12, 3 /* FLOAT4 */}};
  d.SetRenderState(7, test);    // ZENABLE
  d.SetRenderState(14, write);  // ZWRITEENABLE
  d.SetRenderState(23, 4);      // ZFUNC: LESSEQUAL
  d.SetRenderState(22, 1);      // CULLMODE: NONE
  ShaderDraw sd{};
  sd.vs = vs;
  sd.ps = ps;
  sd.prim = 4;  // TRIANGLELIST
  sd.primitives = 2;
  sd.vertex_count = 6;
  sd.streams[0].data = reinterpret_cast<const uint8_t*>(v);
  sd.streams[0].size = sizeof v;
  sd.streams[0].stride = sizeof(Vert);
  sd.inputs = inputs;
  sd.input_count = 2;
  d.DrawShader(sd);
}

void Bind(Device& d, TextureId color, DepthId depth) {
  d.SetRenderTarget(color, depth);
  d.SetViewport({0, 0, uint32_t(kW), uint32_t(kH), 0.0f, 1.0f});
}

void Expect(const char* what, const std::vector<uint32_t>& px, int x, int y, uint32_t rgb) {
  const uint32_t got = px[size_t(y) * kW + size_t(x)] & 0xFFFFFF;
  std::printf("%s %s: %06X, %06X expected\n", got == rgb ? "ok  " : "FAIL", what, unsigned(got), unsigned(rgb));
  g_failed += got != rgb;
}

constexpr const char* kVs = R"(
struct V { float4 pos : POSITION0; float4 col : COLOR0; };
V main(float3 pos : POSITION0, float4 col : COLOR0) {
  V o;
  o.pos = float4(pos, 1.0);
  o.col = col;
  return o;
}
)";
constexpr const char* kPs = "float4 main(float4 col : COLOR0) : COLOR0 { return col; }";

}  // namespace

int main() {
  setenv("RECOMP_UPSCALER", "bilinear", 1);
  setenv("RECOMP_RENDER_SCALE", "0.67", 1);
  SDL_SetHint(SDL_HINT_MAC_BACKGROUND_APP, "1");
  if (!SDL_Init(SDL_INIT_VIDEO)) {
    std::printf("no video: skipped (%s)\n", SDL_GetError());
    return 77;
  }
  SDL_Window* win = SDL_CreateWindow("metal_depth_proxy_test", kW, kH, SDL_WINDOW_HIDDEN | SDL_WINDOW_METAL);
  if (!win) {
    std::printf("no window: skipped (%s)\n", SDL_GetError());
    return 77;
  }
  {
    std::unique_ptr<Device> dev = CreateMetalDevice(win);
    if (!dev) {
      std::printf("no Metal device: skipped\n");
      return 77;
    }
    Device& d = *dev;
    d.ResetSwapChain(kW, kH, false);
    hlsl::Program vp, pp;
    std::string err;
    if (!hlsl::Compile(kVs, {}, "main", "vs_3_0", 0, &vp, &err) ||
        !hlsl::Compile(kPs, {}, "main", "ps_3_0", 0, &pp, &err)) {
      std::printf("FAIL compile: %s\n", err.c_str());
      return 1;
    }
    const ShaderId vs = d.CreateShader(vp), ps = d.CreateShader(pp);
    const TextureId scene = d.CreateTexture(kW, kH, 1, Format::A8R8G8B8, true);
    const DepthId depth = d.CreateDepth(kW, kH, Format::D24S8);

    // The frame starts with a clear of the back buffer, the scene's depth
    // buffer bound.
    Bind(d, 0, depth);
    d.Clear(0, nullptr, 7, 0xFF0000FF, 1.0f, 0);
    // The scene: a near wall in its middle.
    Bind(d, scene, depth);
    d.Clear(0, nullptr, 7, 0xFF000000, 1.0f, 0);
    Draw(d, vs, ps, {-0.5f, -0.5f, 0.5f, 0.5f, 0.25f, 0, 1, 0}, true, true);
    // The composite (here just blue), then something behind the wall.
    Bind(d, 0, depth);
    Draw(d, vs, ps, {-1, -1, 1, 1, 0.9f, 0, 0, 1}, false, false);
    Draw(d, vs, ps, {-1, -1, 1, 1, 0.75f, 1, 0, 0}, true, false);
    // Something near in the top left corner, its depth written; a pass with
    // the scene's depth buffer bound and not written; and something behind
    // that corner, along the top.
    Draw(d, vs, ps, {-1, 0.6f, -0.6f, 1, 0.1f, 1, 1, 0}, true, true);
    Bind(d, scene, depth);
    Draw(d, vs, ps, {-1, -1, 1, 1, 0.5f, 1, 1, 1}, false, false);
    Bind(d, 0, depth);
    Draw(d, vs, ps, {-1, 0.6f, 1, 1, 0.5f, 1, 0, 1}, true, false);

    std::vector<uint32_t> px(size_t(kW) * kH);
    d.ReadBack({0, 0, kW, kH}, px.data(), uint32_t(kW) * 4, Format::A8R8G8B8);
    Expect("behind the scene's wall", px, kW / 2, kH / 2, 0x0000FF);
    Expect("beside it", px, kW - 8, kH - 8, 0xFF0000);
    Expect("behind what was drawn to the back buffer", px, 8, 8, 0xFFFF00);
    Expect("beside that", px, kW - 8, 8, 0xFF00FF);

    d.DestroyDepth(depth);
    d.DestroyTexture(scene);
    d.DestroyShader(ps);
    d.DestroyShader(vs);
  }
  SDL_DestroyWindow(win);
  SDL_Quit();
  if (g_failed) return 1;
  std::printf("ok\n");
  return 0;
}
