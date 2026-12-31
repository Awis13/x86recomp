// The Metal device's own temporal antialiasing (RECOMP_UPSCALER=taa, taa_fs
// in gfx/metal_device.mm) through the device itself, with a hidden window: a
// still scene with a slanted edge, its composite to the back buffer, then a
// HUD. The edge must come out antialiased, plain areas and the HUD as they
// were drawn; and the resolve must be a draw: the only compute work of a
// frame is the sharpening's, none without it.
//
//   metal_taa_test   (skipped, exit 77, without a Metal device or a window)

#import <Metal/Metal.h>
#include <SDL3/SDL.h>
#include <objc/runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "runtime/gfx/device.h"
#include "runtime/hlsl/hlsl.h"

namespace {

using namespace recomp::gfx;
namespace hlsl = recomp::hlsl;

constexpr int kW = 160, kH = 96, kFrames = 40;
constexpr uint32_t kSky = 0x204060, kWall = 0xC08040, kHud = 0x10F030;
int g_failed = 0;

void Check(bool ok, const char* mode, const char* what, int got) {
  std::printf("%s %s: %s (%d)\n", ok ? "ok  " : "FAIL", mode, what, got);
  g_failed += !ok;
}

// Every compute dispatch of the process, counted.
std::atomic<int> g_dispatches{0};
using DispatchFn = void (*)(id, SEL, MTLSize, MTLSize);
DispatchFn g_dispatch = nullptr;
void CountDispatch(id self, SEL sel, MTLSize threads, MTLSize group) {
  g_dispatches++;
  g_dispatch(self, sel, threads, group);
}
bool CountDispatches() {
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  if (!dev) return false;
  id<MTLComputeCommandEncoder> e = [[[dev newCommandQueue] commandBuffer] computeCommandEncoder];
  Method m = class_getInstanceMethod(object_getClass(e), @selector(dispatchThreads:threadsPerThreadgroup:));
  [e endEncoding];
  g_dispatch = reinterpret_cast<DispatchFn>(method_setImplementation(m, reinterpret_cast<IMP>(CountDispatch)));
  return true;
}

// (c0: the world matrix the device's camera is found with; a register a column.)
constexpr const char* kSceneVs = R"(
float4x4 world_view_proj : register(c8);
float4 main(float3 pos : POSITION0) : POSITION0 { return mul(float4(pos, 1.0), world_view_proj); }
)";
constexpr const char* kFlatPs = "float4 c : register(c0); float4 main() : COLOR0 { return c; }";
constexpr const char* kQuadVs = R"(
struct O { float4 pos : POSITION0; float2 uv : TEXCOORD0; };
O main(float3 pos : POSITION0) {
  O o;
  o.pos = float4(pos, 1.0);
  o.uv = pos.xy * float2(0.5, -0.5) + 0.5;
  return o;
}
)";
constexpr const char* kCopyPs =
    "sampler2D s : register(s0); float4 main(float2 uv : TEXCOORD0) : COLOR0 { return tex2D(s, uv); }";

struct Scene {
  Device& d;
  ShaderId scene_vs, flat_ps, quad_vs, copy_ps;
  TextureId color;
  DepthId depth;
  float vs[256][4] = {}, ps[224][4] = {};
  uint32_t samplers[20][14] = {};

  explicit Scene(Device& dev) : d(dev) {
    scene_vs = Compile(kSceneVs, "vs_3_0");
    flat_ps = Compile(kFlatPs, "ps_3_0");
    quad_vs = Compile(kQuadVs, "vs_3_0");
    copy_ps = Compile(kCopyPs, "ps_3_0");
    color = d.CreateTexture(kW, kH, 1, Format::A8R8G8B8, true);
    depth = d.CreateDepth(kW, kH, Format::D24S8);
    for (auto& s : samplers) s[1] = s[2] = s[3] = 3, s[5] = s[6] = 1, s[10] = 1;  // CLAMP, POINT
  }
  ShaderId Compile(const char* src, const char* profile) {
    hlsl::Program p;
    std::string err;
    if (!hlsl::Compile(src, {}, "main", profile, 0, &p, &err)) {
      std::printf("FAIL compile: %s\n", err.c_str());
      std::exit(1);
    }
    return d.CreateShader(p);
  }
  void Draw(ShaderId v, ShaderId p, const std::vector<float>& xyz, uint32_t rgb, TextureId tex) {
    for (int i = 0; i < 3; i++) ps[0][i] = float((rgb >> (16 - 8 * i)) & 255) / 255.0f;
    ps[0][3] = 1.0f;
    static const VertexInput input{0, 0, 2 /* FLOAT3 */};
    ShaderDraw sd{};
    sd.vs = v;
    sd.ps = p;
    sd.vs_float = vs;
    sd.ps_float = ps;
    sd.sampler_states = samplers;
    sd.textures[0] = tex;
    sd.prim = 5;  // TRIANGLESTRIP
    sd.vertex_count = uint32_t(xyz.size() / 3);
    sd.primitives = sd.vertex_count - 2;
    sd.streams[0].data = reinterpret_cast<const uint8_t*>(xyz.data());
    sd.streams[0].size = uint32_t(xyz.size() * sizeof(float));
    sd.streams[0].stride = 12;
    sd.inputs = &input;
    sd.input_count = 1;
    d.DrawShader(sd);
  }
  void Quad(ShaderId p, float x0, float y0, float x1, float y1, uint32_t rgb, TextureId tex) {
    Draw(quad_vs, p, {x0, y0, 0, x1, y0, 0, x0, y1, 0, x1, y1, 0}, rgb, tex);
  }
  // A strip of a wall, slanted, at `x` in the world, 10 units away.
  void Wall(float x) {
    constexpr float n = 0.5f, f = 100.0f;
    const float world[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {x, 0, 10, 1}};
    const float proj[4][4] = {{1, 0, 0, 0}, {0, float(kW) / kH, 0, 0}, {0, 0, f / (f - n), 1}, {0, 0, -n * f / (f - n), 0}};
    for (int r = 0; r < 4; r++)
      for (int c = 0; c < 4; c++) {
        vs[c][r] = world[r][c];
        vs[8 + c][r] = 0;
        for (int k = 0; k < 4; k++) vs[8 + c][r] += world[r][k] * proj[k][c];
      }
    std::vector<float> v;
    for (int i = 0; i <= 4; i++) {
      const float y = -4.0f + 2.0f * float(i);
      v.insert(v.end(), {-1.5f + y * 0.3f, y, 0, 1.5f + y * 0.3f, y, 0});
    }
    Draw(scene_vs, flat_ps, v, kWall, 0);
  }
  void Bind(TextureId c, DepthId z) {
    d.SetRenderTarget(c, z);
    d.SetViewport({0, 0, uint32_t(kW), uint32_t(kH), 0.0f, 1.0f});
  }
  void Depth(bool on) {
    d.SetRenderState(7, on);   // ZENABLE
    d.SetRenderState(14, on);  // ZWRITEENABLE
    d.SetRenderState(23, 4);   // ZFUNC: LESSEQUAL
    d.SetRenderState(22, 1);   // CULLMODE: NONE
  }
  void Frame() {
    Bind(color, depth);
    d.Clear(0, nullptr, 7, 0xFF000000 | kSky, 1.0f, 0);
    Depth(true);
    Wall(-4.0f);  // (two draws, so the device knows the camera)
    Wall(4.0f);
    Bind(0, 0);
    Depth(false);
    Quad(copy_ps, -1, 1, 1, -1, 0, color);
    Bind(0, depth);
    Quad(flat_ps, -0.1f, 0.2f, 0.1f, -0.2f, kHud, 0);
    d.Present();
  }
};

bool Near(uint32_t a, uint32_t b, int by) {
  for (int s = 0; s < 24; s += 8)
    if (std::abs(int((a >> s) & 255) - int((b >> s) & 255)) > by) return false;
  return true;
}

bool Run(SDL_Window* win, const char* mode, const char* sharpness, int dispatches) {
  setenv("RECOMP_SHARPNESS", sharpness, 1);
  std::unique_ptr<Device> dev = CreateMetalDevice(win);
  if (!dev) return false;
  dev->ResetSwapChain(kW, kH, false);
  Scene scene(*dev);
  std::vector<uint32_t> px(size_t(kW) * kH);
  const int before = g_dispatches;
  for (int i = 0; i < kFrames; i++) scene.Frame();
  dev->ReadBackFront({0, 0, kW, kH}, px.data(), uint32_t(kW) * 4, Format::A8R8G8B8);  // (all encoded)
  const int did = g_dispatches - before;
  int sky = 0, wall = 0, hud = 0, between = 0;
  for (uint32_t p : px) {
    p &= 0xFFFFFF;
    if (p == kHud) hud++;
    else if (Near(p, kSky, 1)) sky++;
    else if (Near(p, kWall, 1)) wall++;
    else between++;
  }
  Check(did == dispatches * kFrames, mode, "compute dispatches in 40 frames", did);
  Check(hud == 16 * 19 || hud == 16 * 20, mode, "pixels of the HUD's colour", hud);
  Check(sky > kW * kH / 3, mode, "pixels of the sky's colour", sky);
  Check(wall > 2000, mode, "pixels of the walls' colour", wall);
  Check(between > 200 && between < 1500, mode, "pixels between them, along the edges", between);
  return true;
}

}  // namespace

int main() {
  setenv("RECOMP_UPSCALER", "taa", 1);
  SDL_SetHint(SDL_HINT_MAC_BACKGROUND_APP, "1");
  if (!SDL_Init(SDL_INIT_VIDEO)) {
    std::printf("no video: skipped (%s)\n", SDL_GetError());
    return 77;
  }
  SDL_Window* win = SDL_CreateWindow("metal_taa_test", kW, kH, SDL_WINDOW_HIDDEN | SDL_WINDOW_METAL);
  if (!win || !CountDispatches() || !Run(win, "sharpened", "0.75", 1) || !Run(win, "not sharpened", "0", 0)) {
    std::printf("no Metal device or window: skipped\n");
    return 77;
  }
  SDL_DestroyWindow(win);
  SDL_Quit();
  std::printf(g_failed ? "metal_taa: %d failed\n" : "metal_taa: all passed\n", g_failed);
  return g_failed ? 1 : 0;
}
