// Automatic HDR on the Metal backend (gfx/auto_hdr.h): RECOMP_HDR and its
// three numbers as the device reads them, and auto_hdr, run on the GPU,
// against the curve written out here. Below the knee the colour is the SDR
// one; world 0 (the HUD) is SDR; white reaches the peak; no channel goes past
// the peak; a grey stays grey.
//
//   metal_auto_hdr_test        (the GPU part skipped, exit 77, without a Metal device)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdlib.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "runtime/gfx/auto_hdr.h"

namespace {

using recomp::gfx::AutoHdr;
using recomp::gfx::ParseAutoHdr;

int failures = 0;
void Check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    failures++;
  }
}

using Rgb = std::array<float, 3>;

float SrgbDecode(float x) {
  x = std::clamp(x, 0.0f, 1.0f);
  return x <= 0.04045f ? x / 12.92f : std::pow((x + 0.055f) / 1.055f, 2.4f);
}

// auto_hdr written out: p = {peak, -, knee, saturation}.
Rgb Reference(const Rgb& c, float peak, float knee, float sat, float world) {
  const Rgb lin = {SrgbDecode(c[0]), SrgbDecode(c[1]), SrgbDecode(c[2])};
  const float y = 0.2126f * lin[0] + 0.7152f * lin[1] + 0.0722f * lin[2];
  const float m = std::max(lin[0], std::max(lin[1], lin[2]));
  const float d = m + (y - m) * 0.667f;
  const float t = std::clamp((d - knee) / (1.0f - knee), 0.0f, 1.0f);
  const float w = t * t * world;
  float r = (d + (peak - 1.0f) * w) / std::max(d, 1.0e-5f);
  r = std::min(r, peak / std::max(m, 1.0e-5f));
  const float s = 1.0f + (sat - 1.0f) * w;
  Rgb o;
  for (int k = 0; k < 3; k++) o[k] = std::max(y * r + (lin[k] * r - y * r) * s, 0.0f);
  return o;
}

struct Case {
  Rgb in;
  float world;
};

std::vector<Rgb> RunGpu(id<MTLDevice> dev, id<MTLComputePipelineState> pipe, id<MTLCommandQueue> q,
                        const std::vector<Case>& cases, const float p[4]) {
  const NSUInteger w = cases.size();
  MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                                width:w
                                                                               height:1
                                                                            mipmapped:NO];
  td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
  td.storageMode = MTLStorageModeShared;
  id<MTLTexture> src = [dev newTextureWithDescriptor:td], dst = [dev newTextureWithDescriptor:td];
  std::vector<float> px(w * 4);
  for (NSUInteger i = 0; i < w; i++) {
    for (int k = 0; k < 3; k++) px[i * 4 + k] = cases[i].in[k];
    px[i * 4 + 3] = cases[i].world;  // carried to the kernel in alpha
  }
  [src replaceRegion:MTLRegionMake2D(0, 0, w, 1) mipmapLevel:0 withBytes:px.data() bytesPerRow:w * 16];
  id<MTLCommandBuffer> cb = [q commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:pipe];
  [e setTexture:src atIndex:0];
  [e setTexture:dst atIndex:1];
  [e setBytes:p length:sizeof(float) * 4 atIndex:0];
  [e dispatchThreads:MTLSizeMake(w, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  [e endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  [dst getBytes:px.data() bytesPerRow:w * 16 fromRegion:MTLRegionMake2D(0, 0, w, 1) mipmapLevel:0];
  std::vector<Rgb> out(w);
  for (NSUInteger i = 0; i < w; i++) out[i] = {px[i * 4], px[i * 4 + 1], px[i * 4 + 2]};
  return out;
}

constexpr const char kTestKernel[] = R"(
kernel void auto_hdr_test_cs(texture2d<float, access::read> src [[texture(0)]],
                             texture2d<float, access::write> out [[texture(1)]],
                             constant float4& p [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= src.get_width()) return;
  const float4 c = src.read(gid);
  out.write(float4(auto_hdr(c.rgb, p, c.a), 1.0), gid);
}
)";

void Unset() {
  unsetenv("RECOMP_HDR");
  unsetenv("RECOMP_HDR_PEAK");
  unsetenv("RECOMP_HDR_KNEE");
  unsetenv("RECOMP_HDR_SATURATION");
}

}  // namespace

int main() {
  @autoreleasepool {
    // The setting: off unless RECOMP_HDR is 1; the numbers' defaults and limits.
    Unset();
    AutoHdr h = ParseAutoHdr();
    Check(!h.on && h.peak == 4.0f && h.knee == 0.5f && h.saturation == 0.95f, "off, with the defaults, unset");
    for (const char* off : {"", "0", "yes", "true", "2"}) {
      setenv("RECOMP_HDR", off, 1);
      Check(!ParseAutoHdr().on, "off unless RECOMP_HDR is 1");
    }
    setenv("RECOMP_HDR", "1", 1);
    Check(ParseAutoHdr().on, "on with RECOMP_HDR=1");
    setenv("RECOMP_HDR_PEAK", "100", 1);
    setenv("RECOMP_HDR_KNEE", "0", 1);
    setenv("RECOMP_HDR_SATURATION", "9", 1);
    h = ParseAutoHdr();
    Check(h.peak == 16.0f && h.knee == 0.2f && h.saturation == 1.5f, "clamped from above and below");
    setenv("RECOMP_HDR_PEAK", "abc", 1);
    setenv("RECOMP_HDR_KNEE", "0.7", 1);
    setenv("RECOMP_HDR_SATURATION", "", 1);
    h = ParseAutoHdr();
    Check(h.peak == 4.0f && std::fabs(h.knee - 0.7f) < 1e-6f && h.saturation == 0.95f, "not a number: the default");
    Unset();

    // The reference itself.
    const float peak = 4.0f, knee = 0.5f, sat = 0.95f;
    const Rgb white = Reference({1, 1, 1}, peak, knee, sat, 1);
    for (float v : white) Check(std::fabs(v - peak) < 1e-4f, "white reaches the peak");
    const Rgb dark = Reference({0.5f, 0.3f, 0.2f}, peak, knee, sat, 1);
    Check(std::fabs(dark[0] - SrgbDecode(0.5f)) < 1e-6f && std::fabs(dark[2] - SrgbDecode(0.2f)) < 1e-6f,
          "below the knee the colour is the SDR one");

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
      std::printf("metal_auto_hdr_test: no Metal device, GPU part skipped\n");
      return failures ? 1 : 77;
    }
    NSError* err = nil;
    const std::string src = "#include <metal_stdlib>\nusing namespace metal;\n" +
                            std::string(recomp::gfx::kAutoHdrMsl) + kTestKernel;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(src.c_str()) options:nil error:&err];
    if (!lib) {
      std::fprintf(stderr, "FAIL: auto_hdr does not compile: %s\n", err.localizedDescription.UTF8String);
      return 1;
    }
    id<MTLComputePipelineState> pipe =
        [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"auto_hdr_test_cs"] error:&err];
    if (!pipe) {
      std::fprintf(stderr, "FAIL: test pipeline: %s\n", err.localizedDescription.UTF8String);
      return 1;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];

    std::vector<Case> cases;
    for (int i = 0; i <= 32; i++) {
      const float v = i / 32.0f;
      cases.push_back({{v, v, v}, 1});                // greys
      cases.push_back({{v, v * 0.6f, v * 0.2f}, 1});  // a warm light
      cases.push_back({{v * 0.1f, v * 0.3f, v}, 1});  // a saturated blue
      cases.push_back({{v, v, v}, 0});                // the HUD
      cases.push_back({{v, v * 0.5f, v}, 0.5f});      // half lifted
    }
    for (const auto& pr : std::vector<std::array<float, 3>>{{4.0f, 0.5f, 0.95f}, {2.0f, 0.3f, 1.2f}, {16.0f, 0.9f, 0.5f}}) {
      const float p[4] = {pr[0], 0, pr[1], pr[2]};
      const std::vector<Rgb> got = RunGpu(dev, pipe, q, cases, p);
      for (size_t i = 0; i < cases.size(); i++) {
        const Case& c = cases[i];
        const Rgb want = Reference(c.in, p[0], p[2], p[3], c.world);
        const Rgb sdr = {SrgbDecode(c.in[0]), SrgbDecode(c.in[1]), SrgbDecode(c.in[2])};
        bool same = true, peaked = true, hud = true, grey = true;
        for (int k = 0; k < 3; k++) {
          same = same && std::fabs(got[i][k] - want[k]) <= 1e-3f * std::max(1.0f, want[k]);
          peaked = peaked && got[i][k] <= p[0] * (1 + 1e-4f);
          if (c.world == 0) hud = hud && std::fabs(got[i][k] - sdr[k]) <= 1e-4f;
        }
        if (c.in[0] == c.in[1] && c.in[1] == c.in[2])
          grey = std::fabs(got[i][0] - got[i][1]) <= 1e-4f && std::fabs(got[i][1] - got[i][2]) <= 1e-4f;
        Check(same, "auto_hdr on the GPU is the curve written out");
        Check(peaked, "no channel past the peak");
        Check(hud, "world 0 (the HUD) is the SDR colour");
        Check(grey, "a grey stays grey");
      }
      const Rgb top = got[32 * 5];  // white, lifted
      for (float v : top) Check(std::fabs(v - p[0]) < 1e-3f * p[0], "white on the GPU reaches the peak");
    }
    if (failures) {
      std::fprintf(stderr, "metal_auto_hdr_test: %d failed\n", failures);
      return 1;
    }
    std::printf("metal_auto_hdr_test: ok\n");
    return 0;
  }
}
