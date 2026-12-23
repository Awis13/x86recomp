// The camera's motion blur (gfx/motion_blur.h) on the GPU: nothing with a
// still camera, the far scene smeared when the camera turns, what is near
// left as it was and no ghost of it beside it; the reversed depth gives the
// same picture; the time it takes at 2560x1440.
//
//   metal_motion_blur_test    (skipped, exit 77, without a device)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "runtime/gfx/motion_blur.h"

using namespace recomp::gfx;

namespace {

int failures = 0;
void Check(bool ok, const char* what) {
  if (ok) return;
  std::fprintf(stderr, "FAIL: %s\n", what);
  failures++;
}

constexpr float kN = 0.1f, kF = 1500.0f;

struct Gpu {
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> q = [dev newCommandQueue];
  id<MTLRenderPipelineState> blur;
  double ms = 0;

  bool Make() {
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(kMotionBlurMsl) options:nil error:&err];
    if (!lib) return std::fprintf(stderr, "%s\n", err.localizedDescription.UTF8String), false;
    MTLRenderPipelineDescriptor* pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [lib newFunctionWithName:@"blur_vs"];
    pd.fragmentFunction = [lib newFunctionWithName:@"blur_fs"];
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    blur = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
    if (err) std::fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
    return blur != nil;
  }

  // BGRA in and out; `metres`: the depth of each pixel.
  std::vector<uint8_t> Run(const std::vector<uint8_t>& in, const std::vector<float>& metres, MotionBlurParams p) {
    const NSUInteger w = NSUInteger(p.size[0]), h = NSUInteger(p.size[1]);
    p.near_plane = kN;
    p.far_plane = kF;
    auto tex = [&](MTLPixelFormat pf, MTLTextureUsage u) {
      MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:w height:h mipmapped:NO];
      td.usage = u;
      td.storageMode = MTLStorageModeShared;
      return [dev newTextureWithDescriptor:td];
    };
    id<MTLTexture> src = tex(MTLPixelFormatBGRA8Unorm, MTLTextureUsageShaderRead);
    id<MTLTexture> back = tex(MTLPixelFormatBGRA8Unorm, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
    id<MTLTexture> depth = tex(MTLPixelFormatDepth32Float, MTLTextureUsageShaderRead);
    std::vector<float> d(metres.size());
    for (size_t i = 0; i < d.size(); i++) d[i] = StoredDepth(metres[i], kN, kF, p.reversed != 0);
    const MTLRegion all = MTLRegionMake2D(0, 0, w, h);
    [src replaceRegion:all mipmapLevel:0 withBytes:in.data() bytesPerRow:w * 4];
    [back replaceRegion:all mipmapLevel:0 withBytes:in.data() bytesPerRow:w * 4];
    [depth replaceRegion:all mipmapLevel:0 withBytes:d.data() bytesPerRow:w * 4];
    for (int turn = 0; turn < (w > 1000 ? 20 : 1); turn++) {  // (the clock comes up first)
      if (turn) [back replaceRegion:all mipmapLevel:0 withBytes:in.data() bytesPerRow:w * 4];
      id<MTLCommandBuffer> cb = [q commandBuffer];
      {
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromTexture:back toTexture:src];
        [bl endEncoding];
      }
      MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
      rp.colorAttachments[0].texture = back;
      rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
      rp.colorAttachments[0].storeAction = MTLStoreActionStore;
      id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
      [e setRenderPipelineState:blur];
      [e setFragmentTexture:src atIndex:0];
      [e setFragmentTexture:depth atIndex:1];
      [e setFragmentBytes:&p length:sizeof p atIndex:0];
      [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
    }
    std::vector<uint8_t> out(in.size());
    [back getBytes:out.data() bytesPerRow:w * 4 fromRegion:all mipmapLevel:0];
    return out;
  }
};

MotionBlurParams Still(float w, float h) {
  MotionBlurParams p = {};
  for (int i = 0; i < 4; i++) p.m[i * 5] = 1;
  p.size[0] = w;
  p.size[1] = h;
  p.near_plane = kN;
  p.far_plane = kF;
  return p;
}

}  // namespace

int main() {
  @autoreleasepool {
    Gpu g;
    if (!g.dev) return 77;
    if (!g.Make()) return 1;

    // The blur: white and black stripes far away, a red box near.
    {
      const int w = 400, h = 40;
      std::vector<uint8_t> in(w * h * 4, 255);
      std::vector<float> z(w * h, 60.0f);
      for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
          uint8_t* c = &in[size_t((y * w + x) * 4)];
          if (x >= 180 && x < 220) {
            c[0] = c[1] = 0;
            z[size_t(y * w + x)] = 4.0f;
          } else {
            c[0] = c[1] = c[2] = x / 2 % 2 ? 200 : 40;
          }
        }
      MotionBlurParams p = Still(w, h);
      p.shutter = 0.5f;
      Check(MotionBlurReach(p) < 0.01f, "a still camera moves nothing");
      Check(g.Run(in, z, p) == in, "a still camera leaves the picture");
      p.m[3 * 4 + 0] = 0.1f;  // everything 20 pixels to the side
      Check(std::fabs(MotionBlurReach(p) - 20) < 0.5f, "the motion in pixels");
      const std::vector<uint8_t> a = g.Run(in, z, p);
      bool box = true, smeared = true, ghost = false;
      for (int y = 0; y < h; y++)
        for (int x = 20; x < w - 20; x++) {
          const uint8_t* c = &a[size_t((y * w + x) * 4)];
          if (x >= 180 && x < 220) box &= !std::memcmp(c, &in[size_t((y * w + x) * 4)], 4);
          else ghost |= std::abs(int(c[2]) - int(c[0])) > 24;
          if (x < 160) smeared &= c[0] > 60 && c[0] < 180;
        }
      Check(box, "what is near stays as it was");
      Check(smeared, "the far scene is smeared");
      Check(!ghost, "no ghost of the near beside it");
      // The same with the depth stored reversed: m takes it as stored.
      p.reversed = 1;
      Check(a == g.Run(in, z, p), "reversed depth");
    }
    {
      const int w = 2560, h = 1440;
      MotionBlurParams p = Still(w, h);
      p.shutter = 1;
      p.m[3 * 4 + 0] = 0.06f;
      g.Run(std::vector<uint8_t>(w * h * 4, 90), std::vector<float>(w * h, 60.0f), p);
      std::printf("%dx%d: %.2f ms on the GPU\n", w, h, g.ms);
    }
    if (!failures) std::printf("metal_motion_blur_test: ok\n");
    return failures ? 1 : 0;
  }
}
