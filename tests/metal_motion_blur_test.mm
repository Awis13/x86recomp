// The motion blur (gfx/motion_blur.h) on the GPU: nothing with a still
// camera; when the camera turns the whole scene is smeared, near and far, as
// far as the shutter says and never further than kBlurMost; what is in a
// `still` mover's box (the player's car) stays as it was, with no ghost beside
// it; what is in a moving one is smeared by its own motion, its edge with it,
// or not at all where it keeps up with the camera; the reversed depth gives
// the same picture; the time it takes at 2560x1440.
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
  id<MTLRenderPipelineState> pipe[kBlurPipes] = {};
  id<MTLComputePipelineState> kernel[kBlurKernels] = {};
  double ms = 0;

  bool Make() {
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(kMotionBlurMsl) options:nil error:&err];
    if (!lib) return std::fprintf(stderr, "%s\n", err.localizedDescription.UTF8String), false;
    for (int i = 0; i < kBlurPipes; i++) {
      MTLRenderPipelineDescriptor* pd = [MTLRenderPipelineDescriptor new];
      pd.vertexFunction = [lib newFunctionWithName:@(kBlurFunctions[i][0])];
      pd.fragmentFunction = [lib newFunctionWithName:@(kBlurFunctions[i][1])];
      pd.colorAttachments[0].pixelFormat = i + 1 == kBlurPipes ? MTLPixelFormatBGRA8Unorm : MTLPixelFormatRGBA16Float;
      pipe[i] = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
      if (!pipe[i]) return std::fprintf(stderr, "%s\n", err.localizedDescription.UTF8String), false;
    }
    for (int i = 0; i < kBlurKernels; i++) {
      kernel[i] = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(kBlurKernelNames[i])] error:&err];
      if (!kernel[i]) return std::fprintf(stderr, "%s\n", err.localizedDescription.UTF8String), false;
    }
    return true;
  }

  // BGRA in and out; `metres`: the depth of each pixel.
  std::vector<uint8_t> Run(const std::vector<uint8_t>& in, const std::vector<float>& metres, MotionBlurParams p,
                           std::vector<BlurMover> movers = {}) {
    const NSUInteger w = NSUInteger(p.size[0]), h = NSUInteger(p.size[1]);
    p.tile = BlurTile(p.size[0]);
    p.movers = float(movers.size());
    movers.resize(kBlurMovers);
    const NSUInteger t = NSUInteger(p.tile);
    auto tex = [&](MTLPixelFormat pf, NSUInteger tw, NSUInteger th, bool drawn) {
      MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:tw height:th mipmapped:NO];
      td.usage = MTLTextureUsageShaderRead | (drawn                             ? MTLTextureUsageRenderTarget
                                              : pf == MTLPixelFormatRGBA16Float ? MTLTextureUsageShaderWrite
                                                                                : 0);
      td.storageMode = MTLStorageModeShared;
      return [dev newTextureWithDescriptor:td];
    };
    id<MTLTexture> src = tex(MTLPixelFormatBGRA8Unorm, w, h, false), depth = tex(MTLPixelFormatDepth32Float, w, h, false);
    id<MTLTexture> move = tex(MTLPixelFormatRGBA16Float, (w + 1) / 2, (h + 1) / 2, true);
    id<MTLTexture> tiles = tex(MTLPixelFormatRGBA16Float, (w + t - 1) / t, (h + t - 1) / t, false);
    id<MTLTexture> near = tex(MTLPixelFormatRGBA16Float, (w + t - 1) / t, (h + t - 1) / t, false);
    id<MTLTexture> back = tex(MTLPixelFormatBGRA8Unorm, w, h, true);
    std::vector<float> d(metres.size());
    for (size_t i = 0; i < d.size(); i++) d[i] = StoredDepth(metres[i], kN, kF, p.reversed != 0);
    const MTLRegion all = MTLRegionMake2D(0, 0, w, h);
    [src replaceRegion:all mipmapLevel:0 withBytes:in.data() bytesPerRow:w * 4];
    [depth replaceRegion:all mipmapLevel:0 withBytes:d.data() bytesPerRow:w * 4];
    for (int turn = 0; turn < (w > 1000 ? 20 : 1); turn++) {  // (the clock comes up first)
      id<MTLCommandBuffer> cb = [q commandBuffer];
      const auto begin = [&](id<MTLTexture> to, int i, id<MTLTexture> from) {
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = to;
        rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
        [e setRenderPipelineState:pipe[i]];
        [e setFragmentTexture:from atIndex:0];
        [e setVertexBytes:&p length:sizeof p atIndex:0];
        [e setFragmentBytes:&p length:sizeof p atIndex:0];
        return e;
      };
      id<MTLRenderCommandEncoder> e = begin(move, 0, depth);
      [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      if (p.movers > 0) {
        [e setRenderPipelineState:pipe[1]];
        [e setVertexBytes:movers.data() length:movers.size() * sizeof(BlurMover) atIndex:1];
        [e setFragmentBytes:movers.data() length:movers.size() * sizeof(BlurMover) atIndex:1];
        [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:NSUInteger(p.movers)];
      }
      [e endEncoding];
      id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
      [c setBytes:&p length:sizeof p atIndex:0];
      for (int i = 0; i < kBlurKernels; i++) {
        [c setComputePipelineState:kernel[i]];
        [c setTexture:i ? tiles : move atIndex:0];
        [c setTexture:i ? near : tiles atIndex:1];
        [c dispatchThreads:MTLSizeMake(tiles.width, tiles.height, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
      }
      [c endEncoding];
      e = begin(back, 2, src);
      [e setVertexTexture:near atIndex:0];
      [e setFragmentTexture:move atIndex:1];
      [e setFragmentTexture:depth atIndex:2];
      [e drawPrimitives:MTLPrimitiveTypeTriangleStrip
            vertexStart:0
            vertexCount:4
          instanceCount:near.width * near.height];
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
  p.shutter = 1;
  return p;
}

// A box in clip space (w is 1 in these pictures): x0..x1 on the screen, all
// of its height, every depth up to `z` metres; moved `side` of the screen's
// half width since the last frame.
BlurMover Box(float x0, float x1, float z, float side, bool still, bool reversed) {
  BlurMover b = {};
  float d0 = 0, d1 = StoredDepth(z, kN, kF, false);
  if (reversed) {
    d0 = 1 - d1;
    d1 = 1;
  }
  const float lo[3] = {x0, -2, d0}, hi[3] = {x1, 2, d1};
  for (int i = 0; i < 3; i++) {
    b.box[i * 5] = 2 / (hi[i] - lo[i]);
    b.box[12 + i] = -(hi[i] + lo[i]) / (hi[i] - lo[i]);
  }
  b.box[15] = 1;
  for (int i = 0; i < 4; i++) b.m[i * 5] = 1;
  b.m[12] = side;
  b.rect[0] = std::max(x0, -1.0f);
  b.rect[1] = -1;
  b.rect[2] = std::min(x1, 1.0f);
  b.rect[3] = 1;
  b.still = still;
  return b;
}

}  // namespace

int main() {
  @autoreleasepool {
    Gpu g;
    if (!g.dev) return 77;
    if (!g.Make()) return 1;

    // A mover's box in the world.
    {
      SceneMover b = {{{0, 1, 0}, {-1, 0, 0}, {0, 0, 1}}, {100, 50, 10}, {-1, -2, 0}, {1, 4, 2}, {}, false};
      double m[16];
      Check(WorldToBox(b, m), "a box with a size");
      auto in = [&](double x, double y, double z) {
        const double v[4] = {x, y, z, 1};
        bool yes = true;
        for (int k = 0; k < 3; k++) {
          double o = 0;
          for (int i = 0; i < 4; i++) o += v[i] * m[i * 4 + k];
          yes &= std::fabs(o) <= 1;
        }
        return yes;
      };
      Check(in(96.1, 50.9, 11.9) && in(101.9, 49.1, 10.1), "in the box");
      Check(!in(95.9, 50, 11) && !in(102.1, 50, 11) && !in(100, 51.1, 11) && !in(100, 50, 9.9), "beside the box");
      // Where it is on the screen: 1 there is 200 m here, and w is 1.
      const double vp[16] = {0.005, 0, 0, 0, 0, 0.005, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
      float rect[4];
      BoxRect(b, vp, rect);
      Check(std::fabs(rect[0] - 0.48f) < 1e-4f && std::fabs(rect[1] - 0.245f) < 1e-4f && std::fabs(rect[2] - 0.51f) < 1e-4f &&
                std::fabs(rect[3] - 0.255f) < 1e-4f,
            "the box on the screen");
      const double behind[16] = {0.005, 0, 0, 0, 0, 0.005, 0, 0.02, 0, 0, 1, 0, 0, 0, 0, -1};
      BoxRect(b, behind, rect);
      Check(rect[0] == -1 && rect[1] == -1 && rect[2] == 1 && rect[3] == 1, "all of the screen for one partly behind");
      b.hi[1] = b.lo[1];
      Check(!WorldToBox(b, m), "a box without a size");
    }
    Check(std::fabs(BlurShutter(3, 1.0 / 30) - 0.15f) < 1e-4f && std::fabs(BlurShutter(10, 1.0 / 30) - 0.5f) < 1e-4f &&
              BlurShutter(10, 1.0 / 120) == 1.0f,
          "the shutter");

    // Stripes far away, a red box near; everything goes 10 pixels aside (the
    // longest streak at this width), the shutter open all of the time.
    {
      const int w = 1000, h = 40;
      const auto at = [&](int x, int y) { return size_t((y * w + x) * 4); };
      std::vector<uint8_t> in(w * h * 4, 255);
      std::vector<float> z(w * h, 60.0f);
      for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
          uint8_t* c = &in[at(x, y)];
          if (x >= 450 && x < 550) {
            c[0] = c[1] = 0;
            z[size_t(y * w + x)] = 4.0f;
          } else {
            c[0] = c[1] = c[2] = x / 2 % 2 ? 200 : 40;
          }
        }
      // Whether columns x0..x1 are smeared (no stripe left), and whether they
      // are as they were.
      const auto smeared = [&](const std::vector<uint8_t>& a, int x0, int x1) {
        for (int y = 0; y < h; y++)
          for (int x = x0; x < x1; x++)
            if (a[at(x, y)] < 70 || a[at(x, y)] > 170) return false;
        return true;
      };
      const auto same = [&](const std::vector<uint8_t>& a, int x0, int x1) {
        for (int y = 0; y < h; y++)
          if (std::memcmp(&a[at(x0, y)], &in[at(x0, y)], size_t(x1 - x0) * 4)) return false;
        return true;
      };
      // The red that reaches x, 0..1, over the rows.
      const auto red = [&](const std::vector<uint8_t>& a, int x) {
        float r = 0;
        for (int y = 0; y < h; y++) r += float(a[at(x, y)] < a[at(x, y) + 2] ? a[at(x, y) + 2] - a[at(x, y)] : 0) / 255;
        return r / float(h);
      };
      MotionBlurParams p = Still(w, h);
      Check(MotionBlurReach(p) < 0.01f, "a still camera moves nothing");
      Check(g.Run(in, z, p) == in, "a still camera leaves the picture");

      p.m[12] = 0.02f;
      Check(std::fabs(MotionBlurReach(p) - 10) < 0.1f, "the motion in pixels");
      const float x0 = -0.11f, x1 = 0.11f;
      const std::vector<uint8_t> all = g.Run(in, z, p);
      Check(smeared(all, 20, 430) && smeared(all, 570, 980), "the scene is smeared");
      Check(red(all, 447) > 0.1f && red(all, 552) > 0.1f, "what is near too");
      const std::vector<uint8_t> own = g.Run(in, z, p, {Box(x0, x1, 10, 0, true, false)});
      Check(same(own, 450, 550), "the player's car stays as it was");
      Check(red(own, 447) < 0.02f && red(own, 552) < 0.02f, "with no ghost beside it");
      Check(smeared(own, 20, 430), "while the scene is smeared");
      const std::vector<uint8_t> along = g.Run(in, z, p, {Box(x0, x1, 10, 0, false, false)});
      Check(same(along, 450, 550), "what keeps up with the camera is sharp");

      // No streak longer than kBlurMost, however fast.
      p.m[12] = 0.4f;
      const std::vector<uint8_t> fast = g.Run(in, z, p);
      Check(red(fast, 447) > 0.1f && red(fast, 440) < 0.01f && red(fast, 560) < 0.01f, "the longest streak");

      // A still camera and something that passes: only it is smeared, and
      // its edge into the scene behind it.
      p.m[12] = 0;
      const std::vector<uint8_t> pass = g.Run(in, z, p, {Box(x0, x1, 10, 0.02f, false, false)});
      Check(same(pass, 20, 430) && same(pass, 570, 980), "a passing car leaves the scene");
      Check(red(pass, 446) > 0.05f && red(pass, 446) < 0.5f && red(pass, 449) > red(pass, 446) && red(pass, 553) > 0.05f,
            "and has soft edges");

      // The same with the depth stored reversed: m takes it as stored.
      p.m[12] = 0.02f;
      p.reversed = 1;
      Check(own == g.Run(in, z, p, {Box(x0, x1, 10, 0, true, true)}), "reversed depth");
    }
    {
      const int w = 2560, h = 1440;
      MotionBlurParams p = Still(w, h);
      p.m[12] = 0.06f;
      const std::vector<uint8_t> in(w * h * 4, 90);
      const std::vector<float> z(w * h, 60.0f);
      g.Run(in, z, p);
      const double plain = g.ms;
      // As much as there can be: the most boxes, none hit, two motions.
      std::vector<BlurMover> many(kBlurMovers - 1, Box(1.5f, 1.6f, 1, 0, false, false));
      many.push_back(Box(-0.5f, 0.5f, 100, -0.06f, false, false));
      g.Run(in, z, p, many);
      std::printf("%dx%d: %.2f ms on the GPU, %.2f with %d movers\n", w, h, plain, g.ms, kBlurMovers);
    }
    if (!failures) std::printf("metal_motion_blur_test: ok\n");
    return failures ? 1 : 0;
  }
}
