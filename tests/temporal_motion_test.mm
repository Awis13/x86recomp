// Temporal motion, tested with the same mask, depth and replay shaders as
// the renderer. The triangle's simulated captures replace the game's VS.
#import <Foundation/Foundation.h>
#include "runtime/gfx/temporal_motion.h"
#include <cmath>
#include <cstdio>

namespace {
using namespace recomp::gfx;
int failures = 0;
void Check(bool ok, const char* name) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", name);
    failures++;
  }
}

RtCaptureSlot Add(TemporalMotion& m, float x, unsigned version = 1, bool skinned = false, int mode = 0) {
  RtMeshKey k;
  k.vertex_version = version;
  k.vertex_count = 3;
  k.primitives = 1;
  RtGeometry g;
  g.primitives = 1;
  TemporalMotion::Pose pose{{x, 0, 0}, 123, skinned};
  TemporalMotion::Raster raster{{1.f / 32, 1.f / 32, .012f, -.017f}, {.5f, .25f, 0, float(mode)}, MTLCullModeNone};
  return m.Add(k, g, pose, raster);
}

void History(TemporalMotion& m, id<MTLDevice> dev) {
  Add(m, 0);
  Add(m, 4);
  Check(!m.Match(false), "no history");
  m.EndFrame();
  Add(m, 3.9f);
  Add(m, .1f);
  Check(m.Match(false) == 2, "two reordered instances");
  auto buf = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
  auto batch = m.Pack(false, buf, 0, buf.contents);
  Check(batch.count == 2 && batch.draws[0].previous == 3 && batch.draws[1].previous == 0, "reciprocal pairing");
  m.EndFrame();
  Add(m, 2);
  Check(!m.Match(false), "equidistant instances");
  m.EndFrame();
  Add(m, 2);
  Add(m, 2);
  Check(!m.Match(false), "ambiguous current instances");
  m.EndFrame();
  Add(m, 2, 2);
  m.Match(true);
  m.EndFrame();
  Add(m, 2);
  Check(!m.Match(false), "changed buffer contents");
  m.EndFrame();
  Add(m, 20);
  Check(!m.Match(false), "teleport");
  m.EndFrame();
  Add(m, 20);
  Check(!m.Match(true), "camera cut");
  m.EndFrame();
  Add(m, 20);
  Check(m.Match(false) == 1, "first frame after cut");
  m.EndFrame();
  Add(m, 20);
  m.EndFrame();  // no composite
  Add(m, 20);
  Check(!m.Match(false), "no reuse after skipped composite");
  m.EndFrame();
  Check(!Add(m, NAN).buf, "invalid origin");
  RtMeshKey huge;
  huge.vertex_count = 1u << 28;
  RtGeometry triangle;
  triangle.primitives = 1;
  Check(!m.Add(huge, triangle, {}, {}).buf, "vertex budget");
  huge.vertex_count = 3;
  triangle.primitives = 1u << 28;
  Check(!m.Add(huge, triangle, {}, {}).buf, "triangle budget");
  m.EndFrame();
}

void Render(TemporalMotion& m, id<MTLCommandQueue> queue, int mode, bool masked, bool occluded, bool behind,
            bool deform, bool missing = false) {
  id<MTLDevice> dev = queue.device;
  id<MTLCommandBuffer> cmd = [queue commandBuffer];
  auto tex = [&](MTLPixelFormat format) {
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:32 height:32 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModePrivate;
    return [dev newTextureWithDescriptor:td];
  };
  auto depth = [&](float z) {
    auto t = tex(MTLPixelFormatDepth32Float);
    auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.depthAttachment.texture = t;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.storeAction = MTLStoreActionStore;
    rp.depthAttachment.clearDepth = z;
    [[cmd renderCommandEncoderWithDescriptor:rp] endEncoding];
    return t;
  };
  auto upload = [&](RtCaptureSlot slot, bool old) {
    float z = mode == 1 ? .75f : .25f;
    float p[3][4] = {{-1, -1, z, 1}, {3, -1, z, 1}, {-1, 3, z, 1}};
    if (old) {
      for (auto& v : p) {
        v[0] -= .25f;
        v[1] += .125f;
        if (behind) v[3] = -1;
      }
      if (deform) p[1][0] += .5f;
    }
    auto src = [dev newBufferWithBytes:p length:sizeof p options:MTLResourceStorageModeShared];
    auto e = [cmd blitCommandEncoder];
    [e copyFromBuffer:src sourceOffset:0 toBuffer:slot.buf destinationOffset:slot.capture_off size:sizeof p];
    [e endEncoding];
  };
  upload(Add(m, 0, 1, deform, mode), true);
  m.Match(true);
  m.EndFrame();
  upload(Add(m, 1, 1, deform, mode), false);
  Check(m.Match(missing, masked) == 1, "triangle match or fallback");
  auto storage = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
  auto batch = m.Pack(masked, storage, 16, static_cast<uint8_t*>(storage.contents) + 16);
  auto motion = tex(MTLPixelFormatRG16Float), mask = tex(MTLPixelFormatR8Unorm);
  auto scene = depth(occluded ? .125f : .25f), reference = depth(missing ? .25f : .7f);
  auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
  rp.colorAttachments[0].texture = motion;
  rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  if (masked) {
    rp.colorAttachments[1].texture = mask;
    rp.colorAttachments[1].storeAction = MTLStoreActionStore;
  }
  rp.depthAttachment.texture = tex(MTLPixelFormatDepth32Float);
  rp.depthAttachment.storeAction = MTLStoreActionStore;
  NSError* error = nil;
  auto lib = [dev newLibraryWithSource:@(kTemporalCameraMsl) options:nil error:&error];
  auto pd = [MTLRenderPipelineDescriptor new];
  pd.vertexFunction = [lib newFunctionWithName:@"tri_vs"];
  pd.fragmentFunction = [lib newFunctionWithName:masked ? @"masked_motion_fs" : @"motion_fs"];
  pd.colorAttachments[0].pixelFormat = motion.pixelFormat;
  if (masked) pd.colorAttachments[1].pixelFormat = mask.pixelFormat;
  pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
  auto pipe = [dev newRenderPipelineStateWithDescriptor:pd error:&error];
  if (!pipe) return Check(false, error.localizedDescription.UTF8String);
  auto ds = [MTLDepthStencilDescriptor new];
  ds.depthWriteEnabled = YES;
  ds.depthCompareFunction = MTLCompareFunctionAlways;
  auto e = [cmd renderCommandEncoderWithDescriptor:rp];
  [e setRenderPipelineState:pipe];
  [e setDepthStencilState:[dev newDepthStencilStateWithDescriptor:ds]];
  [e setFragmentTexture:scene atIndex:0];
  if (masked) [e setFragmentTexture:reference atIndex:1];
  // Nonzero camera motion must survive occlusion, invalid history and mask-only draws.
  float camera[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, .125f,0,0,1};
  [e setFragmentBytes:camera length:sizeof camera atIndex:0];
  [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
  batch.Encode(e);
  [e endEncoding];
  auto read = [dev newBufferWithLength:512 options:MTLResourceStorageModeShared];
  auto blit = [cmd blitCommandEncoder];
  auto pixel = [&](id<MTLTexture> t, NSUInteger off) {
    [blit copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(16, 16, 0)
               sourceSize:MTLSizeMake(1,1,1) toBuffer:read destinationOffset:off
   destinationBytesPerRow:256 destinationBytesPerImage:256];
  };
  pixel(motion, 0);
  if (masked) pixel(mask, 256);
  [blit endEncoding];
  [cmd commit];
  [cmd waitUntilCompleted];
  Check(cmd.status == MTLCommandBufferStatusCompleted, "GPU completed");
  const auto* v = static_cast<const _Float16*>(read.contents);
  bool valid = !behind && !occluded && !missing;
  // Pixel 16's centre in NDC is 1/32, before raster shifts x = -.012.
  float x = -.125f + (deform ? .25f * (1.f - .012f) / 4.f : 0);
  Check(std::abs(float(v[0]) - (valid ? x : .0625f)) < .0002f &&
        std::abs(float(v[1]) - (valid ? -.0625f : 0)) < .0002f, "previous - current UV, no jitter");
  if (masked)
    Check(static_cast<const uint8_t*>(read.contents)[256] == (valid ? 0 : 255), "only visible valid motion clears mask");
  m.EndFrame();
}
}  // namespace

int main() {
  @autoreleasepool {
    auto device = MTLCreateSystemDefaultDevice();
    if (!device) return 77;
    TemporalMotion motion;
    if (!motion.Init(device)) return 1;
    Check(TemporalSampling().phases == 16 && TemporalSampling().bias == 0, "default sampling unchanged");
    Check(TemporalSampling(1).phases == 8 && TemporalSampling(.67f).phases == 18 &&
          TemporalSampling(.5f).phases == 32 && TemporalSampling(.5f).bias == -1, "scale-aware sampling");
    History(motion, device);
    auto queue = [device newCommandQueue];
    Render(motion, queue, 0, false, false, false, false);
    Render(motion, queue, 1, true, false, false, false);
    Render(motion, queue, 2, true, false, false, true);
    Render(motion, queue, 2, true, true, false, false);
    Render(motion, queue, 0, true, false, true, true);
    Render(motion, queue, 2, true, false, false, true, true);
    return failures != 0;
  }
}
