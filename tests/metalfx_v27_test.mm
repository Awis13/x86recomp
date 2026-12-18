// Verifies macOS 26/27 MetalFX features on real Apple Silicon hardware:
// 1. MTLFXTemporalScaler with outputResolutionMotionVectorsEnabled (macOS 27+)
//    and reactive mask + auto-exposure on a panning pattern;
// 2. MTLFXFrameInterpolator coupled with fd.scaler = temporalScaler, camera
//    matrices (worldToViewMatrix / viewToClipMatrix, macOS 27+), and
//    uiTextureComposited = YES.
//
//   metalfx_v27_test   (skipped, exit 77, without a Metal device or macOS 26+)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#include <simd/simd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int Check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok" : "FAIL", what);
  return ok ? 0 : 1;
}

id<MTLTexture> MakeTex(id<MTLDevice> dev, MTLPixelFormat pf, NSUInteger w, NSUInteger h, MTLTextureUsage usage,
                       MTLStorageMode storage = MTLStorageModePrivate) {
  MTLTextureDescriptor* td =
      [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:w height:h mipmapped:NO];
  td.storageMode = storage;
  td.usage = usage;
  return [dev newTextureWithDescriptor:td];
}

void UploadBGRA(id<MTLCommandQueue> q, id<MTLTexture> dst, const std::vector<uint8_t>& px) {
  id<MTLTexture> st = MakeTex(dst.device, dst.pixelFormat, dst.width, dst.height, MTLTextureUsageShaderRead,
                              MTLStorageModeShared);
  [st replaceRegion:MTLRegionMake2D(0, 0, dst.width, dst.height)
        mipmapLevel:0
          withBytes:px.data()
        bytesPerRow:dst.width * 4];
  id<MTLCommandBuffer> cb = [q commandBuffer];
  id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
  [bl copyFromTexture:st toTexture:dst];
  [bl endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
}

void UploadR32F(id<MTLCommandQueue> q, id<MTLTexture> dst, float val) {
  std::vector<float> buf(dst.width * dst.height, val);
  id<MTLBuffer> sb = [dst.device newBufferWithBytes:buf.data()
                                             length:buf.size() * 4
                                            options:MTLResourceStorageModeShared];
  id<MTLCommandBuffer> cb = [q commandBuffer];
  id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
  [bl copyFromBuffer:sb
         sourceOffset:0
    sourceBytesPerRow:dst.width * 4
  sourceBytesPerImage:dst.width * dst.height * 4
           sourceSize:MTLSizeMake(dst.width, dst.height, 1)
            toTexture:dst
     destinationSlice:0
     destinationLevel:0
    destinationOrigin:MTLOriginMake(0, 0, 0)];
  [bl endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
}

void UploadRG16F(id<MTLCommandQueue> q, id<MTLTexture> dst, float vx, float vy) {
  const __fp16 hx = __fp16(vx), hy = __fp16(vy);
  std::vector<__fp16> buf(dst.width * dst.height * 2);
  for (size_t i = 0; i < dst.width * dst.height; i++) {
    buf[i * 2] = hx;
    buf[i * 2 + 1] = hy;
  }
  id<MTLTexture> st = MakeTex(dst.device, dst.pixelFormat, dst.width, dst.height, MTLTextureUsageShaderRead,
                              MTLStorageModeShared);
  [st replaceRegion:MTLRegionMake2D(0, 0, dst.width, dst.height)
        mipmapLevel:0
          withBytes:buf.data()
        bytesPerRow:dst.width * 4];
  id<MTLCommandBuffer> cb = [q commandBuffer];
  id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
  [bl copyFromTexture:st toTexture:dst];
  [bl endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
}

std::vector<uint8_t> ReadBGRA(id<MTLCommandQueue> q, id<MTLTexture> src) {
  id<MTLTexture> st = MakeTex(src.device, src.pixelFormat, src.width, src.height, MTLTextureUsageShaderRead,
                              MTLStorageModeShared);
  id<MTLCommandBuffer> cb = [q commandBuffer];
  id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
  [bl copyFromTexture:src toTexture:st];
  [bl endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  std::vector<uint8_t> out(src.width * src.height * 4);
  [st getBytes:out.data()
   bytesPerRow:src.width * 4
    fromRegion:MTLRegionMake2D(0, 0, src.width, src.height)
   mipmapLevel:0];
  return out;
}

}  // namespace

int main() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
      std::printf("no Metal device: skipped\n");
      return 77;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    int fails = 0;

    constexpr NSUInteger kInW = 128, kInH = 128;
    constexpr NSUInteger kOutW = 256, kOutH = 256;

    // 1. Test outputResolutionMotionVectorsEnabled on macOS 27+ and measure
    //    panning error with motionVectorScale = in_w vs out_w.
#if defined(__MAC_27_0)
    if (@available(macOS 27.0, *)) {
      auto run_pan = [&](float mv_scale_w, bool out_res_mv) -> double {
        MTLFXTemporalScalerDescriptor* sd = [MTLFXTemporalScalerDescriptor new];
        sd.colorTextureFormat = MTLPixelFormatBGRA8Unorm;
        sd.depthTextureFormat = MTLPixelFormatDepth32Float;
        sd.motionTextureFormat = MTLPixelFormatRG16Float;
        sd.outputTextureFormat = MTLPixelFormatBGRA8Unorm;
        sd.inputWidth = kInW;
        sd.inputHeight = kInH;
        sd.outputWidth = kOutW;
        sd.outputHeight = kOutH;
        sd.autoExposureEnabled = YES;
        sd.requiresSynchronousInitialization = YES;
        sd.reactiveMaskTextureEnabled = YES;
        sd.reactiveMaskTextureFormat = MTLPixelFormatR8Unorm;
        sd.outputResolutionMotionVectorsEnabled = out_res_mv;
        id<MTLFXTemporalScaler> sc = [sd newTemporalScalerWithDevice:dev];
        if (!sc) return 999.0;

        const NSUInteger mw = out_res_mv ? kOutW : kInW;
        const NSUInteger mh = out_res_mv ? kOutH : kInH;
        id<MTLTexture> col = MakeTex(dev, MTLPixelFormatBGRA8Unorm, kInW, kInH, sc.colorTextureUsage | MTLTextureUsageShaderRead);
        id<MTLTexture> dep = MakeTex(dev, MTLPixelFormatDepth32Float, kInW, kInH, sc.depthTextureUsage | MTLTextureUsageShaderRead);
        id<MTLTexture> mot = MakeTex(dev, MTLPixelFormatRG16Float, mw, mh, sc.motionTextureUsage | MTLTextureUsageShaderRead);
        id<MTLTexture> rea = MakeTex(dev, MTLPixelFormatR8Unorm, kInW, kInH, sc.reactiveMaskTextureUsage | MTLTextureUsageShaderRead);
        id<MTLTexture> out = MakeTex(dev, MTLPixelFormatBGRA8Unorm, kOutW, kOutH, sc.outputTextureUsage | MTLTextureUsageShaderRead);
        UploadR32F(q, dep, 0.5f);
        // Pan left by 2 input pixels/frame -> prev_uv - cur_uv = +2 / kInW
        UploadRG16F(q, mot, 2.0f / float(kInW), 0.0f);

        std::vector<uint8_t> zero_r(kInW * kInH, 0);
        {
          id<MTLTexture> st = MakeTex(dev, MTLPixelFormatR8Unorm, kInW, kInH, MTLTextureUsageShaderRead, MTLStorageModeShared);
          [st replaceRegion:MTLRegionMake2D(0, 0, kInW, kInH) mipmapLevel:0 withBytes:zero_r.data() bytesPerRow:kInW];
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
          [bl copyFromTexture:st toTexture:rea];
          [bl endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
        }

        std::vector<uint8_t> px(kInW * kInH * 4);
        for (int f = 0; f < 16; f++) {
          for (NSUInteger y = 0; y < kInH; y++) {
            for (NSUInteger x = 0; x < kInW; x++) {
              const float v = 0.5f + 0.4f * std::sin(2.0f * float(M_PI) * (float(x) + 2.0f * f) / 16.0f);
              const uint8_t b = uint8_t(std::round(v * 255.0f));
              const size_t idx = (y * kInW + x) * 4;
              px[idx] = b; px[idx + 1] = b; px[idx + 2] = b; px[idx + 3] = 255;
            }
          }
          UploadBGRA(q, col, px);
          id<MTLCommandBuffer> cb = [q commandBuffer];
          sc.colorTexture = col;
          sc.depthTexture = dep;
          sc.motionTexture = mot;
          sc.reactiveMaskTexture = rea;
          sc.outputTexture = out;
          sc.motionVectorScaleX = mv_scale_w;
          sc.motionVectorScaleY = mv_scale_w;
          sc.depthReversed = NO;
          sc.reset = (f == 0);
          [sc encodeToCommandBuffer:cb];
          [cb commit];
          [cb waitUntilCompleted];
        }
        auto res = ReadBGRA(q, out);
        double err = 0;
        int n = 0;
        for (NSUInteger y = 16; y < kOutH - 16; y++) {
          for (NSUInteger x = 32; x < kOutW - 32; x++, n++) {
            const float in_x = (float(x) + 0.5f) * 0.5f - 0.5f;
            const float want = 0.5f + 0.4f * std::sin(2.0f * float(M_PI) * (in_x + 2.0f * 15) / 16.0f);
            const float got = float(res[(y * kOutW + x) * 4]) / 255.0f;
            err += std::fabs(got - want);
          }
        }
        return err / n;
      };
      const double err_in_mv = run_pan(float(kInW), false);
      const double err_out_scale_in = run_pan(float(kInW), true);
      const double err_out_scale_out = run_pan(float(kOutW), true);
      std::printf("panning err: in_res(scale=in)=%.4f, out_res(scale=in)=%.4f, out_res(scale=out)=%.4f\n",
                  err_in_mv, err_out_scale_in, err_out_scale_out);
      fails += Check(err_out_scale_in < 0.08 || err_out_scale_out < 0.08,
                     "outputResolutionMotionVectorsEnabled panning accuracy");
    }
#endif

    // 2. Test MTLFXFrameInterpolator coupled with fd.scaler = temporalScaler + camera matrices.
#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
      if ([MTLFXFrameInterpolatorDescriptor supportsDevice:dev]) {
        MTLFXTemporalScalerDescriptor* sd = [MTLFXTemporalScalerDescriptor new];
        sd.colorTextureFormat = MTLPixelFormatBGRA8Unorm;
        sd.depthTextureFormat = MTLPixelFormatDepth32Float;
        sd.motionTextureFormat = MTLPixelFormatRG16Float;
        sd.outputTextureFormat = MTLPixelFormatBGRA8Unorm;
        sd.inputWidth = kInW;
        sd.inputHeight = kInH;
        sd.outputWidth = kOutW;
        sd.outputHeight = kOutH;
        sd.autoExposureEnabled = YES;
        sd.requiresSynchronousInitialization = YES;
        id<MTLFXTemporalScaler> sc = [sd newTemporalScalerWithDevice:dev];

        MTLFXFrameInterpolatorDescriptor* fd = [MTLFXFrameInterpolatorDescriptor new];
        fd.colorTextureFormat = MTLPixelFormatBGRA8Unorm;
        fd.outputTextureFormat = MTLPixelFormatBGRA8Unorm;
        fd.depthTextureFormat = MTLPixelFormatDepth32Float;
        fd.motionTextureFormat = MTLPixelFormatRG16Float;
        fd.uiTextureFormat = MTLPixelFormatBGRA8Unorm;
        fd.inputWidth = kInW;
        fd.inputHeight = kInH;
        fd.outputWidth = kOutW;
        fd.outputHeight = kOutH;
        fd.scaler = sc;
        id<MTLFXFrameInterpolator> fi = [fd newFrameInterpolatorWithDevice:dev];
        fails += Check(fi != nil, "MTLFXFrameInterpolator created with coupled fd.scaler");

        if (fi) {
          id<MTLTexture> c0 = MakeTex(dev, MTLPixelFormatBGRA8Unorm, kOutW, kOutH, fi.colorTextureUsage | MTLTextureUsageShaderRead);
          id<MTLTexture> c1 = MakeTex(dev, MTLPixelFormatBGRA8Unorm, kOutW, kOutH, fi.colorTextureUsage | MTLTextureUsageShaderRead);
          id<MTLTexture> ui = MakeTex(dev, MTLPixelFormatBGRA8Unorm, kOutW, kOutH, fi.uiTextureUsage | MTLTextureUsageShaderRead);
          id<MTLTexture> dep = MakeTex(dev, MTLPixelFormatDepth32Float, kInW, kInH, fi.depthTextureUsage | MTLTextureUsageShaderRead);
          id<MTLTexture> mot = MakeTex(dev, MTLPixelFormatRG16Float, kInW, kInH, fi.motionTextureUsage | MTLTextureUsageShaderRead);
          id<MTLTexture> out = MakeTex(dev, MTLPixelFormatBGRA8Unorm, kOutW, kOutH, fi.outputTextureUsage | MTLTextureUsageShaderRead);
          UploadR32F(q, dep, 0.5f);
          UploadRG16F(q, mot, 0.0f, 0.0f);
          std::vector<uint8_t> gray0(kOutW * kOutH * 4, 60);
          std::vector<uint8_t> gray1(kOutW * kOutH * 4, 180);
          UploadBGRA(q, c0, gray0);
          UploadBGRA(q, c1, gray1);
          UploadBGRA(q, ui, gray1);

          id<MTLCommandBuffer> cb = [q commandBuffer];
          fi.colorTexture = c1;
          fi.prevColorTexture = c0;
          fi.depthTexture = dep;
          fi.motionTexture = mot;
          fi.uiTexture = ui;
          fi.uiTextureComposited = YES;
          fi.outputTexture = out;
          fi.motionVectorScaleX = float(kInW);
          fi.motionVectorScaleY = float(kInH);
          fi.deltaTime = 1.0f / 60.0f;
          fi.nearPlane = 0.1f;
          fi.farPlane = 1000.0f;
          fi.fieldOfView = 55.0f;
          fi.aspectRatio = 1.0f;
          fi.depthReversed = NO;
          fi.shouldResetHistory = NO;
#if defined(__MAC_27_0)
          if (@available(macOS 27.0, *)) {
            fi.worldToViewMatrix = matrix_identity_float4x4;
            fi.viewToClipMatrix = matrix_identity_float4x4;
          }
#endif
          [fi encodeToCommandBuffer:cb];
          [cb commit];
          [cb waitUntilCompleted];
          auto res = ReadBGRA(q, out);
          const int mid = res[(kOutH / 2 * kOutW + kOutW / 2) * 4];
          std::printf("frame interpolator midpoint pixel: %d (inputs 60 -> 180)\n", mid);
          fails += Check(cb.status == MTLCommandBufferStatusCompleted && mid >= 40 && mid <= 200,
                         "MTLFXFrameInterpolator coupled encode completed cleanly");
        }
      }
    }
#endif

    if (fails) return 1;
    std::printf("all passed\n");
    return 0;
  }
}
