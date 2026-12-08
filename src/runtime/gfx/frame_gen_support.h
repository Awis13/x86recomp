#pragma once
// Whether a GPU and system can generate frames (RECOMP_FRAMEGEN,
// gfx/frame_gen.h): MetalFX's frame interpolator, macOS 26 / iOS 26 and a
// GPU it supports. Header-only (Objective-C++, Metal and MetalFX), so that
// a game's launcher can offer the choice by the same rule as the renderer
// before any device exists.

#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>

namespace recomp::gfx {

inline bool FrameGenSupported(id<MTLDevice> dev) {
  if (!dev) return false;
  if (@available(macOS 26.0, iOS 26.0, tvOS 27.1, *)) return [MTLFXFrameInterpolatorDescriptor supportsDevice:dev];
  return false;
}

// The same for the system's default GPU.
inline bool FrameGenSupportedHere() { return FrameGenSupported(MTLCreateSystemDefaultDevice()); }

}  // namespace recomp::gfx
