#pragma once
// Temporal motion from the actual output of vertex shaders. The capture
// buffers contain clip positions before pixel-centre adjustment and jitter.
// No ray tracing or particular consumer of the motion field is required.
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_map>
#include <vector>

#include "runtime/gfx/rt_scene.h"

namespace recomp::gfx {

// The scene VS, capture variant and replay all contribute to a depth
// equality test. Reassociation across the capture boundary can change
// the rasterized depth by one ULP and erase a whole moving triangle.
inline MTLCompileOptions* TemporalPositionOptions() {
  auto options = [MTLCompileOptions new];
  if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, *)) {
    options.mathMode = MTLMathModeSafe;
    options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
  } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    options.fastMathEnabled = NO;  // pre-mathMode SDK runtime
#pragma clang diagnostic pop
  }
  return options;
}

inline constexpr const char* kTemporalCameraMsl = R"(
#include <metal_stdlib>
using namespace metal;
// A triangle over the whole target; uv 0..1 from the top left.
struct TriOut { float4 pos [[position]]; float2 uv; };
vertex TriOut tri_vs(uint vid [[vertex_id]]) {
  float2 t = float2((vid << 1) & 2, vid & 2);
  TriOut o;
  o.pos = float4(t * 2.0 - 1.0, 0.0, 1.0);
  o.uv = float2(t.x, 1.0 - t.y);
  return o;
}
// Motion from the camera alone: each pixel's point (from its depth) where
// the last frame's camera saw it, in texture coordinates (previous - now).
// m: this frame's clip space (the depth as stored) to the last frame's.
// The depth is copied in the same pass (MetalFX's depth input: the
// scene's own may have stencil).
struct MotionOut { float2 mv [[color(0)]]; float d [[depth(any)]]; };
inline MotionOut camera_motion(TriOut in, float d, constant float4x4& m) {
  float4 prev = m * float4(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0, d, 1.0);
  float2 p = prev.xy / prev.w;
  MotionOut o;
  o.mv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5) - in.uv;
  o.d = d;
  return o;
}
fragment MotionOut motion_fs(TriOut in [[stage_in]], depth2d<float> depth [[texture(0)]],
                             constant float4x4& m [[buffer(0)]]) {
  return camera_motion(in, depth.read(uint2(in.pos.xy)), m);
}
struct MaskedMotionOut { float2 mv [[color(0)]]; float reactive [[color(1)]]; float d [[depth(any)]]; };
fragment MaskedMotionOut masked_motion_fs(TriOut in [[stage_in]], depth2d<float> depth [[texture(0)]],
                                          depth2d<float> reference [[texture(1)]], constant float4x4& m [[buffer(0)]]) {
  uint2 xy = uint2(in.pos.xy);
  MotionOut o = camera_motion(in, depth.read(xy), m);
  return {o.mv, reference.read(xy) != o.d ? 1.f : 0.f, o.d};
}
)";

struct TemporalSampling {
  int phases = 16;
  float bias = 0;
  TemporalSampling() = default;
  explicit TemporalSampling(float scale) {
    if (!std::isfinite(scale)) return;
    scale = std::clamp(scale, .25f, 1.f);
    phases = int(std::lround(8.f / (scale * scale)));
    bias = std::log2(scale);
  }
};

class TemporalMotion {
 public:
  struct Stats {
    uint32_t draws = 0, vertices = 0, matched = 0, ambiguous = 0, dropped = 0;
    uint32_t owned = 0;  // captured draws with an owner (gfx::DrawOwner)
  };
  const Stats& Counters() const { return stats_; }
  struct Pose {
    float origin[3];  // used only for disambiguating instances
    uint64_t shader;
    bool skinned;
    uint8_t group = 0;
    // Draws pair only within one owner (0: those without one). Parts an
    // owner draws more than once (a vehicle's wheels) still pair by place.
    uint64_t owner = 0;
  };
  struct Raster {
    float pixel[4];  // VsState::pixel
    float depth[4];  // VsState::depth.xyz, depth mode
    MTLCullMode cull;
  };
  struct Draw {
    Raster raster;
    uint32_t first_index, count, current, previous;
    uint8_t group;
  };
  // Immutable for the encoding thread. The two position buffers are
  // GPU-only; ordered command buffers serialize writes after previous reads.
  struct Batch {
    __unsafe_unretained id<MTLBuffer> now = nil, old = nil, indices = nil;
    __unsafe_unretained id<MTLRenderPipelineState> pipe = nil, mark = nil;
    __unsafe_unretained id<MTLDepthStencilState> equal = nil;
    const Draw* draws = nullptr;
    size_t index_offset = 0, count = 0;
    bool mask_only = false;
    id<MTLBuffer> Measure(id<MTLCommandBuffer> cmd) const;
    void Encode(id<MTLRenderCommandEncoder> e, bool measure = false) const;
  };

  bool Init(id<MTLDevice> device);
  RtCaptureSlot Add(const RtMeshKey& key, const RtGeometry& geometry, const Pose& pose, const Raster& raster);
  // Match only the immediately preceding presented frame. Reset frames
  // still collect positions for the next one.
  // With a mask, mark unmatched visible surfaces without touching their camera vectors.
  size_t Match(bool reset, bool mark_missing = false);
  // Diagnostic summary, only requested for explicit scene readbacks.
  struct OwnerStats {
    uint64_t owner = 0;
    uint32_t draws = 0, triangles = 0, new_draws = 0, reused_new = 0, matched = 0;
  };
  void DescribeOwners(std::vector<OwnerStats>& out) const;
  size_t IndexBytes() const { return indices_.size() * sizeof(uint32_t); }
  // Transfer CPU draw records to the caller's frame slot. Only indices
  // belong in the write-combined upload arena.
  Batch Pack(bool masked, id<MTLBuffer> buffer, size_t offset, std::vector<Draw>& commands, bool mask_only = false);
  // A diagnostic midpoint reads the last frame but must never replace it.
  void EndFrame(bool discard_current = false);

 private:
  static constexpr uint32_t kVertices = 262144, kTriangles = 393216, kDraws = 2048;
  struct Key {
    RtMeshKey mesh;
    uint64_t shader;
    uint8_t group;
    bool skinned;
    uint64_t owner;
    bool operator==(const Key&) const = default;
  };
  struct Hash {
    size_t operator()(const Key& k) const {
      return RtMeshKeyHash{}(k.mesh) ^ k.shader ^ (k.group << 1) ^ k.skinned ^ (k.owner * 0x9E3779B97F4A7C15ull);
    }
  };
  struct Instance {
    Pose pose;
    Draw draw;
  };
  static constexpr unsigned kGroup = 8;
  struct Group {
    std::array<unsigned, kGroup> indices;
    unsigned count = 0;
    bool incomplete = false;
  };
  struct Frame {
    id<MTLBuffer> positions = nil;
    std::unordered_map<Key, Group, Hash> groups;
    std::vector<Instance> instances;
  } frames_[2];
  void Assign(const Group& current, const Group& old);
  Stats stats_;
  id<MTLRenderPipelineState> pipes_[4] = {};
  id<MTLDepthStencilState> equal_ = nil;
  std::vector<uint32_t> indices_;
  std::vector<Draw> draws_;
  uint32_t current_ = 0;
  bool matched_ = false;
};

}  // namespace recomp::gfx
