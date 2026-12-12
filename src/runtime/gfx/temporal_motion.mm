#include "runtime/gfx/temporal_motion.h"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace recomp::gfx {
namespace {
constexpr const char* kMotion = R"(
#include <metal_stdlib>
using namespace metal;
struct Raster { float4 pixel, depth; };
struct Varyings { float4 pos [[position]]; float4 now, old; };
vertex Varyings replay(uint i [[vertex_id]], device const float4* now [[buffer(0)]],
                       device const float4* old [[buffer(1)]], constant Raster& r [[buffer(2)]]) {
  // Match r_position for rasterization only. Hardware depth equality
  // rejects occluded surfaces, including holes in cutout geometry.
  float4 p = now[i];
  float z = r.depth.w == 0 ? p.z : r.depth.w == 1 ? p.w - p.z : fma(-r.depth.y, p.w, r.depth.x);
  if (r.depth.z != 0) z = fma(-r.depth.z, p.w, z);
  float4 pos(p.x + p.w * (r.pixel.x + r.pixel.z), p.y - p.w * (r.pixel.y + r.pixel.w), z, p.w);
  return {pos, p, old[i]};
}
inline float2 velocity(Varyings f) {
  // Perspective interpolation first, then divide. A point behind the
  // previous camera or beyond its image has no usable history.
  if (!(f.old.w > 1e-5f && f.now.w > 1e-5f)) discard_fragment();
  float2 old = f.old.xy / f.old.w;
  float2 mv = (old - f.now.xy / f.now.w) * float2(.5f, -.5f);
  if (!all(abs(old) <= 1.f) || !all(abs(mv) < .5f)) discard_fragment();
  return mv;
}
fragment float2 motion(Varyings f [[stage_in]]) { return velocity(f); }
struct Out { float2 mv [[color(0)]]; float reactive [[color(1)]]; };
fragment Out masked(Varyings f [[stage_in]]) { return {velocity(f), 0.f}; }
fragment Out mark() { return {float2(0), 1.f}; }
)";
}  // namespace

bool TemporalMotion::Init(id<MTLDevice> device) {
  NSError* error = nil;
  auto lib = [device newLibraryWithSource:@(kMotion) options:nil error:&error];
  for (int i = 0; i < 3; ++i) {
    auto pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [lib newFunctionWithName:@"replay"];
    pd.fragmentFunction = [lib newFunctionWithName:i == 2 ? @"mark" : i ? @"masked" : @"motion"];
    if (i == 2) pd.colorAttachments[0].writeMask = MTLColorWriteMaskNone;
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatRG16Float;
    if (i) pd.colorAttachments[1].pixelFormat = MTLPixelFormatR8Unorm;
    pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    if (lib) pipes_[i] = [device newRenderPipelineStateWithDescriptor:pd error:&error];
    if (!pipes_[i]) {
      std::fprintf(stderr, "gfx: object motion pipeline: %s\n", error.localizedDescription.UTF8String);
      return false;
    }
  }
  auto ds = [MTLDepthStencilDescriptor new];
  ds.depthCompareFunction = MTLCompareFunctionEqual;
  ds.depthWriteEnabled = NO;
  equal_ = [device newDepthStencilStateWithDescriptor:ds];
  for (auto& f : frames_) {
    f.positions = [device newBufferWithLength:kVertices * 16 options:MTLResourceStorageModePrivate];
    if (!f.positions) return false;
  }
  return equal_ != nil;
}

RtCaptureSlot TemporalMotion::Add(const RtMeshKey& key, const RtGeometry& geometry, const Pose& pose,
                                  const Raster& raster) {
  auto& frame = frames_[current_];
  if (matched_ || frame.instances.size() >= kDraws || !key.vertex_count || key.vertex_count > kVertices - vertices_ ||
      !geometry.primitives || geometry.primitives > kTriangles - indices_.size() / 3)
    return {};
  for (float v : pose.origin)
    if (!std::isfinite(v)) return {};
  uint32_t first = uint32_t(indices_.size());
  indices_.resize(first + 3 * geometry.primitives);
  RtTriangles(geometry, key.min_index, indices_.data() + first);
  int& head = frame.heads.try_emplace(key, -1).first->second;
  Draw d{raster, first, 3 * geometry.primitives, vertices_, 0, pose.group};
  frame.instances.push_back({key, pose, d, head});
  head = int(frame.instances.size() - 1);
  vertices_ += key.vertex_count;
  return {frame.positions, size_t(d.current) * 16, 0};
}

// Require reciprocal nearest neighbours. Repeated meshes drawn in a
// different order are common. Ties and teleports retain the camera field.
int TemporalMotion::Frame::Nearest(const Instance& q) const {
  auto it = heads.find(q.mesh);
  if (it == heads.end()) return -1;
  int match = -1;
  // At most six world units between frames. Reject close ties as well.
  constexpr float kReach = 6.f;
  float best = kReach * kReach, second = INFINITY;
  for (int i = it->second; i >= 0; i = instances[i].next) {
    const Pose& p = instances[i].pose;
    if (p.shader != q.pose.shader || p.skinned != q.pose.skinned || p.group != q.pose.group) continue;
    float d2 = 0;
    for (int j = 0; j < 3; j++) {
      float delta = q.pose.origin[j] - p.origin[j];
      d2 += delta * delta;
    }
    if (d2 < best) {
      second = best;
      best = d2;
      match = i;
    } else if (d2 < second) second = d2;
  }
  return second - best > 1e-4f ? match : -1;
}

size_t TemporalMotion::Match(bool reset, bool mark_missing) {
  draws_.clear();
  matched_ = true;
  if (reset && !mark_missing) return 0;
  const Frame& now = frames_[current_];
  const Frame& old = frames_[current_ ^ 1];
  for (int i = 0; i < int(now.instances.size()); ++i) {
    const Instance& a = now.instances[i];
    int j = reset ? -1 : old.Nearest(a);
    const bool valid = j >= 0 && now.Nearest(old.instances[j]) == i;
    if (!valid && !mark_missing) continue;
    draws_.push_back(a.draw);
    draws_.back().previous = valid ? old.instances[j].draw.current : UINT32_MAX;
  }
  return draws_.size();
}

TemporalMotion::Batch TemporalMotion::Pack(bool masked, id<MTLBuffer> buffer, size_t offset, void* cpu) const {
  if (!buffer || !cpu || draws_.empty()) return {};
  std::memcpy(cpu, draws_.data(), DrawBytes());
  std::memcpy(static_cast<uint8_t*>(cpu) + DrawBytes(), indices_.data(), IndexBytes());
  return {frames_[current_].positions, frames_[current_ ^ 1].positions, buffer, pipes_[masked], pipes_[2], equal_,
          static_cast<const Draw*>(cpu), offset + DrawBytes(), draws_.size()};
}

void TemporalMotion::EndFrame() {
  current_ ^= 1;
  frames_[current_].instances.clear();
  frames_[current_].heads.clear();
  if (!matched_) {  // skipped composite or missing camera
    frames_[current_ ^ 1].instances.clear();
    frames_[current_ ^ 1].heads.clear();
  }
  matched_ = false;
  vertices_ = 0;
  indices_.clear();
  draws_.clear();
}

// Only for sampled frame logs. Count samples passing the real depth
// test, separately from submitted draws. No CPU wait or texture readback.
id<MTLBuffer> TemporalMotion::Batch::Measure(id<MTLCommandBuffer> cmd) const {
  auto results = [cmd.device newBufferWithLength:count * 8 options:MTLResourceStorageModeShared];
  if (!results) return nil;
  std::vector<int> groups;
  for (size_t i = 0; i < count; ++i)
    groups.push_back(draws[i].previous == UINT32_MAX ? 256 : draws[i].group);
  [cmd addCompletedHandler:^(id<MTLCommandBuffer> done) {
    if (done.status != MTLCommandBufferStatusCompleted) return;
    const auto* samples = static_cast<const uint64_t*>(results.contents);
    unsigned long long covered[257] = {};
    for (size_t i = 0; i < groups.size(); ++i) covered[groups[i]] += samples[i];
    std::string counts;
    for (int i = 0; i < 256; ++i)
      if (covered[i]) counts += " " + std::to_string(i) + "=" + std::to_string(covered[i]);
    std::fprintf(stderr, "gfx: motion samples: mask=%llu%s\n", covered[256], counts.c_str());
  }];
  return results;
}

void TemporalMotion::Batch::Encode(id<MTLRenderCommandEncoder> e, bool measure) const {
  if (!count) return;
  [e setFrontFacingWinding:MTLWindingClockwise];
  [e setDepthStencilState:equal];
  for (size_t i = 0; i < count; ++i) {
    const Draw& d = draws[i];
    const bool missing = d.previous == UINT32_MAX;
    [e setRenderPipelineState:missing ? mark : pipe];
    [e setCullMode:d.raster.cull];
    [e setVertexBuffer:now offset:d.current * 16 atIndex:0];
    if (missing) [e setVertexBuffer:now offset:d.current * 16 atIndex:1];
    else [e setVertexBuffer:old offset:d.previous * 16 atIndex:1];
    [e setVertexBytes:&d.raster length:8 * sizeof(float) atIndex:2];
    if (measure) [e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:i * 8];
    [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:d.count indexType:MTLIndexTypeUInt32
                 indexBuffer:indices indexBufferOffset:index_offset + d.first_index * 4];
  }
  if (measure) [e setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
}

}  // namespace recomp::gfx
