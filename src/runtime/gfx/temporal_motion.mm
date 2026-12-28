#include "runtime/gfx/temporal_motion.h"

#include <bit>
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
// A matched triangle can still have pixels without usable history.
// Fetch the underlying camera field from the same tile so those pixels
// can retain it and set the mask even on pre-lighting geometry.
struct Out { float2 mv [[color(0)]]; float reactive [[color(1)]]; };
inline Out velocity(Varyings f, float2 camera) {
  if (!(f.old.w > 1e-5f && f.now.w > 1e-5f)) return {camera, 1.f};
  float2 old = f.old.xy / f.old.w;
  float2 mv = (old - f.now.xy / f.now.w) * float2(.5f, -.5f);
  if (!all(abs(mv) < .5f)) return {camera, 1.f};
  return {mv, all(abs(old) <= 1.f) ? 0.f : 1.f};
}
fragment float2 motion(Varyings f [[stage_in]], float2 camera [[color(0)]]) {
  return velocity(f, camera).mv;
}
fragment Out masked(Varyings f [[stage_in]], float2 camera [[color(0)]]) {
  return velocity(f, camera);
}
fragment Out reactive(Varyings f [[stage_in]], float2 camera [[color(0)]],
                      constant float2& pixel [[buffer(1)]]) {
  Out result = velocity(f, camera);
  float2 delta = (result.mv - camera) / pixel;
  return {camera, dot(delta, delta) > .25f ? 1.f : result.reactive};
}
fragment Out mark() { return {float2(0), 1.f}; }
)";
}  // namespace

bool TemporalMotion::Init(id<MTLDevice> device) {
  NSError* error = nil;
  auto lib = [device newLibraryWithSource:@(kMotion) options:TemporalPositionOptions() error:&error];
  NSString* names[] = {@"motion", @"masked", @"mark", @"reactive"};
  for (int i = 0; i < 4; ++i) {
    auto pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [lib newFunctionWithName:@"replay"];
    pd.fragmentFunction = [lib newFunctionWithName:names[i]];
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
  if (matched_ || !key.vertex_count || !geometry.primitives) return {};
  const Key id{key, pose.shader, pose.group, pose.skinned, pose.owner};
  if (stats_.draws >= kDraws || key.vertex_count > kVertices - stats_.vertices ||
      geometry.primitives > kTriangles - indices_.size() / 3) {
    // A partial group in either frame can give a false one-to-one
    // match when the order changes. The remaining budget only shrinks.
    auto it = frame.groups.find(id);
    if (it != frame.groups.end()) it->second.incomplete = true;
    ++stats_.dropped;
    return {};
  }
  for (float v : pose.origin)
    if (!std::isfinite(v)) return {};
  uint32_t first = uint32_t(indices_.size());
  indices_.resize(first + 3 * geometry.primitives);
  RtTriangles(geometry, key.min_index, indices_.data() + first);
  Group& group = frame.groups[id];
  if (group.count < kGroup) group.indices[group.count] = stats_.draws;
  ++group.count;
  Draw d{raster, first, 3 * geometry.primitives, stats_.vertices, UINT32_MAX, pose.group};
  frame.instances.push_back({pose, d});
  ++stats_.draws;
  stats_.owned += pose.owner != 0;
  stats_.vertices += key.vertex_count;
  return {frame.positions, size_t(d.current) * 16, 0};
}

// Minimize total squared travel, not the distance of each individual
// part. If identical parts move by more than half their spacing, a local
// nearest neighbour can be the wrong part even for a reciprocal match.
void TemporalMotion::Assign(const Group& current, const Group& old) {
  const unsigned n = current.count;
  if (current.incomplete || old.incomplete || n != old.count || n > kGroup) {
    stats_.ambiguous += n;
    return;
  }
  auto& now = frames_[current_].instances;
  const auto& prev = frames_[current_ ^ 1].instances;
  auto distance = [&](unsigned i, unsigned j) {
    const auto& a = now[current.indices[i]].pose;
    const auto& b = prev[old.indices[j]].pose;
    float sum = 0;
    for (int k = 0; k < 3; ++k) {
      float delta = a.origin[k] - b.origin[k];
      sum += delta * delta;
    }
    return sum;
  };
  constexpr float kReach2 = 6.f * 6.f;
  if (n == 1) {
    if (distance(0, 0) <= kReach2)
      now[current.indices[0]].draw.previous = prev[old.indices[0]].draw.current;
    return;
  }
  // Each subset of old instances retains the two cheapest paths, so
  // near-ties can be rejected without enumerating permutations. Three
  // bits per entry encode the best path. At most 256 states.
  struct Cost {
    float best, second;
    unsigned path;
  } dp[1u << kGroup];
  dp[0] = {0, INFINITY, 0};
  const unsigned end = (1u << n) - 1;
  for (unsigned set = 1; set <= end; ++set) {
    unsigned i = std::popcount(set) - 1;
    Cost& c = dp[set];
    c = {INFINITY, INFINITY, 0};
    for (unsigned bits = set; bits; bits &= bits - 1) {
      unsigned j = std::countr_zero(bits);
      float d = distance(i, j);
      if (d > kReach2) continue;
      const Cost& prefix = dp[set ^ (1u << j)];
      float cost = prefix.best + d;
      if (cost < c.best) {
        c.second = std::min(c.best, prefix.second + d);
        c.best = cost;
        c.path = prefix.path | (j << (3 * i));
      } else {
        c.second = std::min(c.second, cost);
      }
    }
  }
  const Cost& result = dp[end];
  if (!std::isfinite(result.best)) return;
  const float margin = std::max(.0025f, result.best * .01f);
  if (result.second - result.best <= margin) {
    // One owner draws its parts in the same order each frame. Where place
    // cannot tell them apart (parts placed outside the world register all
    // share its origin; a mesh drawn twice in one spot), keep that order
    // if it is among the cheapest. Different owners' order is not stable.
    float order = 0;
    for (unsigned i = 0; i < n && order <= result.best + margin; ++i) {
      const float d = distance(i, i);
      order = d <= kReach2 ? order + d : INFINITY;
    }
    if (!now[current.indices[0]].pose.owner || order > result.best + margin) {
      stats_.ambiguous += n;
      return;
    }
    for (unsigned i = 0; i < n; ++i) now[current.indices[i]].draw.previous = prev[old.indices[i]].draw.current;
    return;
  }
  for (unsigned i = 0; i < n; ++i) {
    unsigned j = (result.path >> (3 * i)) & 7;
    now[current.indices[i]].draw.previous = prev[old.indices[j]].draw.current;
  }
}

size_t TemporalMotion::Match(bool reset, bool mark_missing) {
  draws_.clear();
  matched_ = true;
  stats_.matched = stats_.ambiguous = 0;
  auto& now = frames_[current_];
  const Frame& old = frames_[current_ ^ 1];
  for (auto& a : now.instances) a.draw.previous = UINT32_MAX;
  if (!reset) {
    for (const auto& [key, group] : now.groups) {
      auto it = old.groups.find(key);
      if (it != old.groups.end()) Assign(group, it->second);
    }
  }
  for (const auto& a : now.instances) {
    const bool valid = a.draw.previous != UINT32_MAX;
    stats_.matched += valid;
    if (valid || mark_missing) draws_.push_back(a.draw);
  }
  return draws_.size();
}

TemporalMotion::Batch TemporalMotion::Pack(bool masked, id<MTLBuffer> buffer, size_t offset,
                                           std::vector<Draw>& commands, bool mask_only) {
  if (!buffer || !buffer.contents || draws_.empty() || offset > buffer.length ||
      IndexBytes() > buffer.length - offset || (mask_only && !masked)) return {};
  std::memcpy(static_cast<uint8_t*>(buffer.contents) + offset, indices_.data(), IndexBytes());
  commands.swap(draws_);
  draws_.clear();
  return {frames_[current_].positions, frames_[current_ ^ 1].positions, buffer, pipes_[mask_only ? 3 : int(masked)],
          pipes_[2], equal_, commands.data(), offset, commands.size(), mask_only};
}

void TemporalMotion::DescribeOwners(std::vector<OwnerStats>& out) const {
  out.clear();
  if (!matched_) return;
  const Frame& now = frames_[current_];
  const Frame& old = frames_[current_ ^ 1];
  std::unordered_map<uint64_t, size_t> by_owner;
  for (const auto& [key, group] : now.groups) {
    if (!key.owner || group.incomplete || group.count > kGroup) continue;
    auto [it, added] = by_owner.emplace(key.owner, out.size());
    if (added) out.push_back({key.owner});
    auto& stats = out[it->second];
    const bool fresh = !old.groups.contains(key);
    for (unsigned i = 0; i < group.count; ++i) {
      const auto& d = now.instances[group.indices[i]].draw;
      ++stats.draws;
      stats.triangles += d.count / 3;
      stats.new_draws += fresh;
      stats.matched += d.previous != UINT32_MAX;
      stats.reused_new += fresh && d.previous != UINT32_MAX;
    }
  }
}

void TemporalMotion::EndFrame(bool discard_current) {
  if (!discard_current) current_ ^= 1;
  frames_[current_].instances.clear();
  frames_[current_].groups.clear();
  if (!matched_) {  // skipped composite or missing camera
    frames_[current_ ^ 1].instances.clear();
    frames_[current_ ^ 1].groups.clear();
  }
  matched_ = false;
  stats_ = {};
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
    if (mask_only && !missing) [e setFragmentBytes:d.raster.pixel length:sizeof(float) * 2 atIndex:1];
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
