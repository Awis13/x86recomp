// Temporal motion, tested with the same mask, depth and replay shaders as
// the renderer. Test both a translated animated VS and isolated triangles.
#import <Foundation/Foundation.h>
#include "runtime/gfx/temporal_motion.h"
#include "runtime/gfx/metal_prelude.h"
#include "runtime/gfx/shader_compile.h"
#include "runtime/hlsl/capture_position.h"
#include <algorithm>
#include <cstring>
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

RtCaptureSlot Add(TemporalMotion& m, float x, unsigned version = 1, bool skinned = false, int mode = 0,
                  uint64_t owner = 0) {
  RtMeshKey k;
  k.vertex_version = version;
  k.vertex_count = 3;
  k.primitives = 1;
  RtGeometry g;
  g.primitives = 1;
  TemporalMotion::Pose pose{{x, 0, 0}, 123, skinned, 0, owner};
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
  std::vector<TemporalMotion::Draw> commands;
  Check(!m.Pack(false, buf, 1020, commands).count, "reject short index upload");
  auto batch = m.Pack(false, buf, 0, commands);
  Check(batch.count == 2 && batch.draws[0].previous == 3 && batch.draws[1].previous == 0, "pairing independent of draw order");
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
  // Only A has version 1. Capturing B must not invalidate A or expose
  // B's positions to C, even if an instance changes topology at B.
  Add(m, 1, 1);
  m.Match(true);
  m.EndFrame();
  Add(m, 2, 2);
  Check(!m.Match(false), "independent reference topology");
  m.EndFrame(true);
  Add(m, 3, 1);
  Check(m.Match(false) == 1, "endpoint pairs directly to anchor across reference");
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
  Check(m.Counters().dropped == 2 && !m.Counters().draws, "count rejected geometry separately");
  m.EndFrame();
  // Same number captured, different part dropped. Neither direction
  // across a budget-limited group is a reliable match.
  Add(m, 0);
  m.Match(true);
  m.EndFrame();
  Add(m, 2);
  huge.vertex_count = (1u << 18) - 3;
  triangle.primitives = 1;
  Check(m.Add(huge, triangle, {}, {}).buf && !Add(m, 0).buf, "partial group at the vertex budget");
  Check(!m.Match(false) && m.Counters().ambiguous == 1, "reject incomplete current group");
  m.EndFrame();
  Add(m, 0);
  Check(!m.Match(false) && m.Counters().ambiguous == 1, "reject incomplete previous group");
  m.EndFrame();
}

// Owners keep identical meshes of different objects apart, where the
// cheapest assignment by place pairs them wrongly (two of one model
// passing each other) or gives up (more than a group's worth).
void Owners(TemporalMotion& m, id<MTLDevice> dev) {
  auto buf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
  std::vector<TemporalMotion::Draw> commands;
  Add(m, 0);
  Add(m, 3);
  m.Match(true);
  m.EndFrame();
  Add(m, 3);
  Add(m, 0);
  m.Match(false);
  auto batch = m.Pack(false, buf, 0, commands);
  Check(batch.count == 2 && batch.draws[0].previous == 3 && batch.draws[1].previous == 0,
        "without owners, crossing objects pair by place");
  m.EndFrame();
  Add(m, 0, 1, false, 0, 1);
  Add(m, 3, 1, false, 0, 2);
  m.Match(true);
  m.EndFrame();
  Add(m, 3, 1, false, 0, 1);
  Add(m, 0, 1, false, 0, 2);
  Check(m.Match(false) == 2 && m.Counters().owned == 2, "owned instances match");
  batch = m.Pack(false, buf, 0, commands);
  Check(batch.count == 2 && batch.draws[0].previous == 0 && batch.draws[1].previous == 3,
        "crossing objects pair by owner");
  m.EndFrame();
  Add(m, 3, 1, false, 0, 1);
  m.Match(false);
  m.EndFrame();
  Add(m, 3);
  Check(!m.Match(false), "an owned draw never pairs with an unowned one");
  m.EndFrame();
  Add(m, 3, 1, false, 0, 1);
  m.Match(true);
  m.EndFrame();
  Add(m, 3, 1, false, 0, 2);
  Check(!m.Match(false), "nor with another owner's");
  m.EndFrame();
  // A crowd of one model: no group exceeds the assignment's limit.
  for (int frame = 0; frame < 2; ++frame) {
    for (int j = 0; j < 12; ++j) Add(m, float(j) * .5f + frame * .25f, 1, true, 0, 100 + j);
    Check(m.Match(frame == 0) == (frame ? 12u : 0u) && m.Counters().ambiguous == 0, "owned crowd");
    m.EndFrame();
  }
  // Same owner, same origin. On a replacement only the surviving
  // mesh may inherit history. The replacement is marked for one frame.
  std::vector<TemporalMotion::OwnerStats> owners;
  for (int i = 0; i < 3; ++i) {
    Add(m, 1, 1, false, 0, 9);
    Add(m, 1, i ? 3 : 2, false, 0, 9);
    Check(m.Match(false, true) == 2, "replacement still draws the mask");
    m.DescribeOwners(owners);
    unsigned fresh = i == 0 ? 2 : i == 1 ? 1 : 0;
    Check(owners.size() == 1 && owners[0].owner == 9 && owners[0].triangles == 2 &&
              owners[0].draws == 2 && owners[0].new_draws == fresh && owners[0].reused_new == 0 &&
              owners[0].matched == 2 - fresh, "owner summary tracks mesh replacement and recovery");
    if (i == 1) {
      batch = m.Pack(true, buf, 0, commands);
      Check(batch.count == 2 && batch.draws[0].previous == 0 && batch.draws[1].previous == UINT32_MAX,
            "replacement never reads old mesh positions");
    }
    m.EndFrame();
  }
  // Two wheels of one owner still pair by place, whatever the order.
  Add(m, 0, 1, false, 0, 7);
  Add(m, 2.7f, 1, false, 0, 7);
  m.Match(true);
  m.EndFrame();
  Add(m, 4.7f, 1, false, 0, 7);
  Add(m, 2.f, 1, false, 0, 7);
  m.Match(false);
  batch = m.Pack(false, buf, 0, commands);
  Check(batch.count == 2 && batch.draws[0].previous == 3 && batch.draws[1].previous == 0,
        "an owner's repeated parts");
  m.EndFrame();
  // Parts placed outside the world register share its origin: one owner's
  // keep their order, anyone else's stay ambiguous.
  for (uint64_t owner : {uint64_t(0), uint64_t(8)}) {
    for (int frame = 0; frame < 2; ++frame) {
      for (int j = 0; j < 4; ++j) Add(m, 0, 1, false, 0, owner);
      m.Match(frame == 0);
      if (frame) {
        batch = m.Pack(false, buf, 0, commands);
        if (owner)
          Check(m.Counters().matched == 4 && batch.count == 4 && batch.draws[0].previous == 0 &&
                    batch.draws[1].previous == 3 && batch.draws[2].previous == 6 && batch.draws[3].previous == 9,
                "one owner's coincident parts keep their order");
        else
          Check(!m.Counters().matched && m.Counters().ambiguous == 4, "unowned coincident parts");
      }
      m.EndFrame();
    }
  }
  // An owner's order is no excuse for a costlier pairing: a near tie where
  // keeping the order would cost more stays ambiguous.
  Add(m, 0, 1, false, 0, 9);
  Add(m, 1, 1, false, 0, 9);
  Add(m, 2, 1, false, 0, 9);
  m.Match(true);
  m.EndFrame();
  Add(m, 2, 1, false, 0, 9);
  Add(m, 1, 1, false, 0, 9);
  Add(m, 1, 1, false, 0, 9);
  Check(!m.Match(false) && m.Counters().ambiguous == 3, "order only among the cheapest");
  m.EndFrame();
}

// Exercise the translated position shader twice, as a real depth writer
// and as a non-rasterizing capture. A synthetic blend changes with vertex
// and time. Vary w so a difference in depth math loses whole triangles.
void CaptureReplay(TemporalMotion& motion, id<MTLCommandQueue> queue) {
  namespace hlsl = recomp::hlsl;
  id<MTLDevice> dev = queue.device;
  hlsl::Program vs;
  vs.glsl = R"(
layout(std140, R_FLOAT_BINDING) uniform Bones { vec4 a, b, zrow, wrow; };
void main() {
  vec4 v = r_fetch(0);
  vec4 p = mix(v + a, v + b, v.z);
  p.zw = vec2(dot(p, zrow), dot(p, wrow));
  gl_Position = r_position(p);
}
)";
  auto pipeline = [&](bool capture) -> id<MTLRenderPipelineState> {
    std::string source = "#version 450\n" + MetalShaderPrelude(vs.stage) +
        (capture ? MetalCaptureDefines() + hlsl::VertexWithCapturedPosition(vs) : vs.glsl);
    std::vector<uint32_t> spirv;
    std::string msl, log;
    if (!GlslToSpirv(source, ShaderStage::Vertex, &spirv, &log) ||
        !SpirvToMsl(spirv, &msl, &log, {.disable_rasterization = capture})) {
      Check(false, log.c_str());
      return nil;
    }
    NSError* error = nil;
    auto lib = [dev newLibraryWithSource:@(msl.c_str()) options:TemporalPositionOptions() error:&error];
    if (!lib) return nil;
    auto pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [lib newFunctionWithName:@"main0"];
    pd.rasterizationEnabled = !capture;
    if (!capture) pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    return [dev newRenderPipelineStateWithDescriptor:pd error:&error];
  };
  auto scene = pipeline(false), capture = pipeline(true);
  if (!scene || !capture) return Check(false, "translated depth and capture pipelines");
  constexpr int size = 128;
  auto texture = [&](MTLPixelFormat format) {
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:size height:size mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModePrivate;
    return [dev newTextureWithDescriptor:td];
  };
  auto depth = texture(MTLPixelFormatDepth32Float), mv = texture(MTLPixelFormatRG16Float);
  auto ds = [MTLDepthStencilDescriptor new];
  ds.depthWriteEnabled = YES;
  ds.depthCompareFunction = MTLCompareFunctionAlways;
  auto write = [dev newDepthStencilStateWithDescriptor:ds];
  constexpr int cells = 24, side = cells + 1, count = side * side;
  float vertices[3 + count][4] = {};
  uint16_t indices[6 * cells * cells];
  for (int j = 0; j < count; ++j) {
    const float w = 6.3456f + .037325f * (j * 17 % 107);
    float* v = vertices[3 + j];
    v[0] = w * ((j % side) * (1.89f / cells) - .945f);
    v[1] = w * ((j / side) * (1.89f / cells) - .945f);
    v[2] = .01f * (j * 7 % 100);
    v[3] = w;
  }
  for (int i = 0; i < cells * cells; ++i) {
    const int first = i + i / cells;
    int k = i * 6;
    for (int offset : {0, 1, side, 1, side + 1, side}) indices[k++] = uint16_t(first + offset);
  }
  auto ib = [dev newBufferWithBytes:indices length:sizeof indices options:MTLResourceStorageModeShared];
  auto storage = [dev newBufferWithLength:2 * sizeof indices options:MTLResourceStorageModeShared];
  constexpr int bytes = size * size * 4;
  auto read = [dev newBufferWithLength:2 * bytes options:MTLResourceStorageModeShared];
  for (int mode : {1, 2}) {
    auto cmd = [queue commandBuffer];
    auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.depthAttachment.texture = depth;
    rp.depthAttachment.clearDepth = 0;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.storeAction = MTLStoreActionStore;
    auto e = [cmd renderCommandEncoderWithDescriptor:rp];
    [e setDepthStencilState:write];
    struct {
      int input[16][4];
      float pixel[4], clip[6][4];
      int mask[4];
      float depth[4];
    } state = {{{0, 16, 3, 0}}, {1.f / size, 1.f / size, .00314f, -.00577f}, {}, {0, mode}, {.051f, .002f}};
    [e setVertexBytes:&state length:sizeof state atIndex:2];
    auto vb = [dev newBufferWithBytes:vertices length:sizeof vertices options:MTLResourceStorageModeShared];
    [e setVertexBuffer:vb offset:0 atIndex:3];
    for (int frame = 0; frame < 2; ++frame) {
      const float bones[][4] = {{frame ? .02f : -.44f, .04f, 0, .0023f},
                                {frame ? .06f : -.26f, .01f, 0, -.0311f},
                                {.007112f, .009233f, -.009103f, .98856f}, {.007126f, .009252f, -.00912f, .99514f}};
      [e setVertexBytes:bones length:sizeof bones atIndex:0];
      if (frame) {
        [e setRenderPipelineState:scene];
        [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:std::size(indices) indexType:MTLIndexTypeUInt16
                     indexBuffer:ib indexBufferOffset:0 instanceCount:1 baseVertex:3 baseInstance:0];
      }
      RtMeshKey k;
      k.base_vertex = 3;
      k.min_index = 3;
      k.vertex_count = count;
      k.primitives = std::size(indices) / 3;
      RtGeometry g;
      g.base_vertex = 3;
      g.indices = indices;
      g.primitives = k.primitives;
      TemporalMotion::Raster raster{};
      std::memcpy(raster.pixel, state.pixel, sizeof state.pixel);
      std::memcpy(raster.depth, state.depth, sizeof state.depth);
      raster.depth[3] = float(mode);
      auto slot = motion.Add(k, g, {{}, 123, true}, raster);
      const int range[] = {3, count, 0, 0};
      [e setRenderPipelineState:capture];
      [e setVertexBuffer:slot.buf offset:slot.capture_off atIndex:kMetalCaptureBuffer];
      [e setVertexBytes:range length:sizeof range atIndex:kMetalCaptureRangeBuffer];
      [e drawPrimitives:MTLPrimitiveTypePoint vertexStart:3 vertexCount:count];
      motion.Match(!frame);
      if (!frame) motion.EndFrame();
    }
    [e endEncoding];
    rp.depthAttachment.loadAction = MTLLoadActionLoad;
    rp.colorAttachments[0].texture = mv;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    e = [cmd renderCommandEncoderWithDescriptor:rp];
    std::vector<TemporalMotion::Draw> draws;
    auto batch = motion.Pack(false, storage, 0, draws);
    batch.Encode(e);
    [e endEncoding];
    auto blit = [cmd blitCommandEncoder];
    for (int i = 0; i < 2; ++i)
      [blit copyFromTexture:(i ? mv : depth) sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(size, size, 1) toBuffer:read destinationOffset:i * bytes
       destinationBytesPerRow:size * 4 destinationBytesPerImage:bytes];
    [blit endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    Check(cmd.status == MTLCommandBufferStatusCompleted, "translated replay GPU completion");
    const auto* z = static_cast<const float*>(read.contents);
    const auto* flow = reinterpret_cast<const _Float16*>(z + size * size);
    // Independent CPU projection of the two deformed meshes. Locate each
    // pixel in the current triangle, then use its perspective-correct
    // weights to project the same surface point in the preceding frame.
    struct Vertex {
      double x, y, w, old_x, old_y, old_w;
    } projected[count];
    for (int j = 0; j < count; ++j) {
      auto* v = vertices[3 + j];
      double t = v[2], x = v[0] + .02 + .04 * t, y = v[1] + .04 - .03 * t;
      double old_x = v[0] - .44 + .18 * t;
      double w = .007126 * x + .009252 * y - .00912 * t + .99514 * (v[3] + .0023 - .0334 * t);
      projected[j] = {(1 + x / w + state.pixel[0] + state.pixel[2]) * size / 2,
                      (1 - y / w + state.pixel[1] + state.pixel[3]) * size / 2,
                      w, old_x, y, w + .007126 * (old_x - x)};
    }
    std::vector<double> errors;
    int covered = 0, failed = 0;
    for (int i = 0; i < size * size; ++i) {
      const float dx = float(flow[2 * i]), dy = float(flow[2 * i + 1]);
      if (z[i] > 0) ++covered;
      if (z[i] > 0 ? !(dx < -.015f && dx > -.04f) : dx != 0 || dy != 0) ++failed;
    }
    for (size_t i = 0; i < std::size(indices); i += 3) {
      const auto& a = projected[indices[i]];
      const auto& b = projected[indices[i + 1]];
      const auto& c = projected[indices[i + 2]];
      auto edge = [](Vertex p, Vertex q, double x, double y) {
        return (q.x - p.x) * (y - p.y) - (q.y - p.y) * (x - p.x);
      };
      double area = edge(a, b, c.x, c.y);
      for (int y = int(std::min({a.y, b.y, c.y})); y <= std::max({a.y, b.y, c.y}); ++y)
        for (int x = int(std::min({a.x, b.x, c.x})); x <= std::max({a.x, b.x, c.x}); ++x) {
          if (x < 0 || x >= size || y < 0 || y >= size || z[y * size + x] <= 0) continue;
          double u = edge(b, c, x + .5, y + .5) / area, v = edge(c, a, x + .5, y + .5) / area;
          double t = 1 - u - v;
          if (std::min({u, v, t}) < 0) continue;
          u /= a.w;
          v /= b.w;
          t /= c.w;
          double w = u * a.old_w + v * b.old_w + t * c.old_w;
          double ox = (u * a.old_x + v * b.old_x + t * c.old_x) / w;
          double oy = (u * a.old_y + v * b.old_y + t * c.old_y) / w;
          double dx = (1 + ox + state.pixel[0] + state.pixel[2]) * size / 2 - (x + .5);
          double dy = (1 - oy + state.pixel[1] + state.pixel[3]) * size / 2 - (y + .5);
          auto* mv = flow + 2 * (y * size + x);
          double error = std::hypot(dx - size * float(mv[0]), dy - size * float(mv[1]));
          if (!std::isfinite(error)) ++failed;
          else errors.push_back(error);
        }
    }
    std::sort(errors.begin(), errors.end());
    double p95 = errors.empty() ? INFINITY : errors[errors.size() * 95 / 100];
    std::printf("depth mode %d: %d covered, %d incorrect, %zu CPU comparisons, p95 EPE %.5f px\n",
                mode, covered, failed, errors.size(), p95);
    Check(covered > 13000 && !failed, "all visible animated samples move, background stays still");
    Check(errors.size() >= covered * .99 && p95 < .5, "deformed mesh endpoint accuracy");
    motion.EndFrame();
  }
}

struct Case {
  int mode = 0;
  bool masked = true, occluded = false, behind = false, deform = false, missing = false;
  bool offscreen = false, mask_only = false, stationary = false, excessive = false;
};

void Render(TemporalMotion& m, id<MTLCommandQueue> queue, Case scenario) {
  const auto [mode, masked, occluded, behind, deform, missing, offscreen, mask_only, stationary, excessive] = scenario;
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
        if (stationary) {
          v[0] += .375f;  // leave the same +.0625 UV shift as the camera
          v[1] -= .125f;
        }
        if (behind) v[3] = -1;
        if (excessive) v[0] -= 1.f;
        if (offscreen) v[0] -= .749f;  // x=-1.011 with |mv.x| < 0.5 at pixel 16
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
  std::vector<TemporalMotion::Draw> commands;
  auto batch = m.Pack(masked, storage, 16, commands, mask_only);
  auto motion = tex(MTLPixelFormatRG16Float), mask = tex(MTLPixelFormatR8Unorm);
  // A one-ULP nearer surface must still reject the replay. A depth
  // tolerance here would leak the occluded object's motion through it.
  const float nearer = std::nextafter(.25f, mode ? 1.f : 0.f);
  auto scene = depth(occluded ? nearer : .25f);
  auto reference = depth((missing || behind || offscreen || excessive || mask_only) ? .25f : .7f);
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
  const bool valid = !behind && !excessive && !occluded && !missing && !mask_only;
  // Pixel 16's centre in NDC is 1/32, before raster shifts x = -.012.
  float x = -.125f + (deform ? .25f * (1.f - .012f) / 4.f : 0);
  if (offscreen) x = -.4995f;
  // One RG16Float step near |mv| = .5 is 1/4096.
  Check(std::abs(float(v[0]) - (valid ? x : .0625f)) <= 1.f / 4096 &&
        std::abs(float(v[1]) - (valid ? -.0625f : 0)) < .0002f, "previous - current UV, no jitter");
  if (masked) {
    bool reactive = behind || excessive || occluded || missing || offscreen || (mask_only && !stationary);
    Check(static_cast<const uint8_t*>(read.contents)[256] == (reactive ? 255 : 0), "per-pixel history validity");
  }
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
    Owners(motion, device);
    Add(motion, 0);
    Add(motion, 2.7f);
    motion.Match(true);
    motion.EndFrame();
    Add(motion, 2.f);
    Add(motion, 4.7f);
    motion.Match(false, true);
    auto storage = [device newBufferWithLength:1024 options:MTLResourceStorageModeShared];
    std::vector<TemporalMotion::Draw> commands;
    auto batch = motion.Pack(true, storage, 0, commands);
    Check(batch.count == 2 && batch.draws[0].previous == 0 && batch.draws[1].previous == 3,
          "shared mesh moved more than half the part spacing");
    motion.EndFrame();
    Add(motion, 3);
    Add(motion, 3.0001f);
    Check(!motion.Match(false) && motion.Counters().ambiguous == 2, "reject near-tied global assignments");
    motion.EndFrame();
    for (int i = 0; i < 2; ++i) {
      for (int j = 0; j < 9; ++j) Add(motion, float(j));
      Check(motion.Match(false, true) == 9 && !motion.Counters().matched, "large groups fall back");
      motion.EndFrame();
    }
    auto queue = [device newCommandQueue];
    CaptureReplay(motion, queue);
    Render(motion, queue, {.masked = false});
    Render(motion, queue, {.mode = 1});
    Render(motion, queue, {.mode = 2, .deform = true});
    Render(motion, queue, {.occluded = true});
    Render(motion, queue, {.mode = 2, .occluded = true});
    Render(motion, queue, {.behind = true, .deform = true});
    Render(motion, queue, {.mode = 2, .deform = true, .missing = true});
    Render(motion, queue, {.offscreen = true});
    Render(motion, queue, {.excessive = true});
    Render(motion, queue, {.mask_only = true});
    Render(motion, queue, {.mask_only = true, .stationary = true});
    Render(motion, queue, {.behind = true, .mask_only = true});
    return failures != 0;
  }
}
