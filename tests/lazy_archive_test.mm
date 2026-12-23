// RECOMP_ARCHIVE_LAZY: earlier runs' pipeline archives left closed until Metal's own cache
// proves empty. Each "run" is an archive object of its own on one folder, as in metal_archive_test. Without a Metal device: 77.
#define private public  // the rule for "proves empty" is given its times directly
#include "runtime/gfx/metal_archive.h"
#undef private
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
using recomp::gfx::PipelineArchive;
static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL line %d: %s\n", __LINE__, #x); failures++; } } while (0)
static id<MTLDevice> dev;
static id<MTLLibrary> lib;
static std::string dir;
static PipelineArchive::Options Opt(bool lazy, double cold_ms) {
  PipelineArchive::Options o;
  o.dir = dir;
  o.scope = "format=2\napp=lazy_archive_test\nos=1\ngpu=x\n";
  o.lazy = lazy;
  o.cold_ms = cold_ms;
  return o;
}
static bool Build(PipelineArchive& a, int i, bool* found = nullptr) {
  MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
  d.vertexFunction = [lib newFunctionWithName:@"v"];
  d.fragmentFunction = [lib newFunctionWithName:[NSString stringWithFormat:@"f%d", i]];
  d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
  NSError* e = nil;
  return a.Build(d, uint64_t(1000 + i), &e, found) != nil;
}
static std::string File(int shard, const char* suffix) {  // (not by an archive object: that would take the folder's lock)
  const std::string end = "-" + std::to_string(shard) + suffix;
  for (NSString* n in [NSFileManager.defaultManager contentsOfDirectoryAtPath:@(dir.c_str()) error:nil])
    if ([n hasSuffix:@(end.c_str())]) return dir + "/" + n.UTF8String;
  return {};
}
static long Keys(int shard) {  // -1: no such file
  struct stat st {};
  return stat(File(shard, ".keys").c_str(), &st) ? -1 : long(st.st_size / 8);
}
static bool OpenedWithin(PipelineArchive& a, size_t shards, int tenths) {
  for (int i = 0; i < tenths; i++, usleep(100000))
    if (a.TakeStats().shards == shards) return true;
  return false;
}
int main() {
  @autoreleasepool {
    dev = MTLCreateSystemDefaultDevice();
    if (!dev) return 77;
    char t[] = "/tmp/lazy_archive.XXXXXX";
    dir = mkdtemp(t);
    NSMutableString* s = [@"#include <metal_stdlib>\nusing namespace metal;\nstruct V { float4 p [[position]]; };\n"
                           "vertex V v(uint i [[vertex_id]]) { V o; o.p = float4(i & 1, i >> 1, 0, 1); return o; }\n" mutableCopy];
    for (int i = 0; i < 60; i++) [s appendFormat:@"fragment float4 f%d(V i [[stage_in]]) { return cos(i.p.xyxy * %d.5); }\n", i, i];
    NSError* e = nil;
    lib = [dev newLibraryWithSource:s options:nil error:&e];
    if (!lib) return std::printf("%s\n", e.localizedDescription.UTF8String), 1;
    {  // 1: as ever: 40 pipelines kept.
      auto a = PipelineArchive::Open(dev, Opt(false, 5));
      a->WaitLoaded();
      for (int i = 0; i < 40; i++) CHECK(Build(*a, i));
      a->CloseAndWait();
    }
    CHECK(Keys(0) == 40);
    const std::string shard0 = File(0, ".bin"), keys0 = File(0, ".keys");
    struct stat before {}, after {};
    stat(shard0.c_str(), &before);
    timeval old[2] = {{1000000, 0}, {1000000, 0}};
    utimes(keys0.c_str(), old);
    {  // 2: closed, and Metal's cache has them: stays closed; they are not kept again; new ones are saved; the shard counts as used.
      auto a = PipelineArchive::Open(dev, Opt(true, 1e9));
      a->WaitLoaded();
      bool found = true;
      for (int i = 0; i < 40; i++) {
        CHECK(Build(*a, i, &found));
        CHECK(!found);
      }
      CHECK(a->Pending() == 0);
      CHECK(!a->Listed(1000));  // no caller may count on finding it at once
      for (int i = 40; i < 50; i++) CHECK(Build(*a, i));
      const auto st = a->TakeStats();
      CHECK(st.shards == 0 && st.closed == 1 && st.hits == 0);
      a->CloseAndWait();
    }
    CHECK(Keys(0) == 40 && Keys(1) == 10);
    stat(shard0.c_str(), &after);
    CHECK(before.st_size == after.st_size && before.st_mtimespec.tv_sec == after.st_mtimespec.tv_sec && before.st_ino == after.st_ino);
    stat(keys0.c_str(), &after);
    CHECK(after.st_mtimespec.tv_sec > 1000000);
    {  // 3: Metal's cache empty (every build counts as slow): opened after a few, then found there.
      auto a = PipelineArchive::Open(dev, Opt(true, 0));
      a->WaitLoaded();
      for (int i = 0; i < int(PipelineArchive::kColdBuilds) - 1; i++) CHECK(Build(*a, i));
      a->WaitLoaded();
      CHECK(a->TakeStats().shards == 0);
      CHECK(Build(*a, 20));
      CHECK(OpenedWithin(*a, 2, 100));
      bool found = false;
      CHECK(Build(*a, 5, &found) && found);
      CHECK(Build(*a, 45, &found) && found);
      CHECK(Build(*a, 50, &found) && !found);
      CHECK(a->TakeStats().closed == 0);
      a->CloseAndWait();
    }
    CHECK(Keys(2) == 1);
    {  // 4: the rule itself: some slow ones among many do not open it, a quarter does.
      auto a = PipelineArchive::Open(dev, Opt(true, 5));
      a->WaitLoaded();
      for (int i = 0; i < 40; i++) a->MadeWithoutShard(1000000);
      for (int i = 0; i < 10; i++) a->MadeWithoutShard(50000000);
      CHECK(!OpenedWithin(*a, 3, 5));
      for (int i = 0; i < 4; i++) a->MadeWithoutShard(50000000);
      CHECK(OpenedWithin(*a, 3, 100));
      a->MadeWithoutShard(50000000);  // once only
      a->CloseAndWait();
    }
    {  // 5: closed at once, before anything was looked for.
      auto a = PipelineArchive::Open(dev, Opt(true, 0));
      a->Close(2.0);
    }
    {  // 6: a damaged shard is noticed and removed when opened; its pipelines are still made.
      FILE* f = std::fopen(shard0.c_str(), "r+b");
      for (int i = 0; i < 64; i++) std::fputs("no archive ", f);
      std::fclose(f);
      auto a = PipelineArchive::Open(dev, Opt(true, 0));
      a->WaitLoaded();
      for (int i = 0; i < 8; i++) CHECK(Build(*a, i));
      CHECK(OpenedWithin(*a, 2, 100));
      CHECK(access(shard0.c_str(), F_OK) != 0);
      a->CloseAndWait();
    }
    {  // 7: without the option: as before, everything looked in.
      auto a = PipelineArchive::Open(dev, Opt(false, 0));
      a->WaitLoaded();
      bool found = false;
      CHECK(Build(*a, 45, &found) && found);
      CHECK(a->TakeStats().closed == 0);
      a->CloseAndWait();
    }
    [NSFileManager.defaultManager removeItemAtPath:@(dir.c_str()) error:nil];
    std::printf(failures ? "%d checks failed\n" : "lazy_archive_test: all checks passed\n", failures);
    return failures ? 1 : 0;
  }
}
