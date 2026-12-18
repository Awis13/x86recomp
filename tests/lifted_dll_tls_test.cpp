// Static TLS in 32-bit lifted DLLs: mapping such a DLL writes its TLS index
// to the DLL's AddressOfIndex, and every guest thread finds its own block,
// a copy of the template, at that index of the array at fs:[0x2C].
// Usage: lifted_dll_tls_test <dir for its DLL files> [callbacks | slots].
// With "callbacks", maps a DLL whose TLS directory lists a callback; with
// "slots", 64 DLLs with static TLS, one more than the TLS array has slots
// for after the EXE's. The runtime refuses both (ctest expects the fatal
// error).
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "pe_image_builder.h"
#include "runtime/runtime.h"
#include "runtime/hle/kernel32_state.h"

using namespace recomp;

namespace {

constexpr uint32_t kTemplate0 = 0x11223344, kTemplate1 = 0x55667788;
constexpr uint32_t kIndexSentinel = 0xDEADBEEF;  // AddressOfIndex in the file
constexpr uint32_t kZeroFill = 8;

// Where the pieces of the DLL's one section (.data, RVA 0x1000) are.
constexpr uint32_t kRawRva = 0x1000;        // template: two dwords
constexpr uint32_t kIndexRva = 0x1010;      // AddressOfIndex
constexpr uint32_t kDirRva = 0x1020;        // IMAGE_TLS_DIRECTORY32
constexpr uint32_t kCallbacksRva = 0x1040;  // null-terminated callback list

// A minimal PE32 i386 DLL with no code, no imports and a TLS directory.
// Its callback list is empty unless `with_callback`, as for compilers that
// always emit the list.
pe_test::Image TlsDll(uint32_t base, bool with_callback) {
  pe_test::Image d(base, true);
  d.AddSection(".data", 0x1000, 0x200, pe_test::kData);
  d.Put32(kRawRva, kTemplate0);
  d.Put32(kRawRva + 4, kTemplate1);
  d.Put32(kIndexRva, kIndexSentinel);
  d.SetTls(kDirRva, kRawRva, kRawRva + 8, kIndexRva, kCallbacksRva, kZeroFill);
  if (with_callback) d.Put32(kCallbacksRva, base + 0x1080);
  return d;
}

// What lifted code does for a __declspec(thread) variable of the DLL:
// fs:[0x2C] is the thread's TLS array, the DLL's index selects its block.
// 0 if the index was never written.
gaddr BlockOf(const Thread* t, gaddr index_va) {
  const uint32_t index = Rd32(index_va);
  if (index == kIndexSentinel) return 0;
  const gaddr array = Rd32(t->ctx.fs_base + 0x2C);
  return Rd32(array + 4 * index);
}

int g_failures = 0;
void Check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_failures;
  }
}

bool HoldsTemplate(gaddr block) {
  if (!block) return false;
  bool zero = true;
  for (uint32_t i = 0; i < kZeroFill; i++) zero = zero && Rd8(block + 8 + i) == 0;
  return Rd32(block) == kTemplate0 && Rd32(block + 4) == kTemplate1 && zero;
}

}  // namespace

int main(int argc, char** argv) {
  namespace fs = std::filesystem;
  if (argc < 2) return 2;
  const std::string mode = argc > 2 ? argv[2] : "";
  const bool callbacks = mode == "callbacks";
  const fs::path root = fs::path(argv[1]) / ("lifted_dll_tls" + (mode.empty() ? "" : "_" + mode));
  fs::create_directories(root / "data");
  setenv("XDG_DATA_HOME", (root / "data").c_str(), 1);

  g_proc = new Process;
  g_proc->game.id = "lifted_dll_tls_test";
  if (!g_proc->mem.Reserve(32)) return 2;
  g_proc->mem.Commit(kThunkBase, kThunkRegionSize, Prot::R);
  g_proc->mem.Commit(kPebVa, 0x1000, Prot::RW);

  if (mode == "slots") {
    // Slots 1 to 63 go to the first 63 DLLs, in order; the 64th has none.
    for (uint32_t i = 1; i <= 64; i++) {
      const std::string name = "t" + std::to_string(i) + ".dll";
      const gaddr base = 0x10000000 + 0x10000 * i;
      if (!TlsDll(base, false).Write(root / name)) return 2;
      Module& m = g_proc->modules.emplace_back();
      m.name = name;
      m.host_path = (root / name).string();
      MapModule(m);
      if (m.tls_index != int(i) || Rd32(base + kIndexRva) != i) {
        std::fprintf(stderr, "FAIL: %s did not get TLS slot %u\n", name.c_str(), i);
        return 1;
      }
    }
    std::fprintf(stderr, "FAIL: a DLL got a TLS slot past the end of the array\n");
    return 1;
  }

  constexpr gaddr kBaseA = 0x10000000, kBaseB = 0x10100000;
  const std::string path_a = (root / "a.dll").string(), path_b = (root / "b.dll").string();
  if (!TlsDll(kBaseA, callbacks).Write(path_a) || !TlsDll(kBaseB, false).Write(path_b)) return 2;
  // As at startup: every lifted DLL is mapped before any thread exists.
  for (const auto& [name, path] : {std::pair{"a.dll", path_a}, std::pair{"b.dll", path_b}}) {
    Module& m = g_proc->modules.emplace_back();
    m.name = name;
    m.host_path = path;
  }
  for (Module& m : g_proc->modules) MapModule(m);
  if (callbacks) {
    std::fprintf(stderr, "FAIL: a DLL with a TLS callback was mapped\n");
    return 1;
  }
  g_proc->vm.Init(&g_proc->mem, 0x10000, kThunkBase);
  for (const Module& m : g_proc->modules)
    g_proc->vm.MarkReserved(m.img.image_base, m.img.image_size);
  InitKernel32State();

  Module& a = g_proc->modules[0];
  const gaddr index_a = kBaseA + kIndexRva, index_b = kBaseB + kIndexRva;
  Check(a.img.has_tls && a.img.tls.index_va == index_a, "the TLS directory was not read");
  Check(Rd32(index_a) != kIndexSentinel && Rd32(index_b) != kIndexSentinel,
        "the TLS index was not written to AddressOfIndex");
  Check(Rd32(index_a) != 0 && Rd32(index_b) != 0, "a DLL got slot 0, which is the EXE's");
  Check(Rd32(index_a) != Rd32(index_b), "two DLLs got the same TLS index");

  Thread* t1 = CreateGuestThread(0x10000);
  Thread* t2 = CreateGuestThread(0x10000);
  const gaddr a1 = BlockOf(t1, index_a), a2 = BlockOf(t2, index_a);
  const gaddr b1 = BlockOf(t1, index_b), b2 = BlockOf(t2, index_b);
  if (!(a1 && a2 && b1 && b2)) {
    std::fprintf(stderr, "FAIL: a thread has no TLS block for a DLL\n");
    return 1;
  }
  Check(a1 != a2 && b1 != b2, "two threads share a TLS block");
  Check(a1 != b1, "one thread has the same block for two DLLs");
  Check(HoldsTemplate(a1) && HoldsTemplate(a2) && HoldsTemplate(b1) && HoldsTemplate(b2),
        "a block does not hold the template followed by its zero fill");
  // A thread's writes stay in its own block.
  const uint32_t a2_before = Rd32(a2), b1_before = Rd32(b1);
  Wr32(a1, 0xCAFEF00D);
  Check(Rd32(a2) == a2_before && Rd32(b1) == b1_before,
        "a write to one thread's block reached another block");

  // A thread created later gets a fresh copy of the template, not a copy
  // of another thread's block.
  Thread* t3 = CreateGuestThread(0x10000);
  const gaddr a3 = BlockOf(t3, index_a);
  Check(a3 && a3 != a1 && a3 != a2, "a later thread has no block of its own");
  Check(HoldsTemplate(a3), "a later thread's block does not hold the template");

  // After the last FreeLibrary the DLL is mapped afresh: the file's
  // AddressOfIndex is the sentinel again, so the same index must be
  // written again; threads keep the blocks they have.
  const uint32_t index_before = Rd32(index_a);
  a.stale = true;
  MapModule(a);
  Check(Rd32(index_a) == index_before, "a remapped DLL did not get its TLS index back");
  Check(BlockOf(t1, index_a) == a1 && Rd32(a1) == 0xCAFEF00D,
        "an existing thread no longer finds its block after the DLL was remapped");
  Thread* t4 = CreateGuestThread(0x10000);
  Check(HoldsTemplate(BlockOf(t4, index_a)),
        "a thread created after a remap has no template block");

  if (!g_failures) std::puts("lifted_dll_tls_test: ok");
  return g_failures ? 1 : 0;
}
