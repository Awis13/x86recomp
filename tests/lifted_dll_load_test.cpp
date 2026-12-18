// Lifted DLLs given at startup (GameConfig::lifted_dlls), run through
// RunProcess with a fake EXE and DLLs written as PE32 files:
// - "auto": a list as a port that lifts the user's mods generates it: files
//   by absolute path, below lifted_dll_dir and in the game directory, each
//   with its SHA-256. One DLL imports another (bound to its export, the
//   dependency's DllMain first), auto-loaded ones load in list order before
//   the EXE's entry point, one whose DllMain returns FALSE gets
//   DLL_PROCESS_DETACH, is unloaded and reported while the others load, a
//   file that differs from the lifted one and a missing one are left out,
//   and so is a DLL importing from one left out and one with the file name
//   of one listed before it; the log lines say why, and LoadLibrary of one
//   left out repeats it. FreeLibrary of an auto-loaded DLL detaches it.
//   SHA-256 against the FIPS 180-4 test vectors.
// - "off": the same list with <ID>_LOAD_MODS=0: nothing is loaded before
//   the entry point; LoadLibrary still works.
// - "fixed": a list as games give it (names in the game directory, no
//   file, no checksum, no auto-load): mapped, loaded only by LoadLibrary.
// - "tls_full": a mod with TLS callbacks, then 64 mods with static TLS:
//   the first and the one no slot is left for are left out, with a line
//   saying why (the first takes no slot); the game goes on.
// - "exe_needs", "twice", "bad_sha256", "fixed_callbacks": startup refuses
//   an EXE importing from a DLL left out, a DLL of a fixed list listed
//   twice, a malformed checksum, a DLL of a fixed list with TLS callbacks
//   (ctest expects the fatal error).
// The guest code is hand-written C++ in the form of lifted code (GuestFn,
// the guest stack in guest memory, imports called through their thunks).
// Usage: lifted_dll_load_test <dir for its files> <mode>.
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "pe_image_builder.h"
#include "runtime/hle/hle.h"
#include "runtime/lifted.h"
#include "runtime/runtime.h"
#include "runtime/sha256.h"

using namespace recomp;
namespace fs = std::filesystem;

namespace {

int g_failures = 0;
void Check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_failures;
  }
}

std::string g_mode;

// ---- PE32 images -----------------------------------------------------------

// Every image: .text at RVA 0x1000 (int3), .rdata at 0x2000 (exports at
// 0x2000, imports at 0x2200), .data at 0x3000 (zero).
struct ImageSpec {
  uint32_t base = 0;
  bool dll = true;
  uint32_t entry_rva = 0x1000;
  std::string name;
  std::vector<std::pair<std::string, uint32_t>> exports;  // name, RVA
  std::vector<std::pair<std::string, std::vector<std::string>>> imports;
  uint8_t fill = 0xCC;  // .text bytes: two files that differ only there
  bool tls = false;     // a static TLS directory in .data
  bool tls_callback = false;  // and a TLS callback in its list
};

pe_test::Image BuildImage(const ImageSpec& s) {
  pe_test::Image d(s.base, s.dll);
  d.AddSection(".text", 0x1000, 0x200, pe_test::kCode, s.fill);
  d.AddSection(".rdata", 0x2000, 0x400, pe_test::kReadOnlyData);
  d.AddSection(".data", 0x3000, 0x200, pe_test::kData);
  d.SetEntry(s.entry_rva);
  if (!s.exports.empty()) d.SetExports(0x2000, s.name, s.exports);
  if (!s.imports.empty()) d.SetImports(0x2200, s.imports);
  // Static TLS: a two-dword template at .data+0, the index at .data+0x10.
  if (s.tls) d.SetTls(0x3020, 0x3000, 0x3008, 0x3010, 0x3040, 0);
  if (s.tls_callback) d.Put32(0x3040, s.base + 0x1080);
  return d;
}

// ---- guest code ------------------------------------------------------------

constexpr uint32_t kExe = 0x400000, kEntry = 0x401000, kReturn = 0x401F00;
constexpr uint32_t kBaseB = 0x10000000, kBaseA = 0x10100000, kBaseC = 0x10200000,
                   kBaseD = 0x10300000, kBaseE = 0x10400000, kBaseP = 0x10500000,
                   kBaseP2 = 0x10800000, kBaseT = 0x20000000;
constexpr uint32_t kHookRva = 0x1010;
constexpr uint32_t kHookResult = 0xB00C;

std::mutex g_events_mu;
std::vector<std::string> g_events;  // DllMain calls, in order: "a+1", "a+0"
void Event(const std::string& e) {
  std::lock_guard<std::mutex> l(g_events_mu);
  g_events.push_back(e);
}
std::vector<std::string> Events() {
  std::lock_guard<std::mutex> l(g_events_mu);
  return g_events;
}

uint32_t Import(Ctx& c, const char* dll, const char* name, std::initializer_list<uint32_t> args) {
  const gaddr thunk = hle::ImportThunk(dll, name);
  for (auto it = std::rbegin(args); it != std::rend(args); ++it) {
    c.esp -= 4;
    Wr32(c.esp, *it);
  }
  c.esp -= 4;
  Wr32(c.esp, kReturn);
  Dispatch(c, uint32_t(thunk), kReturn);
  return c.eax;
}
uint32_t K32(Ctx& c, const char* name, std::initializer_list<uint32_t> args) {
  return Import(c, "kernel32.dll", name, args);
}

// DllMain(hinst, reason, reserved) of DLL `tag`: records the call, returns
// `ok` for DLL_PROCESS_ATTACH.
void DllMainOf(Ctx& c, const char* tag, bool ok) {
  const uint32_t hinst = Rd32(c.esp + 4), reason = Rd32(c.esp + 8);
  (void)hinst;
  Event(std::string(tag) + "+" + std::to_string(reason));
  c.eax = reason == 1 ? (ok ? 1 : 0) : 1;
  c.esp += 16;
}

void MainB(Ctx& c) { DllMainOf(c, "b", true); }
void HookB(Ctx& c) {  // cdecl, no arguments
  c.eax = kHookResult;
  c.esp += 4;
}
// a.dll imports b.dll!Hook and calls it from its DllMain, through its IAT.
void MainA(Ctx& c) {
  if (Rd32(c.esp + 8) == 1) {
    const Module* a = nullptr;
    for (const Module& m : g_proc->modules)
      if (m.name == "a.dll") a = &m;
    const uint32_t target =
        a && !a->img.imports.empty() ? Rd32(uint32_t(a->img.imports[0].iat_va)) : 0;
    if (target == kBaseB + kHookRva) {
      c.esp -= 4;
      Wr32(c.esp, kReturn);
      Dispatch(c, target, kReturn);
      Event(c.eax == kHookResult ? "hook" : "hook returned the wrong value");
    } else {
      Event("a's import of b.dll!Hook is not bound to the export");
    }
  }
  DllMainOf(c, "a", true);
}
void MainC(Ctx& c) { DllMainOf(c, "c", false); }
void MainD(Ctx& c) { DllMainOf(c, "d", true); }
void MainE(Ctx& c) { DllMainOf(c, "e", true); }

void MainP(Ctx& c) { DllMainOf(c, "p", true); }

uint32_t g_scratch = 0;
uint32_t Str(const std::string& s) {
  PutStr(g_scratch, s);
  return g_scratch;
}
const Module* Find(const char* name) {
  for (const Module& m : g_proc->modules)
    if (m.name == name) return &m;
  return nullptr;
}
std::string FileNameOf(Ctx& c, uint32_t hmodule) {
  const uint32_t buf = g_scratch + 0x100;
  const uint32_t n = K32(c, "GetModuleFileNameA", {hmodule, buf, 260});
  return n ? GStr(buf) : std::string();
}
void EntryAuto(Ctx& c) {
  // Before the entry point: b (a's dependency) then a, c failed and was
  // detached, p; in list order (c before a); d, e and g never ran.
  const std::vector<std::string> expected = {"c+1", "c+0", "b+1", "hook", "a+1", "p+1"};
  const std::vector<std::string> got = Events();
  Check(got == expected, "the DllMain calls before the entry point are not the expected ones");
  if (got != expected) {
    std::fprintf(stderr, "  got:");
    for (const auto& e : got) std::fprintf(stderr, " %s", e.c_str());
    std::fprintf(stderr, "\n");
  }
  Check(Find("d.dll") == nullptr && Find("e.dll") == nullptr && Find("g.dll") == nullptr,
        "a DLL left out at startup is in the module list");
  Check(!g_proc->mem.IsCommitted(kBaseD) && !g_proc->mem.IsCommitted(kBaseE) &&
            !g_proc->mem.IsCommitted(kBaseP2),
        "a DLL left out at startup is mapped");
  Check(Find("p.dll") && Find("p.dll")->img.image_base == kBaseP,
        "the first DLL of a file name is not the one kept");
  const Module *a = Find("a.dll"), *b = Find("b.dll"), *cm = Find("c.dll"), *p = Find("p.dll");
  Check(a && b && cm && p, "a listed DLL is missing");
  if (!(a && b && cm && p)) return;
  Check(a->refs == 1 && b->refs == 1 && p->refs == 1, "an auto-loaded DLL's references");
  Check(cm->refs == 0, "a DLL whose DllMain failed is still loaded");
  Check(K32(c, "GetModuleHandleA", {Str("c.dll")}) == 0, "GetModuleHandle finds a failed DLL");
  Check(K32(c, "GetModuleHandleA", {Str("d.dll")}) == 0, "GetModuleHandle finds a DLL left out");
  Check(K32(c, "GetModuleHandleA", {Str("A.DLL")}) == kBaseA,
        "GetModuleHandle of an auto-loaded DLL");
  Check(FileNameOf(c, kBaseA) == "C:\\Game\\mods\\a.dll",
        "GetModuleFileName of a DLL is not its listed path below the game directory");
  Check(FileNameOf(c, kBaseB) == "C:\\Game\\b.dll",
        "GetModuleFileName of a DLL given by host path");
  const uint32_t wbuf = g_scratch + 0x400;
  Check(K32(c, "GetModuleFileNameW", {kBaseA, wbuf, 260}) == 18 &&
            GWStr(wbuf) == u"C:\\Game\\mods\\a.dll",
        "GetModuleFileNameW of a DLL is not its listed path below the game directory");

  // LoadLibrary of the failed one: fails again (mapped afresh, attach,
  // detach), ERROR_DLL_INIT_FAILED.
  K32(c, "SetLastError", {0});
  Check(K32(c, "LoadLibraryA", {Str("c.dll")}) == 0 && K32(c, "GetLastError", {}) == 1114,
        "LoadLibrary of a DLL whose DllMain fails");
  // LoadLibrary of one left out: not found, and the log says why.
  Check(K32(c, "LoadLibraryA", {Str("d.dll")}) == 0 && K32(c, "GetLastError", {}) == 126,
        "LoadLibrary of a DLL left out did not fail with ERROR_MOD_NOT_FOUND");

  // FreeLibrary of an auto-loaded DLL: its last reference, so detached.
  K32(c, "FreeLibrary", {kBaseP});
  Check(p->refs == 0, "FreeLibrary did not unload an auto-loaded DLL");

  const std::vector<std::string> all = Events();
  const std::vector<std::string> tail(all.begin() + std::min<size_t>(all.size(), expected.size()),
                                      all.end());
  Check((tail == std::vector<std::string>{"c+1", "c+0", "p+0"}),
        "the DllMain calls after the entry point are not the expected ones");
}

void EntryOff(Ctx& c) {
  Check(Events().empty(), "a DllMain ran before the entry point with auto-loading off");
  for (const Module& m : g_proc->modules)
    Check(m.refs == 0, "a DLL is loaded with auto-loading off");
  Check(K32(c, "LoadLibraryA", {Str("a.dll")}) == kBaseA, "LoadLibrary with auto-loading off");
  Check((Events() == std::vector<std::string>{"b+1", "hook", "a+1"}),
        "LoadLibrary with auto-loading off: DllMain calls");
}

void EntryFixed(Ctx& c) {
  Check(Events().empty(), "a DllMain of a fixed-list DLL ran before the entry point");
  const Module *a = Find("a.dll"), *b = Find("b.dll");
  Check(a && b && a->refs == 0 && b->refs == 0, "fixed-list DLLs are not mapped and unloaded");
  Check(g_proc->mem.IsCommitted(kBaseA) && g_proc->mem.IsCommitted(kBaseB),
        "fixed-list DLLs are not mapped at startup");
  Check(K32(c, "GetModuleHandleA", {Str("a.dll")}) == 0, "GetModuleHandle finds a DLL not loaded");
  Check(K32(c, "LoadLibraryA", {Str("a.dll")}) == kBaseA, "LoadLibrary of a fixed-list DLL");
  Check((Events() == std::vector<std::string>{"b+1", "hook", "a+1"}),
        "LoadLibrary of a fixed-list DLL: DllMain calls");
  Check(FileNameOf(c, kBaseB) == "C:\\Game\\bin\\b.dll", "GetModuleFileName of a fixed-list DLL");
  K32(c, "FreeLibrary", {kBaseA});
  Check((Events() == std::vector<std::string>{"b+1", "hook", "a+1", "a+0", "b+0"}),
        "FreeLibrary of a fixed-list DLL: DllMain calls");
}

void EntryTlsFull(Ctx&) {
  const Module* t63 = Find("t63.dll");
  Check(t63 && t63->tls_index == 63 && Rd32(t63->img.image_base + 0x3010) == 63,
        "the last DLL a TLS slot is left for did not get it");
  Check(Find("t64.dll") == nullptr && !g_proc->mem.IsCommitted(kBaseT + 0x10000 * 64),
        "a DLL no TLS slot is left for is mapped");
  Check(Find("cb.dll") == nullptr && !g_proc->mem.IsCommitted(kBaseT),
        "a DLL with TLS callbacks is mapped");
}

void Entry(Ctx& c) {
  g_scratch = uint32_t(g_proc->vm.Reserve(0, 0x10000));
  g_proc->vm.Commit(g_scratch, 0x10000, Prot::RW);
  if (g_mode == "auto") EntryAuto(c);
  else if (g_mode == "off") EntryOff(c);
  else if (g_mode == "fixed") EntryFixed(c);
  else if (g_mode == "tls_full") EntryTlsFull(c);
  c.eax = uint32_t(g_failures);
  c.esp += 4;
}

const LiftedFn kFns[] = {
    {kEntry, Entry},
    {kBaseB + 0x1000, MainB},
    {kBaseB + kHookRva, HookB},
    {kBaseA + 0x1000, MainA},
    {kBaseC + 0x1000, MainC},
    {kBaseD + 0x1000, MainD},
    {kBaseE + 0x1000, MainE},
    {kBaseP + 0x1000, MainP},
};

void TestSha256() {
  auto hex = [](const std::string& s) {
    Sha256 h;
    h.Update(s.data(), s.size());
    return h.HexDigest();
  };
  Check(hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "SHA-256 of the empty message");
  Check(hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "SHA-256 of \"abc\"");
  Check(hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        "SHA-256 of the two-block message");
  Sha256 million;  // fed in uneven pieces across block boundaries
  const std::string a(997, 'a');
  size_t left = 1000000;
  while (left) {
    const size_t n = std::min(left, a.size());
    million.Update(a.data(), n);
    left -= n;
  }
  Check(million.HexDigest() == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
        "SHA-256 of a million 'a'");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) return 2;
  g_mode = argv[2];
  const fs::path root = fs::absolute(argv[1]) / ("lifted_dll_load_" + g_mode);
  fs::remove_all(root);  // the test's own files from an earlier run
  const fs::path game = root / "game", prepared = root / "prepared", elsewhere = root / "elsewhere";
  fs::create_directories(root / "xdg");
  setenv("XDG_DATA_HOME", (root / "xdg").c_str(), 1);

  TestSha256();

  ImageSpec exe{kExe, false, kEntry - kExe, "test.exe", {}, {}};
  if (g_mode == "exe_needs") exe.imports = {{"d.dll", {"Thing"}}};
  ImageSpec b{kBaseB, true, 0x1000, "b.dll", {{"Hook", kHookRva}}, {}};
  ImageSpec a{kBaseA, true, 0x1000, "a.dll", {}, {{"b.dll", {"Hook"}}}};
  ImageSpec cs{kBaseC, true, 0x1000, "c.dll", {}, {}};
  ImageSpec d{kBaseD, true, 0x1000, "d.dll", {{"Thing", 0x1010}}, {}};
  ImageSpec e{kBaseE, true, 0x1000, "e.dll", {}, {{"d.dll", {"Thing"}}}};
  ImageSpec p{kBaseP, true, 0x1000, "p.dll", {}, {}};
  ImageSpec d_lifted = d;
  d_lifted.fill = 0x90;  // the file it was lifted from differs in its code
  const fs::path d_lifted_path = root / "d_lifted.dll";
  if (!BuildImage(exe).Write(game / "test.exe") || !BuildImage(d_lifted).Write(d_lifted_path))
    return 2;

  GameConfig cfg;
  cfg.id = "lifted_dll_load_test";
  cfg.guest_dir = "C:\\Game";
  cfg.exe_name = "test.exe";
  using L = GameConfig::LiftedDll;
  if (g_mode == "fixed") {
    if (!BuildImage(b).Write(game / "bin" / "b.dll") || !BuildImage(a).Write(game / "a.dll"))
      return 2;
    cfg.lifted_dlls = {{"bin\\b.dll"}, {"a.dll", kBaseA}};
  } else if (g_mode == "fixed_callbacks") {
    ImageSpec cb{kBaseT, true, 0, "cb.dll", {}, {}};
    cb.tls = cb.tls_callback = true;
    if (!BuildImage(cb).Write(game / "cb.dll")) return 2;
    cfg.lifted_dlls = {{"cb.dll", kBaseT}};
  } else if (g_mode == "tls_full") {
    // Slot 0 is the EXE's: t1..t63 get one each, t64 none.
    cfg.lifted_dll_dir = prepared.string();
    ImageSpec cb{kBaseT, true, 0, "cb.dll", {}, {}};
    cb.tls = cb.tls_callback = true;
    if (!BuildImage(cb).Write(prepared / "cb.dll")) return 2;
    cfg.lifted_dlls.push_back(
        {"cb.dll", kBaseT, "cb.dll", Sha256OfFile((prepared / "cb.dll").string()), true});
    for (uint32_t i = 1; i <= 64; i++) {
      const std::string name = "t" + std::to_string(i) + ".dll";
      ImageSpec t{kBaseT + 0x10000 * i, true, 0, name, {}, {}};
      t.tls = true;
      if (!BuildImage(t).Write(prepared / name)) return 2;
      cfg.lifted_dlls.push_back(
          {name, t.base, name, Sha256OfFile((prepared / name).string()), false});
    }
  } else {
    // b by absolute host path, a and p below lifted_dll_dir, c and d (and e)
    // in the game directory; g is missing.
    const fs::path b_path = elsewhere / "b.dll";
    ImageSpec p_other = p;
    p_other.base = kBaseP2;
    if (!BuildImage(b).Write(b_path) || !BuildImage(a).Write(prepared / "a.dll") ||
        !BuildImage(p).Write(prepared / "p.dll") ||
        !BuildImage(cs).Write(game / "c.dll") || !BuildImage(d).Write(game / "d.dll") ||
        !BuildImage(e).Write(game / "e.dll") ||
        !BuildImage(p_other).Write(prepared / "other" / "p.dll"))
      return 2;
    const std::string sha_d = Sha256OfFile(d_lifted_path.string());
    const std::string missing_sha(64, '0');
    cfg.lifted_dll_dir = prepared.string();
    cfg.lifted_dlls = {
        {"b.dll", kBaseB, b_path.string(), Sha256OfFile(b_path.string()), false},
        {"c.dll", kBaseC, "", Sha256OfFile((game / "c.dll").string()), true},
        {"mods\\a.dll", kBaseA, "a.dll", Sha256OfFile((prepared / "a.dll").string()), true},
        {"d.dll", kBaseD, "", sha_d, true},
        {"e.dll", kBaseE, "", Sha256OfFile((game / "e.dll").string()), true},
        {"g.dll", 0x10600000, "g.dll", missing_sha, true},
        {"p.dll", kBaseP, "p.dll", Sha256OfFile((prepared / "p.dll").string()), true},
        // Another mod's file of the same name: left out, p stays.
        {"other\\p.dll", kBaseP2, "other/p.dll",
         Sha256OfFile((prepared / "other" / "p.dll").string()), true},
    };
    if (g_mode == "off") setenv("LIFTED_DLL_LOAD_TEST_LOAD_MODS", "0", 1);
    if (g_mode == "twice") cfg.lifted_dlls.push_back({"bin\\B.DLL"});
    if (g_mode == "bad_sha256") cfg.lifted_dlls[1].sha256 = "c0ffee";
  }

  RegisterLiftedFunctions(kFns, sizeof kFns / sizeof kFns[0]);
  // The modes that end in a fatal error leave its message on stderr.
  if (g_mode != "auto" && g_mode != "off" && g_mode != "fixed" && g_mode != "tls_full") {
    RunProcess(cfg, (game / "test.exe").string(), game.string());
    std::fprintf(stderr, "FAIL: startup did not refuse the configuration\n");
    return 1;
  }

  // The runtime's log lines are checked too: stderr goes to a file.
  const fs::path log = root / "stderr.txt";
  std::fflush(stderr);
  const int saved = dup(2);
  FILE* lf = std::fopen(log.c_str(), "w");
  if (!lf || saved < 0) return 2;
  dup2(fileno(lf), 2);

  const int code = RunProcess(cfg, (game / "test.exe").string(), game.string());

  std::fflush(stderr);
  dup2(saved, 2);
  std::ifstream in(log);
  const std::string text((std::istreambuf_iterator<char>(in)), {});
  std::fputs(text.c_str(), stderr);
  auto has = [&](const std::string& line) { return text.find(line + "\n") != std::string::npos; };
  if (code != 0) Check(false, "the guest checks failed (see above)");
  if (g_mode == "auto") {
    const std::string differs =
        "the file differs from the one this game was built with (SHA-256 of " +
        (game / "d.dll").string() + ": " + Sha256OfFile((game / "d.dll").string()) +
        ", expected " + Sha256OfFile(d_lifted_path.string()) + ")";
    Check(has("warning: mod d.dll: not loaded: " + differs),
          "no line for the DLL whose file differs from the lifted one");
    Check(has("warning: mod g.dll: not loaded: its file is missing or cannot be read (" +
              (prepared / "g.dll").string() + ")"),
          "no line for the missing DLL");
    Check(has("warning: mod e.dll: not loaded: it needs d.dll, which was not loaded"),
          "no line for the DLL importing from one left out");
    Check(has("warning: mod other\\p.dll: not loaded: it has the same file name as p.dll"),
          "no line for the DLL with the file name of one listed before it");
    Check(has("warning: mod c.dll: not loaded: its DllMain returned FALSE"),
          "no line for the DLL whose DllMain failed");
    Check(has("warning: LoadLibraryA(d.dll): not loaded at startup: " + differs),
          "LoadLibrary of a DLL left out does not say why");
    Check(has("mod mods\\a.dll: loaded at 10100000") && has("mod p.dll: loaded at 10500000"),
          "no line for a DLL loaded");
    Check(text.find("mod b.dll: loaded") == std::string::npos,
          "a line for a DLL that is not auto-loaded");
    const size_t c_line = text.find("mod c.dll: not loaded"),
                 a_line = text.find("mod mods\\a.dll: loaded");
    Check(c_line < a_line && a_line < text.find("mod p.dll: loaded"),
          "the auto-load lines are not in list order");
  } else if (g_mode == "off") {
    Check(has("mods: none loaded (LIFTED_DLL_LOAD_TEST_LOAD_MODS=0)"),
          "no line for auto-loading turned off");
    Check(text.find(": loaded at") == std::string::npos, "a DLL was auto-loaded while off");
  } else if (g_mode == "fixed") {
    Check(text.find("mod ") == std::string::npos, "a mod line for a fixed list");
  } else if (g_mode == "tls_full") {
    Check(has("warning: mod t64.dll: not loaded: it has thread-local data, and the slots for it "
              "are all taken"),
          "no line for the DLL no TLS slot is left for");
    Check(has("warning: mod cb.dll: not loaded: it has TLS callbacks, which are not supported"),
          "no line for the DLL with TLS callbacks");
  }
  if (!g_failures) std::printf("lifted_dll_load_test %s: ok\n", g_mode.c_str());
  std::fflush(stdout);
  std::fflush(stderr);
  std::_Exit(g_failures ? 1 : 0);
}
