// Win32 calls that DLLs loaded into a game (mods, script hooks, trainers)
// make, driven the way lifted code calls imports:
// - the private profile functions on real files: reads of the install,
//   writes to the per-user overlay and the Windows directory, a later read
//   seeing a write (also of a file the game reads in place of another), a
//   missing file or directory, ANSI and Unicode callers and files, buffer
//   truncation and enumerations;
// - window subclassing with SetWindowLongW(GWL_WNDPROC): messages sent and
//   dispatched to the window reach the new procedure, which chains to the
//   previous one with CallWindowProcW;
// - VirtualQuery and VirtualProtect on the code of a lifted DLL (read-only,
//   made writable); IsBadReadPtr on the FiberData of a thread that is not
//   a fiber (fs:[0x10] = 0x1E00);
// - GetModuleHandleExW by address and by name, with its reference rules;
// - FindFirstFileExA/W;
// - AllocConsole and ReadConsoleW, with no console to have.
//
// The guest code is hand-written C++ in the form of lifted code (GuestFn,
// the guest stack in guest memory, imports called through their thunks
// with Dispatch), registered as functions of a fake EXE's .text.
// Usage: mod_imports_test <dir for its data files>.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <initializer_list>
#include <string>
#include <vector>

#include "pe_image_builder.h"
#include "runtime/hle/hle.h"
#include "runtime/hle/kernel32_state.h"
#include "runtime/lifted.h"
#include "runtime/runtime.h"

namespace recomp {
void InitDispatch();
}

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

constexpr uint32_t kText = 0x401000;
constexpr uint32_t kBaseProc = 0x401000, kSubProc = 0x401100, kDriver = 0x401200,
                   kReturn = 0x401F00;  // return address of the driver's calls
constexpr uint32_t kDllBase = 0x10000000;
constexpr uint32_t WM_NCCREATE = 0x81, WM_KEYDOWN = 0x100, WM_KEYUP = 0x101;

fs::path g_root, g_install, g_data;
uint32_t g_scratch = 0;  // guest memory for strings and buffers
std::promise<void>* g_done = nullptr;

// A call from lifted code into an import (stdcall).
uint32_t Import(Ctx& c, const char* dll, const char* name, std::initializer_list<uint32_t> args,
                uint32_t ret_va = kReturn) {
  const gaddr thunk = hle::ImportThunk(dll, name);
  for (auto it = std::rbegin(args); it != std::rend(args); ++it) {
    c.esp -= 4;
    Wr32(c.esp, *it);
  }
  c.esp -= 4;
  Wr32(c.esp, ret_va);
  Dispatch(c, uint32_t(thunk), ret_va);
  return c.eax;
}
uint32_t K32(Ctx& c, const char* name, std::initializer_list<uint32_t> args) {
  return Import(c, "kernel32.dll", name, args);
}

// Guest strings: bump-allocated in the scratch area.
uint32_t g_next = 0;
uint32_t A(const std::string& s) {
  const uint32_t p = g_next;
  PutStr(p, s);
  g_next += uint32_t(s.size() + 1 + 3) & ~3u;
  return p;
}
uint32_t W(const std::u16string& s) {
  const uint32_t p = g_next;
  for (size_t i = 0; i < s.size(); i++) Wr16(p + 2 * uint32_t(i), s[i]);
  Wr16(p + 2 * uint32_t(s.size()), 0);
  g_next += uint32_t(2 * s.size() + 2 + 3) & ~3u;
  return p;
}
uint32_t Buffer(uint32_t bytes) {
  const uint32_t p = g_next;
  std::memset(GPtr(p), 0xEE, bytes + 16);  // a sentinel past the end
  g_next += (bytes + 16 + 3) & ~3u;
  return p;
}
std::u16string ReadW(uint32_t p) { return GWStr(p); }

std::string FileBytes(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), {});
}
bool PutFile(const fs::path& p, const std::string& bytes) {
  fs::create_directories(p.parent_path());
  std::ofstream f(p, std::ios::binary);
  f.write(bytes.data(), std::streamsize(bytes.size()));
  return bool(f);
}

uint32_t LastError(Ctx& c) { return K32(c, "GetLastError", {}); }

// ---- the profile functions ----------------------------------------------

const char kTrainerIni[] = "[Keys]\r\nToggle=0x74\r\n; comment\r\n";

void TestProfile(Ctx& c) {
  const uint32_t ini = A(".\\trainer.ini"), keys = A("Keys"), toggle = A("Toggle");
  const uint32_t buf = Buffer(64);
  Check(K32(c, "GetPrivateProfileIntA", {keys, toggle, 0, ini}) == 0x74,
        "GetPrivateProfileIntA did not read the installed file");
  Check(K32(c, "GetPrivateProfileStringA", {A("keys"), A("TOGGLE"), A("d"), buf, 64, ini}) == 4 &&
            GStr(buf) == "0x74",
        "GetPrivateProfileStringA did not read the installed file case-insensitively");

  // A write goes to the overlay; the install is untouched; reads see it.
  Check(K32(c, "WritePrivateProfileStringA", {keys, toggle, A("0x75"), ini}) == 1,
        "WritePrivateProfileStringA failed");
  Check(FileBytes(g_install / "trainer.ini") == kTrainerIni, "a profile write changed the install");
  const fs::path overlay = g_data / "install" / "trainer.ini";
  Check(fs::exists(overlay), "a profile write did not go to the overlay");
  Check(FileBytes(overlay) == "[Keys]\r\nToggle=0x75\r\n; comment\r\n",
        "the overlay copy is not the installed file with the one value changed");
  Check(K32(c, "GetPrivateProfileIntA", {keys, toggle, 0, ini}) == 0x75,
        "a read after a write does not see the written value");
  Check(K32(c, "GetPrivateProfileIntA", {keys, toggle, 0, A("C:\\Games\\Test\\TRAINER.INI")}) ==
            0x75,
        "the same file by its absolute path does not see the write");
  const uint32_t wbuf = Buffer(128);
  Check(K32(c, "GetPrivateProfileStringW",
            {W(u"Keys"), W(u"Toggle"), W(u"d"), wbuf, 64, W(u".\\trainer.ini")}) == 4 &&
            ReadW(wbuf) == u"0x75",
        "GetPrivateProfileStringW");
  Check(K32(c, "GetPrivateProfileIntW", {W(u"Keys"), W(u"Toggle"), 3, W(u".\\trainer.ini")}) ==
            0x75,
        "GetPrivateProfileIntW");

  // A truncated enumeration in an ANSI buffer stays inside it.
  const uint32_t small = Buffer(5);
  Check(K32(c, "GetPrivateProfileStringA", {0, 0, A(""), small, 5, ini}) == 3 &&
            std::memcmp(GPtr(small), "Key\0\0", 5) == 0 && Rd8(small + 5) == 0xEE,
        "a truncated section enumeration (size-2, two NULs, nothing past the buffer)");
  const uint32_t one = Buffer(4);
  Check(K32(c, "GetPrivateProfileStringA", {keys, toggle, A("d"), one, 4, ini}) == 3 &&
            std::memcmp(GPtr(one), "0x7\0", 4) == 0 && Rd8(one + 4) == 0xEE,
        "a truncated value (size-1 and a NUL, nothing past the buffer)");
  const uint32_t sec = Buffer(64);
  Check(K32(c, "GetPrivateProfileSectionA", {keys, sec, 64, ini}) == 12 &&
            std::memcmp(GPtr(sec), "Toggle=0x75\0\0", 13) == 0,
        "GetPrivateProfileSectionA");

  // A missing file gives the default without its trailing blanks and
  // ERROR_FILE_NOT_FOUND.
  K32(c, "SetLastError", {0});
  Check(K32(c, "GetPrivateProfileStringA",
            {keys, toggle, A("dflt  "), buf, 64, A(".\\none.ini")}) == 4 &&
            GStr(buf) == "dflt" && LastError(c) == 2,
        "a missing file did not give the default and ERROR_FILE_NOT_FOUND");
  Check(K32(c, "GetPrivateProfileIntA", {keys, toggle, 9, A(".\\none.ini")}) == 9,
        "GetPrivateProfileIntA of a missing file");

  // A bare file name is in the Windows directory, in the per-user tree.
  Check(K32(c, "WritePrivateProfileStringW", {W(u"S"), W(u"k"), W(u"v"), W(u"mod.ini")}) == 1,
        "a write to a bare file name failed");
  Check(FileBytes(g_data / "drive_c" / "WINDOWS" / "mod.ini") == "[S]\r\nk=v\r\n",
        "a bare file name is not in the Windows directory, as an ANSI file");
  Check(K32(c, "GetPrivateProfileStringA", {A("S"), A("k"), A("d"), buf, 64, A("mod.ini")}) == 1 &&
            GStr(buf) == "v",
        "a bare file name does not read back");
  Check(!fs::exists(g_data / "install" / "mod.ini") && !fs::exists(g_install / "mod.ini"),
        "a bare file name was looked up in the game folder");

  // A directory that exists only in the install is mirrored; a missing one
  // fails with ERROR_PATH_NOT_FOUND.
  Check(K32(c, "WritePrivateProfileStringA", {A("S"), A("k"), A("v"), A("cfg\\m.ini")}) == 1 &&
            fs::exists(g_data / "install" / "cfg" / "m.ini") &&
            !fs::exists(g_install / "cfg" / "m.ini"),
        "a write to a directory of the install did not go to the overlay");
  K32(c, "SetLastError", {0});
  Check(K32(c, "WritePrivateProfileStringA",
            {A("S"), A("k"), A("v"), A("C:\\Games\\Test\\nodir\\x.ini")}) == 0 &&
            LastError(c) == 3 && !fs::exists(g_data / "install" / "nodir"),
        "a write to a missing directory did not fail with ERROR_PATH_NOT_FOUND");

  // Deleting a key; all-null flushes (returns 0); a null section alone is
  // invalid.
  Check(K32(c, "WritePrivateProfileStringA", {keys, toggle, 0, ini}) == 1 &&
            K32(c, "GetPrivateProfileIntA", {keys, toggle, 7, ini}) == 7,
        "deleting a key");
  Check(K32(c, "WritePrivateProfileStringA", {0, 0, 0, ini}) == 0,
        "the all-null flush did not return 0");
  K32(c, "SetLastError", {0});
  Check(K32(c, "WritePrivateProfileStringA", {0, toggle, A("1"), ini}) == 0 && LastError(c) == 87,
        "a null section with a key did not fail with ERROR_INVALID_PARAMETER");

  // A Unicode file: ANSI callers get Windows-1252, writes keep UTF-16.
  Check(K32(c, "GetPrivateProfileStringA", {A("S"), A("k"), A("d"), buf, 64, A(".\\uni.ini")}) ==
                1 &&
            Rd8(buf) == 0x9E,
        "an ANSI read of a Unicode file is not Windows-1252");
  Check(K32(c, "GetPrivateProfileStringW",
            {W(u"S"), W(u"k"), W(u"d"), wbuf, 64, W(u".\\uni.ini")}) == 1 &&
            Rd16(wbuf) == 0x017E,
        "a Unicode read of a Unicode file");
  Check(K32(c, "WritePrivateProfileStringW",
            {W(u"S"), W(u"n"), W(u"\u0416"), W(u".\\uni.ini")}) == 1,
        "a write to a Unicode file failed");
  const std::string uni = FileBytes(g_data / "install" / "uni.ini");
  Check(uni.size() > 2 && uni.substr(0, 2) == "\xFF\xFE" &&
            uni.find("\x16\x04") != std::string::npos,
        "a Unicode file was not written back as UTF-16");

  // A file the game reads in place of another (read_redirect): the write
  // goes to the file reads go to, so the next read sees it.
  const uint32_t redir = A("C:\\Games\\Test\\redirected.ini");
  Check(K32(c, "GetPrivateProfileIntA", {A("S"), A("k"), 0, redir}) == 1,
        "a redirected profile file was not read from the file it is redirected to");
  Check(K32(c, "WritePrivateProfileStringA", {A("S"), A("k"), A("2"), redir}) == 1,
        "a write to a redirected profile file failed");
  Check(K32(c, "GetPrivateProfileIntA", {A("S"), A("k"), 0, redir}) == 2,
        "a read of a redirected profile file does not see the write");
  Check(FileBytes(g_data / "install" / "cfg" / "real.ini") == "[S]\r\nk=2\r\n" &&
            FileBytes(g_install / "cfg" / "real.ini") == "[S]\r\nk=1\r\n" &&
            !fs::exists(g_data / "install" / "redirected.ini"),
        "a write to a redirected profile file did not go to the overlay of the file it reads");
}

// GameConfig::read_redirect: redirected.ini is read from cfg\real.ini.
std::string Redirect(const std::string& guest_path) {
  std::string lower = guest_path;
  for (char& ch : lower) ch = char(std::tolower(uint8_t(ch)));
  return lower == "c:\\games\\test\\redirected.ini" ? "C:\\Games\\Test\\cfg\\real.ini" : "";
}

// ---- window subclassing -----------------------------------------------------

std::vector<uint32_t> g_base_msgs, g_sub_msgs;
uint32_t g_prev = 0;
bool g_sub_args_ok = true;

uint32_t StdcallRet16(Ctx& c, uint32_t eax) {
  c.eax = eax;
  c.esp += 4 + 16;
  return eax;
}

void BaseProc(Ctx& c) {
  const uint32_t msg = Rd32(c.esp + 8);
  g_base_msgs.push_back(msg);
  StdcallRet16(c, msg == WM_NCCREATE ? 1 : msg == WM_KEYDOWN ? 0x1234 : 0);
}

// The subclass: sees the message, then chains to the previous procedure.
void SubProc(Ctx& c) {
  const uint32_t hwnd = Rd32(c.esp + 4), msg = Rd32(c.esp + 8), wp = Rd32(c.esp + 12),
                 lp = Rd32(c.esp + 16);
  g_sub_msgs.push_back(msg);
  if (msg == WM_KEYDOWN && (wp != 0x41 || lp != 0x1E0001)) g_sub_args_ok = false;
  const uint32_t r = Import(c, "user32.dll", "CallWindowProcW", {g_prev, hwnd, msg, wp, lp},
                            kSubProc + 1);
  StdcallRet16(c, r + 1);
}

void TestSubclass(Ctx& c) {
  const uint32_t wc = Buffer(40);
  std::memset(GPtr(wc), 0, 40);
  Wr32(wc + 4, kBaseProc);
  Wr32(wc + 36, A("SubclassTestWindow"));
  Check(Import(c, "user32.dll", "RegisterClassA", {wc}) != 0, "RegisterClassA");
  const uint32_t hwnd = Import(c, "user32.dll", "CreateWindowExA",
                               {0, A("SubclassTestWindow"), A("t"), 0x40000000 /* WS_CHILD */, 0, 0,
                                64, 64, 0, 0, 0x400000, 0});
  Check(hwnd != 0, "CreateWindowExA");
  Check(Import(c, "user32.dll", "GetWindowLongW", {hwnd, uint32_t(-4)}) == kBaseProc,
        "GetWindowLongW(GWL_WNDPROC) is not the class procedure");

  g_prev = Import(c, "user32.dll", "SetWindowLongW", {hwnd, uint32_t(-4), kSubProc});
  Check(g_prev == kBaseProc, "SetWindowLongW(GWL_WNDPROC) did not return the previous procedure");
  Check(Import(c, "user32.dll", "GetWindowLongA", {hwnd, uint32_t(-4)}) == kSubProc &&
            Import(c, "user32.dll", "GetWindowLongW", {hwnd, uint32_t(-4)}) == kSubProc,
        "GetWindowLong does not return the procedure set with SetWindowLongW");

  g_base_msgs.clear();
  g_sub_msgs.clear();
  const uint32_t r = Import(c, "user32.dll", "SendMessageA", {hwnd, WM_KEYDOWN, 0x41, 0x1E0001});
  Check(g_sub_msgs == std::vector<uint32_t>{WM_KEYDOWN},
        "a sent message did not reach the subclass");
  Check(g_base_msgs == std::vector<uint32_t>{WM_KEYDOWN},
        "CallWindowProcW did not pass the message to the previous procedure");
  Check(r == 0x1235, "the result did not come back through both procedures");
  Check(g_sub_args_ok, "the subclass got the wrong message parameters");

  const uint32_t msg = Buffer(28);
  Wr32(msg + 0, hwnd);
  Wr32(msg + 4, WM_KEYUP);
  Wr32(msg + 8, 0x41);
  Wr32(msg + 12, 0xC01E0001);
  Wr32(msg + 16, 0);
  Wr32(msg + 20, 0);
  Wr32(msg + 24, 0);
  g_base_msgs.clear();
  g_sub_msgs.clear();
  Check(Import(c, "user32.dll", "DispatchMessageA", {msg}) == 1 &&
            g_sub_msgs == std::vector<uint32_t>{WM_KEYUP} &&
            g_base_msgs == std::vector<uint32_t>{WM_KEYUP},
        "a dispatched message did not go through the subclass to the previous procedure");

  // Removing the subclass.
  Check(Import(c, "user32.dll", "SetWindowLongW", {hwnd, uint32_t(-4), g_prev}) == kSubProc,
        "restoring the procedure did not return the subclass");
  g_base_msgs.clear();
  g_sub_msgs.clear();
  Check(Import(c, "user32.dll", "SendMessageA", {hwnd, WM_KEYDOWN, 0x41, 0x1E0001}) == 0x1234 &&
            g_sub_msgs.empty() && g_base_msgs.size() == 1,
        "a removed subclass still gets messages");

  K32(c, "SetLastError", {0});
  Check(Import(c, "user32.dll", "SetWindowLongW", {0xDEAD0, uint32_t(-4), kSubProc}) == 0 &&
            LastError(c) == 1400,
        "SetWindowLongW on a bad window did not fail with ERROR_INVALID_WINDOW_HANDLE");
}

// ---- memory and modules ---------------------------------------------------

void TestMemory(Ctx& c) {
  const uint32_t text = kDllBase + 0x1000, old = Buffer(4), mbi = Buffer(28);
  Check(g_proc->mem.IsCommitted(text), "the DLL's .text is not committed");
  // Code is mapped read-only, and reported so (PAGE_READONLY, not
  // PAGE_EXECUTE_READ).
  Check(K32(c, "VirtualQuery", {text + 0x10, mbi, 28}) == 28 && Rd32(mbi + 20) == 0x02,
        "VirtualQuery does not report a lifted DLL's code as PAGE_READONLY");
  Check(K32(c, "VirtualProtect", {text + 0x10, 6, 0x40 /* PAGE_EXECUTE_READWRITE */, old}) == 1,
        "VirtualProtect on a lifted DLL's code failed");
  const uint32_t first = Rd32(old);
  Check(first == 0x02, "VirtualProtect did not report a lifted DLL's code as PAGE_READONLY");
  Check(K32(c, "VirtualProtect", {text + 0x10, 6, first, old}) == 1 && Rd32(old) == 0x40,
        "VirtualProtect did not report the protection it set");
  Wr8(text + 0x10, 0xE8);
  Wr32(text + 0x11, 0x12345678);
  Check(Rd8(text + 0x10) == 0xE8 && Rd32(text + 0x11) == 0x12345678,
        "a patch written to the DLL's code does not read back");
  K32(c, "SetLastError", {0});
  Check(K32(c, "VirtualProtect", {0x1000, 4, 0x40, old}) == 0 && LastError(c) == 487,
        "VirtualProtect of uncommitted memory did not fail with ERROR_INVALID_ADDRESS");
  Check(K32(c, "VirtualProtect", {text, 4, 0x40, 0}) == 0 && LastError(c) == 998,
        "VirtualProtect without lpflOldProtect did not fail");

  // fs:[0x10] of a thread that is not a fiber is 0x1E00, which is not
  // readable memory: script hooks test it before ConvertThreadToFiber.
  const uint32_t fiber_data = Rd32(c.fs_base + 0x10);
  Check(fiber_data == 0x1E00, "FiberData of a new thread is not 0x1E00");
  Check(K32(c, "IsBadReadPtr", {fiber_data, 4}) == 1, "IsBadReadPtr(0x1E00, 4) is not bad");
  Check(K32(c, "IsBadReadPtr", {0, 4}) == 1, "IsBadReadPtr(NULL, 4) is not bad");
  Check(K32(c, "IsBadReadPtr", {g_scratch, 4}) == 0, "IsBadReadPtr of committed memory is bad");
  Check(K32(c, "IsBadReadPtr", {text, 4}) == 0, "IsBadReadPtr of a DLL's code is bad");
}

void TestModules(Ctx& c) {
  Module& dll = g_proc->modules[0];
  const uint32_t out = Buffer(4);
  const int refs = dll.refs;
  Check(K32(c, "GetModuleHandleExW",
            {6 /* FROM_ADDRESS | UNCHANGED_REFCOUNT */, kDllBase + 0x1234, out}) == 1 &&
            Rd32(out) == kDllBase && dll.refs == refs,
        "GetModuleHandleExW by an address in a lifted DLL");
  Check(K32(c, "GetModuleHandleExW", {6, kText + 0x10, out}) == 1 && Rd32(out) == 0x400000,
        "GetModuleHandleExW by an address in the EXE");
  K32(c, "SetLastError", {0});
  Check(K32(c, "GetModuleHandleExW", {6, 0x1E00, out}) == 0 && Rd32(out) == 0 &&
            LastError(c) == 126,
        "GetModuleHandleExW by an address in no module did not fail with ERROR_MOD_NOT_FOUND");
  Check(K32(c, "GetModuleHandleExW", {0, W(u"T.DLL"), out}) == 1 && Rd32(out) == kDllBase &&
            dll.refs == refs + 1,
        "GetModuleHandleExW by name did not take a reference");
  Check(K32(c, "GetModuleHandleExA", {4 /* FROM_ADDRESS */, kDllBase + 0x10, out}) == 1 &&
            dll.refs == refs + 2,
        "GetModuleHandleExA by address did not take a reference");
  K32(c, "FreeLibrary", {kDllBase});
  K32(c, "FreeLibrary", {kDllBase});
  Check(dll.refs == refs, "FreeLibrary did not drop the references");
  Check(K32(c, "GetModuleHandleExW", {0, 0, out}) == 1 && Rd32(out) == 0x400000,
        "GetModuleHandleExW(NULL) is not the EXE");
  K32(c, "SetLastError", {0});
  Check(K32(c, "GetModuleHandleExW", {2, W(u"mscoree.dll"), out}) == 0 && Rd32(out) == 0 &&
            LastError(c) == 126,
        "GetModuleHandleExW of a DLL that is not loaded");
  K32(c, "SetLastError", {0});
  Check(K32(c, "GetModuleHandleExW", {3 /* PIN | UNCHANGED_REFCOUNT */, 0, out}) == 0 &&
            LastError(c) == 87,
        "PIN with UNCHANGED_REFCOUNT was accepted");
  Check(K32(c, "GetModuleHandleExW", {6, kDllBase, 0}) == 0, "a null module pointer was accepted");
  Check(K32(c, "GetModuleHandleExW", {1 /* PIN */, W(u"t.dll"), out}) == 1 && dll.pinned,
        "GetModuleHandleExW(PIN) did not pin the DLL");
  for (int i = 0; i < 4; i++) K32(c, "FreeLibrary", {kDllBase});
  Check(dll.refs == refs, "FreeLibrary changed the references of a pinned DLL");
}

void TestFind(Ctx& c) {
  const uint32_t data = Buffer(592);
  const uint32_t h = K32(c, "FindFirstFileExA", {A("C:\\Games\\Test\\*.INI"), 0, data, 0, 0, 0});
  Check(h != 0xFFFFFFFF, "FindFirstFileExA found nothing");
  std::vector<std::string> names;
  if (h != 0xFFFFFFFF) {
    do names.push_back(GStr(data + 44));
    while (K32(c, "FindNextFileA", {h, data}));
    K32(c, "FindClose", {h});
  }
  std::sort(names.begin(), names.end());
  Check((names == std::vector<std::string>{"trainer.ini", "uni.ini"}),
        "FindFirstFileExA did not list the matching files of the install and overlay");
  const uint32_t hw =
      K32(c, "FindFirstFileExW", {W(u"C:\\Games\\Test\\trainer.ini"), 1, data, 1, 0, 2});
  Check(hw != 0xFFFFFFFF && ReadW(data + 44) == u"trainer.ini",
        "FindFirstFileExW with FindExInfoBasic and LimitToDirectories");
  if (hw != 0xFFFFFFFF) K32(c, "FindClose", {hw});
  K32(c, "SetLastError", {0});
  Check(K32(c, "FindFirstFileExA", {A("C:\\Games\\Test\\*"), 2, data, 0, 0, 0}) == 0xFFFFFFFF &&
            LastError(c) == 87,
        "an unknown information level was accepted");
  Check(K32(c, "FindFirstFileExA", {A("C:\\Games\\Test\\*"), 0, data, 2, 0, 0}) == 0xFFFFFFFF,
        "a device search was accepted");
}

// ---- the console ------------------------------------------------------------

void TestConsole(Ctx& c) {
  K32(c, "SetLastError", {0});
  Check(K32(c, "AllocConsole", {}) == 0 && LastError(c) == 50,
        "AllocConsole did not fail with ERROR_NOT_SUPPORTED");
  const uint32_t in = K32(c, "GetStdHandle", {uint32_t(-10)});
  const uint32_t buf = Buffer(32), read = Buffer(4);
  K32(c, "SetLastError", {0});
  Check(K32(c, "ReadConsoleW", {in, buf, 16, read, 0}) == 0 && LastError(c) == 6,
        "ReadConsoleW without a console did not fail with ERROR_INVALID_HANDLE");
  Check(Rd32(buf) == 0xEEEEEEEE && Rd32(read) == 0xEEEEEEEE, "a failed ReadConsoleW wrote");
}

void Driver(Ctx& c) {
  TestProfile(c);
  TestSubclass(c);
  TestMemory(c);
  TestModules(c);
  TestFind(c);
  TestConsole(c);
  c.eax = 0;
  c.esp += 8;
  g_done->set_value();
}

const LiftedFn kFns[] = {{kBaseProc, BaseProc}, {kSubProc, SubProc}, {kDriver, Driver}};

// A minimal PE32 i386 DLL: one code section (.text, RVA 0x1000) of int3.
pe_test::Image CodeDll(uint32_t base) {
  pe_test::Image d(base, true);
  d.AddSection(".text", 0x1000, 0x200, pe_test::kCode, 0xCC);
  return d;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  g_root = fs::path(argv[1]) / "mod_imports_test_data";
  fs::remove_all(g_root);  // the test's own files from an earlier run
  g_install = g_root / "game";
  fs::create_directories(g_root / "xdg");
  setenv("XDG_DATA_HOME", (g_root / "xdg").c_str(), 1);
  g_data = g_root / "xdg" / "mod_imports_test";

  std::string uni = "\xFF\xFE";
  for (char ch : std::string("[S]\r\nk=?\r\n")) {
    uni.push_back(ch);
    uni.push_back(0);
  }
  uni[2 + 2 * 7] = '\x7E';  // k=U+017E
  uni[2 + 2 * 7 + 1] = '\x01';
  if (!PutFile(g_install / "trainer.ini", kTrainerIni) || !PutFile(g_install / "uni.ini", uni) ||
      !PutFile(g_install / "readme.txt", "x") ||
      !PutFile(g_install / "cfg" / "real.ini", "[S]\r\nk=1\r\n") ||
      !CodeDll(kDllBase).Write(g_root / "t.dll"))
    return 2;
  fs::create_directories(g_install / "cfg");

  g_proc = new Process;
  g_proc->game.id = "mod_imports_test";
  g_proc->game.guest_dir = "C:\\Games\\Test";
  g_proc->game_dir = g_install.string();
  g_proc->game.read_redirect = Redirect;
  if (!g_proc->mem.Reserve(32)) return 2;
  g_guest_base = g_proc->mem.base();
  g_proc->mem.Commit(kThunkBase, kThunkRegionSize, Prot::R);
  g_proc->mem.Commit(kPebVa, 0x1000, Prot::RW);
  g_proc->img.image_base = 0x400000;
  g_proc->img.image_size = 0x2000;
  g_proc->img.stack_reserve = 0x100000;
  g_proc->img.sections.push_back({".text", kText, 0x1000, 0x60000020});
  g_proc->mem.Commit(kText, 0x1000, Prot::R);
  Module& m = g_proc->modules.emplace_back();
  m.name = "t.dll";
  m.host_path = (g_root / "t.dll").string();
  MapModule(m);
  m.refs = 1;
  g_proc->vm.Init(&g_proc->mem, 0x10000, kThunkBase);
  g_proc->vm.MarkReserved(0x400000, 0x2000);
  g_proc->vm.MarkReserved(m.img.image_base, m.img.image_size);
  InitKernel32State();
  g_scratch = uint32_t(g_proc->vm.Reserve(0, 0x10000));
  g_proc->vm.Commit(g_scratch, 0x10000, Prot::RW);
  g_next = g_scratch;
  RegisterLiftedFunctions(kFns, sizeof kFns / sizeof kFns[0]);
  InitDispatch();
  std::promise<void> done;
  g_done = &done;
  uint32_t tid;
  hle::NewThread(0, kDriver, 0, false, &tid);
  done.get_future().wait();
  if (!g_failures) std::puts("mod_imports_test: ok");
  return g_failures ? 1 : 0;
}
