// Fibers (hle/kernel32_fiber.cpp, platform_fiber.S): the host context
// switch keeps every callee-saved register; guest code that switches
// between fibers through the HLE keeps its registers, its own guest stack
// and its TEB fields (FiberData, ExceptionList, StackBase, StackLimit);
// a guest access violation and C++ exceptions work on a fiber's stacks;
// the watchdog names no import call while a fiber runs guest code;
// DeleteFiber frees a fiber's stacks; ending a fiber ends its thread; a
// fiber's host stack is 32 times its guest stack, and goes when its thread
// ends with the fiber suspended.
//
// The guest code is hand-written C++ in the form of lifted code (GuestFn,
// registers in Ctx spilled around calls, the guest stack in guest memory,
// imports called through their thunks with Dispatch), registered as the
// functions of a fake EXE's .text. Built as lifted code is (-O2,
// -fnon-call-exceptions, frame records on Apple hosts).
// Usage: fiber_test <dir for its data files>.
#include <errno.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif

#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <initializer_list>
#include <string>
#include <vector>

#include "runtime/hle/hle.h"
#include "runtime/hle/kernel32_state.h"
#include "runtime/lifted.h"
#include "runtime/platform.h"
#include "runtime/runtime.h"
#include "runtime/watchdog.h"
#include "runtime/x87.h"

extern "C" uint64_t recomp_test_switch_keeps_regs(void** from, void* to);
extern "C" void recomp_test_clobber_switch(void** from, void* to);

namespace recomp {
void InitDispatch();
}

using namespace recomp;

namespace {

int g_failures = 0;
void Check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_failures;
  }
}

// ---- the host context switch alone -------------------------------------

void* g_main_ctx = nullptr;
void* g_other_ctx = nullptr;
void* g_entry_arg = nullptr;

void OtherEntry(void* arg) {
  g_entry_arg = arg;
  for (;;) recomp_test_clobber_switch(&g_other_ctx, g_main_ctx);
}

void TestHostSwitch() {
  constexpr size_t kSize = 1u << 20;
  void* stack = mmap(nullptr, kSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  int arg = 0;
  g_other_ctx = platform::MakeFiberContext(stack, kSize, OtherEntry, &arg);
  uint64_t changed = 0;
  for (int i = 0; i < 100; i++) changed |= recomp_test_switch_keeps_regs(&g_main_ctx, g_other_ctx);
  if (changed) {
    std::fprintf(stderr, "FAIL: callee-saved registers changed across a switch (mask %llx)\n",
                 (unsigned long long)changed);
    ++g_failures;
  }
  Check(g_entry_arg == &arg, "a new context's entry did not get its argument");
  munmap(stack, kSize);
}

// ---- guest code ----------------------------------------------------------

constexpr uint32_t kText = 0x401000;
constexpr uint32_t kPingMain = 0x401000, kPingFiber = 0x401100, kSehHandler = 0x401200,
                   kContinuation = 0x401300, kFaultMain = 0x401400, kFaultFiber = 0x401500,
                   kEhMain = 0x401600, kEhFiber = 0x401700, kExitMain = 0x401800,
                   kReturnFiber = 0x401900, kExitThreadFiber = 0x401A00,
                   kDeleteSelfFiber = 0x401B00, kFloatMain = 0x401C00, kFloatFiber = 0x401D00,
                   kCleanupMain = 0x401E00, kStackMain = 0x401E80, kDriver = 0x401F00,
                   kStackFiber = 0x401F80;

struct Thunks {
  gaddr convert, convert_ex, create, create_ex, switch_to, del, to_thread, is_fiber, exit_thread,
      last_error;
} g_k;

// A call from lifted code into an import (stdcall): the arguments and the
// return address on the guest stack, then Dispatch to the thunk.
uint32_t Import(Ctx& c, gaddr thunk, std::initializer_list<uint32_t> args, uint32_t ret_va) {
  for (auto it = std::rbegin(args); it != std::rend(args); ++it) {
    c.esp -= 4;
    Wr32(c.esp, *it);
  }
  c.esp -= 4;
  Wr32(c.esp, ret_va);
  Dispatch(c, uint32_t(thunk), ret_va);
  return c.eax;
}

uint32_t Fs(const Ctx& c, uint32_t off) { return Rd32(c.fs_base + off); }

// Whether the host page holding p is mapped (msync fails with ENOMEM on
// an unmapped one).
bool HostPageMapped(uintptr_t p) {
  const size_t page = size_t(sysconf(_SC_PAGESIZE));
  void* a = reinterpret_cast<void*>(p & ~uintptr_t(page - 1));
  errno = 0;
  return !(msync(a, page, MS_ASYNC) == -1 && errno == ENOMEM);
}
bool HostPageMapped(volatile int* p) { return HostPageMapped(reinterpret_cast<uintptr_t>(p)); }

// The lowest address of the accessible host memory that holds p and runs
// down without a gap to an inaccessible page or an unmapped one (for a
// fiber's host stack, its guard page); 0 if p is in none.
uintptr_t AccessibleFrom(uintptr_t p) {
#if defined(__APPLE__)
  // The kernel may keep the range as several regions (touched pages, say).
  uintptr_t lo = 0;
  for (uintptr_t q = p;; q = lo - 1) {
    mach_vm_address_t addr = q;
    mach_vm_size_t size = 0;
    vm_region_basic_info_data_64_t info;
    mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t object = MACH_PORT_NULL;
    if (mach_vm_region(mach_task_self(), &addr, &size, VM_REGION_BASIC_INFO_64,
                       reinterpret_cast<vm_region_info_t>(&info), &count,
                       &object) != KERN_SUCCESS ||
        addr > q || !(info.protection & VM_PROT_READ))
      return lo;
    lo = uintptr_t(addr);
  }
#else
  std::ifstream maps("/proc/self/maps");
  std::string line;
  uintptr_t run_lo = 0, run_hi = 0;  // readable mappings without a gap
  while (std::getline(maps, line)) {  // in address order
    unsigned long a = 0, b = 0;
    char prot[5] = {};
    if (std::sscanf(line.c_str(), "%lx-%lx %4s", &a, &b, prot) != 3) continue;
    if (prot[0] != 'r') {
      run_lo = run_hi = 0;
      continue;
    }
    if (a != run_hi) run_lo = a;
    run_hi = b;
    if (p >= a && p < b) return run_lo;
  }
  return 0;
#endif
}

// `ret 4` of a stdcall function with one argument, returning eax.
void Ret4(Ctx& c, uint32_t eax) {
  c.eax = eax;
  c.esp += 8;
}

// ---- ping-pong: ConvertThreadToFiber, CreateFiber, 1000 round trips -----

constexpr uint32_t kBaseParam = 0xBA5E0001, kFiberParam = 0xF1BE0002;
constexpr int kRounds = 1000;
uint32_t g_ping_base = 0, g_ping_fiber = 0;
uint32_t g_fiber_count = 0;  // the fiber's own guest counter, published
bool g_fiber_regs_ok = true, g_fiber_teb_ok = true, g_fiber_start_ok = false;
bool g_fiber_wd_ok = true;  // the watchdog names no import call in the fiber's guest code
uint32_t g_fiber_stack_base = 0, g_fiber_stack_limit = 0, g_fiber_seh = 0;
volatile int* g_fiber_host_local = nullptr;

void PingFiber(Ctx& c) {
  volatile int host_local = 0;  // on the fiber's host stack
  g_fiber_host_local = &host_local;
  g_fiber_wd_ok = t_wd_hle_name == nullptr;
  const uint32_t me = Fs(c, 0x10);
  g_fiber_start_ok = Rd32(c.esp + 4) == kFiberParam &&  // its parameter
                     me == g_ping_fiber &&               // GetCurrentFiber()
                     Rd32(me) == kFiberParam &&          // GetFiberData()
                     Fs(c, 0x00) == 0xFFFFFFFF;          // no SEH frame yet
  const uint32_t base = Fs(c, 0x04), limit = Fs(c, 0x08);
  g_fiber_stack_base = base;
  g_fiber_stack_limit = limit;
  g_fiber_start_ok = g_fiber_start_ok && c.esp > limit && c.esp < base;
  // An SEH chain head of its own (not walked here).
  g_fiber_seh = c.esp - 0x80;
  Wr32(c.fs_base + 0x00, g_fiber_seh);
  c.esp -= 4;
  const uint32_t counter = c.esp;  // a local in its guest frame
  Wr32(counter, 0);
  for (uint32_t i = 0;; i++) {
    Wr32(counter, Rd32(counter) + 1);
    g_fiber_count = Rd32(counter);
    const uint32_t ebx = 0x0B000000 | i, esi = 0x05000000 | i, edi = 0x0D000000 | i,
                   ebp = 0x0E000000 | i, esp = c.esp;
    c.ebx = ebx;
    c.esi = esi;
    c.edi = edi;
    c.ebp = ebp;
    c.ecx = c.edx = 0;
    c.eflags = 0x202;
    Import(c, g_k.switch_to, {g_ping_base}, kPingFiber + 0x10);
    g_fiber_wd_ok = g_fiber_wd_ok && t_wd_hle_name == nullptr;
    g_fiber_regs_ok = g_fiber_regs_ok && c.ebx == ebx && c.esi == esi && c.edi == edi &&
                      c.ebp == ebp && c.esp == esp;
    g_fiber_teb_ok = g_fiber_teb_ok && Fs(c, 0x10) == me && Fs(c, 0x04) == base &&
                     Fs(c, 0x08) == limit && Fs(c, 0x00) == g_fiber_seh;
  }
}

// An import that sees itself named by the watchdog; with a non-zero
// argument it is left by an exception.
bool g_named = false;
HLE("test.dll", Named, 1) {
  g_named = t_wd_hle_name && !std::strcmp(t_wd_hle_name, "Named") && t_wd_hle_ret == kPingMain + 9;
  if (hle::Arg(c, 0)) throw 1;
  return 0;
}

void PingMain(Ctx& c) {
  Thread* t = c.thread;
  Check(Fs(c, 0x10) == 0x1E00, "TEB+0x10 of a thread that is not a fiber is not 0x1E00");
  Check(Import(c, g_k.is_fiber, {}, kPingMain + 1) == 0, "IsThreadAFiber before conversion");
  const uint32_t my_seh = c.esp - 0x100;
  Wr32(c.fs_base + 0x00, my_seh);
  const uint32_t base = Import(c, g_k.convert, {kBaseParam}, kPingMain + 2);
  g_ping_base = base;
  Check(base != 0, "ConvertThreadToFiber failed");
  Check(Fs(c, 0x10) == base, "GetCurrentFiber() is not ConvertThreadToFiber's result");
  Check(Rd32(base) == kBaseParam, "GetFiberData() of the converted thread");
  Check(Import(c, g_k.is_fiber, {}, kPingMain + 3) == 1, "IsThreadAFiber after conversion");
  Check(Import(c, g_k.convert, {0}, kPingMain + 4) == 0 &&
            Import(c, g_k.last_error, {}, kPingMain + 5) == 1280,
        "a second ConvertThreadToFiber did not fail with ERROR_ALREADY_FIBER");
  const uint32_t f = Import(c, g_k.create, {0, kPingFiber, kFiberParam}, kPingMain + 6);
  g_ping_fiber = f;
  Check(f != 0 && Rd32(f) == kFiberParam, "CreateFiber's FIBER does not start with its data");
  const uint32_t base_tb = Fs(c, 0x04), base_tl = Fs(c, 0x08);
  Check(base_tb == t->stack_hi && base_tl == t->stack_lo, "the thread's TEB stack bounds");

  c.esp -= 4;
  const uint32_t counter = c.esp;
  Wr32(counter, 0);
  bool regs = true, scratch = true, teb = true, own = true, other = true;
  for (uint32_t i = 0; i < kRounds; i++) {
    const uint32_t ebx = 0xB0000000 | i, esi = 0x50000000 | i, edi = 0xD0000000 | i,
                   ebp = 0xE0000000 | i, esp = c.esp, ecx = 0xC0000000 | i,
                   edx = 0xDD000000 | i, eflags = 0x202 | (i & 1 ? 0x8C1u : 0x054u);
    c.ebx = ebx;
    c.esi = esi;
    c.edi = edi;
    c.ebp = ebp;
    // Caller-saved, but kept too (lifted code may pass flags through an
    // import call).
    c.ecx = ecx;
    c.edx = edx;
    c.eflags = eflags;
    Import(c, g_k.switch_to, {f}, kPingMain + 7);
    regs = regs && c.ebx == ebx && c.esi == esi && c.edi == edi && c.ebp == ebp && c.esp == esp;
    scratch = scratch && c.ecx == ecx && c.edx == edx && c.eflags == eflags;
    teb = teb && Fs(c, 0x10) == base && Fs(c, 0x04) == base_tb && Fs(c, 0x08) == base_tl &&
          Fs(c, 0x00) == my_seh;
    own = own && Rd32(counter) == i;
    Wr32(counter, i + 1);
    other = other && g_fiber_count == i + 1;
  }
  Check(g_fiber_start_ok, "the fiber's start: parameter, GetCurrentFiber, GetFiberData, "
                          "empty SEH chain, esp on its own stack");
  Check(g_fiber_stack_base != base_tb && g_fiber_stack_limit != base_tl,
        "the fiber runs with the thread's stack bounds in its TEB");
  Check(regs, "the converted thread's registers changed across SwitchToFiber");
  Check(scratch, "the converted thread's ecx, edx or EFLAGS changed across SwitchToFiber");
  Check(g_fiber_regs_ok, "the fiber's registers changed across SwitchToFiber");
  Check(teb, "the converted thread's TEB fields changed across SwitchToFiber");
  Check(g_fiber_teb_ok, "the fiber's TEB fields changed across SwitchToFiber");
  Check(g_fiber_wd_ok, "the watchdog names an import call while the fiber runs guest code");
  for (uint32_t leave : {0u, 1u}) {
    const uint32_t esp = c.esp;
    uint32_t thrown = 0;
    try {
      Import(c, hle::ImportThunk("test.dll", "Named"), {leave}, kPingMain + 9);
    } catch (int) {
      thrown = 1;
      c.esp = esp;
    }
    Check(g_named && thrown == leave && !t_wd_hle_name && !t_wd_hle_ret,
          "the watchdog does not name an import while it runs, and only then");
  }
  Check(own, "a counter in the converted thread's guest frame changed");
  Check(other, "the fiber did not run once per switch");
  // A fiber switched away from has its stack fields in its FIBER.
  Check(Rd32(f + 0x04) == g_fiber_seh && Rd32(f + 0x08) == g_fiber_stack_base &&
            Rd32(f + 0x0C) == g_fiber_stack_limit,
        "a suspended fiber's FIBER does not hold its ExceptionList, StackBase, StackLimit");

  // DeleteFiber of the suspended fiber frees its FIBER and both its stacks.
  Check(g_proc->mem.IsCommitted(g_fiber_stack_limit), "the fiber's guest stack is not committed");
  Import(c, g_k.del, {f}, kPingMain + 8);
  Check(!g_proc->mem.IsCommitted(g_fiber_stack_limit) &&
            !g_proc->mem.IsCommitted(g_fiber_stack_base - 4),
        "DeleteFiber left the fiber's guest stack committed");
  Check(HeapSizeProcess(f) == UINT64_MAX, "DeleteFiber left the FIBER allocated");
  Check(!HostPageMapped(g_fiber_host_local), "DeleteFiber left the fiber's host stack mapped");

  Check(Import(c, g_k.to_thread, {}, kPingMain + 9) == 1, "ConvertFiberToThread failed");
  Check(Fs(c, 0x10) == 0 && Import(c, g_k.is_fiber, {}, kPingMain + 10) == 0,
        "the thread is still a fiber after ConvertFiberToThread");
  Check(HeapSizeProcess(base) == UINT64_MAX, "ConvertFiberToThread left the FIBER allocated");
  c.esp += 4;
  Ret4(c, 0x600D);
}

// ---- a guest access violation inside a fiber ----------------------------
// SEH on the fiber's own guest stack: a handler that commits the page and
// continues, then one that runs an __except block (throws GuestResume,
// which leaves the faulting frame through the host's fault path).

uint32_t g_reserved = 0;  // reserved, not committed (main)
// A hole below the fault thread's guest stack, released just before its
// fiber is made: the fiber's guest stack lands below the thread's, so
// bounds taken from the thread instead of the TEB fail both ways.
uint32_t g_hole = 0;
uint32_t g_fault_base = 0, g_fault_rec = 0, g_fault_ebp = 0, g_resume_esp = 0;
enum { kCommit, kResume } g_handler_mode = kCommit;
int g_handler_calls = 0;
bool g_handler_frame_ok = true, g_continuation_ran = false, g_after_fault_ran = false;
bool g_fault_done = false, g_fault_value_ok = false, g_cxx_ok = false;

void SehHandler(Ctx& c) {  // cdecl (record, frame, context, dispatcher context)
  const uint32_t rec = Rd32(c.esp + 4);
  ++g_handler_calls;
  g_handler_frame_ok = g_handler_frame_ok && Rd32(c.esp + 8) == g_fault_rec &&
                       Rd32(rec) == 0xC0000005;
  const uint32_t addr = Rd32(rec + 0x18);
  if (g_handler_mode == kResume)
    throw GuestResume{kContinuation, g_fault_ebp, kSehHandler + 0x10};
  g_proc->vm.Commit(addr & ~0xFFFu, 0x1000, Prot::RW);
  c.eax = 0;  // ExceptionContinueExecution
  c.esp += 4;
}

void Continuation(Ctx& c) {  // the __except block
  g_continuation_ran = true;
  c.esp = g_resume_esp;
}

// A guest read in a function of its own: a GuestResume from its fault
// unwinds out of it to the caller that owns the __except frame (the
// faulting instruction is no call site in its own frame's unwind tables).
// Called through a pointer the compiler cannot see through, as lifted code
// calls functions in other files: a callee it can see has no call that
// throws, so it would drop the caller's try block.
volatile uint32_t g_sink = 0;
uint32_t ReadImpl(uint32_t va) { return lift::Rd<uint32_t>(g_guest_base, va); }
uint32_t (*volatile Read)(uint32_t) = ReadImpl;

// Throws a GuestResume from a nested guest call; FaultFiber catches it.
[[gnu::noinline]] void ThrowFromNested(Ctx& c) {
  throw GuestResume{kContinuation, c.ebp, kFaultFiber + 0x40};
}

void FaultFiber(Ctx& c) {
  g_fault_ebp = c.ebp = c.esp - 0x20;
  c.esp -= 8;
  g_fault_rec = c.esp;
  Wr32(g_fault_rec, Fs(c, 0x00));
  Wr32(g_fault_rec + 4, kSehHandler);
  Wr32(c.fs_base + 0x00, g_fault_rec);

  g_handler_mode = kCommit;
  const uint32_t v = Read(g_reserved + 0x100);
  g_fault_value_ok = v == 0 && g_proc->mem.IsCommitted(g_reserved + 0x100);

  g_handler_mode = kResume;
  g_resume_esp = c.esp;
  try {
    g_sink = Read(g_reserved + 0x10100);  // used, or the call goes
    g_after_fault_ran = true;
  } catch (const GuestResume& r) {
    if (r.ebp != g_fault_ebp) throw;
    Resume(c, r);
  }

  // A C++ exception thrown and caught on the fiber's host stack.
  try {
    ThrowFromNested(c);
  } catch (const GuestResume& r) {
    g_cxx_ok = r.ebp == g_fault_ebp && r.from == kFaultFiber + 0x40;
  }

  Wr32(c.fs_base + 0x00, Rd32(g_fault_rec));
  c.esp += 8;
  g_fault_done = true;
  Import(c, g_k.switch_to, {g_fault_base}, kFaultFiber + 1);
}

void FaultMain(Ctx& c) {
  g_fault_base = Import(c, g_k.convert, {0}, kFaultMain + 1);
  g_proc->vm.Release(g_hole);
  const uint32_t f = Import(c, g_k.create, {0, kFaultFiber, 0}, kFaultMain + 2);
  Check(Rd32(f + 0x08) <= c.thread->stack_lo,
        "the fault fiber's guest stack is not below its thread's (the case is not reached)");
  Import(c, g_k.switch_to, {f}, kFaultMain + 3);
  Check(g_fault_done, "the fault fiber did not finish");
  Check(g_fault_value_ok, "a fault in a fiber was not continued after its handler committed "
                          "the page");
  Check(g_handler_calls >= 2 && g_handler_frame_ok,
        "the fiber's SEH handler did not get its own frame for the access violations");
  Check(g_continuation_ran && !g_after_fault_ran,
        "an __except block for a fault in a fiber did not run in place of the rest");
  Check(g_cxx_ok, "a C++ exception thrown and caught in a fiber");
  Import(c, g_k.del, {f}, kFaultMain + 4);
  Ret4(c, 0);
}

// ---- C++ exceptions being handled while fibers switch -------------------

uint32_t g_eh_base = 0, g_eh_fiber = 0;
bool g_eh_fiber_ok = false;

int Handled() {  // the exception being handled, as an int
  try {
    throw;
  } catch (int v) {
    return v;
  }
}

void EhFiber(Ctx& c) {
  try {
    throw 2;
  } catch (int) {
    Import(c, g_k.switch_to, {g_eh_base}, kEhFiber + 1);
    g_eh_fiber_ok = Handled() == 2;
  }
  Import(c, g_k.switch_to, {g_eh_base}, kEhFiber + 2);
}

void EhMain(Ctx& c) {
  g_eh_base = Import(c, g_k.convert, {0}, kEhMain + 1);
  g_eh_fiber = Import(c, g_k.create, {0, kEhFiber, 0}, kEhMain + 2);
  try {
    throw 1;
  } catch (int) {
    // The fiber switches back from inside its own catch block.
    Import(c, g_k.switch_to, {g_eh_fiber}, kEhMain + 3);
    Check(Handled() == 1, "a catch block sees another fiber's exception after a switch");
  }
  Check(std::uncaught_exceptions() == 0, "uncaught exceptions after the catch block");
  Import(c, g_k.switch_to, {g_eh_fiber}, kEhMain + 4);
  Check(g_eh_fiber_ok, "the fiber's catch block lost its exception across switches");
  Import(c, g_k.del, {g_eh_fiber}, kEhMain + 5);
  Ret4(c, 0);
}

// ---- ending a fiber ends its thread --------------------------------------

bool g_came_back = false;
uint32_t g_exited_fiber = 0, g_exited_fiber_limit = 0, g_exited_base = 0;
volatile int* g_exited_host_local = nullptr;

void ReturnFiber(Ctx& c) {
  volatile int host_local = 0;  // on the fiber's host stack
  g_exited_host_local = &host_local;
  g_exited_fiber_limit = Fs(c, 0x08);
  Ret4(c, 0x77);  // a fiber start routine that returns
}
void ExitThreadFiber(Ctx& c) {
  Import(c, g_k.exit_thread, {0x55}, kExitThreadFiber + 1);
  g_came_back = true;
}
void DeleteSelfFiber(Ctx& c) {
  Import(c, g_k.del, {Fs(c, 0x10)}, kDeleteSelfFiber + 1);
  g_came_back = true;
}

void ExitMain(Ctx& c) {  // the parameter: the fiber's start routine
  const uint32_t start = Rd32(c.esp + 4);
  const uint32_t base = Import(c, g_k.convert, {0}, kExitMain + 1);
  const uint32_t f = Import(c, g_k.create, {0, start, 0}, kExitMain + 2);
  if (start == kReturnFiber) {
    g_exited_fiber = f;
    g_exited_base = base;
  }
  Import(c, g_k.switch_to, {f}, kExitMain + 3);
  g_came_back = true;
  Ret4(c, 0xBAD);
}

// ---- host stacks: their size; the suspended fibers of a thread that ends --

uint32_t g_stack_base = 0, g_left_fiber = 0, g_left_fiber_limit = 0;
volatile int* g_big_host_local = nullptr;
volatile int* g_left_host_local = nullptr;

void StackFiber(Ctx& c) {  // the parameter: 1 the big fiber, 2 the one left
  volatile int host_local = 0;  // near the top of its host stack
  if (Rd32(c.esp + 4) == 1) {
    g_big_host_local = &host_local;
  } else {
    g_left_host_local = &host_local;
    g_left_fiber_limit = Fs(c, 0x08);
  }
  for (;;) Import(c, g_k.switch_to, {g_stack_base}, kStackFiber + 1);
}

void StackMain(Ctx& c) {
  g_stack_base = Import(c, g_k.convert, {0}, kStackMain + 1);
  // A 4 MiB guest stack: a host stack of 32 times that, mapped below the top.
  const uint32_t big = Import(c, g_k.create_ex, {0, 0x400000, 0, kStackFiber, 1}, kStackMain + 2);
  Import(c, g_k.switch_to, {big}, kStackMain + 3);
  // Its first frames are near the top: 128 MiB less those below it.
  const uintptr_t top = reinterpret_cast<uintptr_t>(g_big_host_local);
  const uintptr_t below = top - AccessibleFrom(top);
  Check(below > (127u << 20) && below <= (128u << 20),
        "a fiber with a 4 MiB guest stack does not have a 128 MiB host stack");
  Import(c, g_k.del, {big}, kStackMain + 4);
  // Left suspended when the thread ends: its host stack goes then.
  g_left_fiber = Import(c, g_k.create, {0, kStackFiber, 2}, kStackMain + 5);
  Import(c, g_k.switch_to, {g_left_fiber}, kStackMain + 6);
  Ret4(c, 0);
}

// Another thread deletes the fiber whose start routine returned, and the
// fiber its thread had been converted to (the thread has ended).
void CleanupMain(Ctx& c) {
  Check(g_proc->mem.IsCommitted(g_exited_fiber_limit),
        "an ended fiber's guest stack was freed before DeleteFiber");
  Import(c, g_k.del, {g_exited_fiber}, kCleanupMain + 1);
  Check(!g_proc->mem.IsCommitted(g_exited_fiber_limit) &&
            HeapSizeProcess(g_exited_fiber) == UINT64_MAX,
        "DeleteFiber of an ended fiber from another thread did not free it");
  Import(c, g_k.del, {g_exited_base}, kCleanupMain + 2);
  Check(HeapSizeProcess(g_exited_base) == UINT64_MAX,
        "DeleteFiber of an ended thread's converted fiber did not free its FIBER");
  // The fiber StackMain's thread left suspended when it ended.
  Check(g_proc->mem.IsCommitted(g_left_fiber_limit),
        "a fiber's guest stack was freed when its thread ended, before DeleteFiber");
  Import(c, g_k.del, {g_left_fiber}, kCleanupMain + 3);
  Check(!g_proc->mem.IsCommitted(g_left_fiber_limit) &&
            HeapSizeProcess(g_left_fiber) == UINT64_MAX,
        "DeleteFiber of a fiber whose thread ended did not free it");
  Ret4(c, 0);
}

// ---- FIBER_FLAG_FLOAT_SWITCH ----------------------------------------------
// With the flag a fiber has its own x87 control word and MXCSR (a new one
// the defaults); without it they are the thread's, shared by its fibers.

uint32_t g_float_base = 0;
bool g_float_switch = false;
uint16_t g_fiber_saw_cw = 0;
uint32_t g_fiber_saw_mxcsr = 0;

void FloatFiber(Ctx& c) {
  g_fiber_saw_cw = x87::ControlWord(c.fpu);
  g_fiber_saw_mxcsr = c.mxcsr;
  x87::SetControlWord(c.fpu, 0x0C7F);
  c.mxcsr = 0x3F80;
  Import(c, g_k.switch_to, {g_float_base}, kFloatFiber + 1);
}

void FloatMain(Ctx& c) {
  const uint32_t flags = g_float_switch ? 1 : 0;
  g_float_base = Import(c, g_k.convert_ex, {0, flags}, kFloatMain + 1);
  x87::SetControlWord(c.fpu, 0x007F);
  c.mxcsr = 0x7F80;
  const uint32_t f = Import(c, g_k.create_ex, {0, 0, flags, kFloatFiber, 0}, kFloatMain + 2);
  Import(c, g_k.switch_to, {f}, kFloatMain + 3);
  if (g_float_switch) {
    Check(g_fiber_saw_cw == 0x027F && g_fiber_saw_mxcsr == 0x1F80,
          "a new FIBER_FLAG_FLOAT_SWITCH fiber does not start with the default CW and MXCSR");
    Check(x87::ControlWord(c.fpu) == 0x007F && c.mxcsr == 0x7F80,
          "a FIBER_FLAG_FLOAT_SWITCH fiber's CW and MXCSR were not restored");
  } else {
    Check(g_fiber_saw_cw == 0x007F && g_fiber_saw_mxcsr == 0x7F80,
          "a fiber without FIBER_FLAG_FLOAT_SWITCH does not see the thread's CW and MXCSR");
    Check(x87::ControlWord(c.fpu) == 0x0C7F && c.mxcsr == 0x3F80,
          "without FIBER_FLAG_FLOAT_SWITCH the CW and MXCSR were switched");
  }
  Import(c, g_k.del, {f}, kFloatMain + 4);
  Ret4(c, 0);
}

void Driver(Ctx& c);

const LiftedFn kFns[] = {
    {kPingMain, PingMain},           {kPingFiber, PingFiber},
    {kSehHandler, SehHandler},       {kContinuation, Continuation},
    {kFaultMain, FaultMain},         {kFaultFiber, FaultFiber},
    {kEhMain, EhMain},               {kEhFiber, EhFiber},
    {kExitMain, ExitMain},           {kReturnFiber, ReturnFiber},
    {kExitThreadFiber, ExitThreadFiber}, {kDeleteSelfFiber, DeleteSelfFiber},
    {kFloatMain, FloatMain},         {kFloatFiber, FloatFiber},
    {kCleanupMain, CleanupMain},     {kDriver, Driver},
    {kStackMain, StackMain},         {kStackFiber, StackFiber},
};

// Runs entry(param) on a new guest thread and returns its exit code
// (JoinThread waits as a guest thread: called from Driver's).
std::promise<void>* g_done = nullptr;

uint32_t RunThread(gaddr entry, uint32_t param) {
  uint32_t tid, code = 0xFFFFFFFF;
  const uint32_t h = hle::NewThread(0, entry, param, false, &tid);
  if (!hle::JoinThread(h, &code)) Check(false, "JoinThread");
  return code;
}

}  // namespace

int main(int argc, char** argv) {
  namespace fs = std::filesystem;
  if (argc < 2) return 2;
  const fs::path root = fs::path(argv[1]) / "fiber_test_data";
  fs::create_directories(root / "data");
  setenv("XDG_DATA_HOME", (root / "data").c_str(), 1);

  TestHostSwitch();

  g_proc = new Process;
  g_proc->game.id = "fiber_test";
  if (!g_proc->mem.Reserve(32)) return 2;
  g_guest_base = g_proc->mem.base();
  g_proc->mem.Commit(kThunkBase, kThunkRegionSize, Prot::R);
  g_proc->mem.Commit(kPebVa, 0x1000, Prot::RW);
  g_proc->img.image_base = 0x400000;
  g_proc->img.image_size = 0x2000;
  g_proc->img.stack_reserve = 0x100000;
  g_proc->img.sections.push_back({".text", kText, 0x1000, 0x60000020});
  g_proc->mem.Commit(kText, 0x1000, Prot::R);
  g_proc->vm.Init(&g_proc->mem, 0x10000, kThunkBase);
  g_proc->vm.MarkReserved(0x400000, 0x2000);
  InitKernel32State();
  g_hole = uint32_t(g_proc->vm.Reserve(0, 0x200000));  // below every guest stack
  RegisterLiftedFunctions(kFns, sizeof kFns / sizeof kFns[0]);
  InitDispatch();
  std::promise<void> done;
  g_done = &done;
  uint32_t tid;
  hle::NewThread(0, kDriver, 0, false, &tid);
  done.get_future().wait();
  if (!g_failures) std::puts("fiber_test: ok");
  return g_failures ? 1 : 0;
}

namespace {

// The guest thread that runs each case on threads of its own, one after
// the other.
void Driver(Ctx& c) {
  const char* k32 = "kernel32.dll";
  g_k = {hle::ThunkFor(k32, "ConvertThreadToFiber"), hle::ThunkFor(k32, "ConvertThreadToFiberEx"),
         hle::ThunkFor(k32, "CreateFiber"),          hle::ThunkFor(k32, "CreateFiberEx"),
         hle::ThunkFor(k32, "SwitchToFiber"),        hle::ThunkFor(k32, "DeleteFiber"),
         hle::ThunkFor(k32, "ConvertFiberToThread"), hle::ThunkFor(k32, "IsThreadAFiber"),
         hle::ThunkFor(k32, "ExitThread"),           hle::ThunkFor(k32, "GetLastError")};

  Check(RunThread(kPingMain, 0) == 0x600D, "the ping-pong thread did not finish");

  g_reserved = uint32_t(g_proc->vm.Reserve(0, 0x20000));
  Check(g_reserved && !g_proc->mem.IsCommitted(g_reserved), "a reserved region is committed");
  RunThread(kFaultMain, 0);

  RunThread(kEhMain, 0);

  Check(RunThread(kExitMain, kReturnFiber) == 0x77,
        "a fiber start routine that returns did not end its thread with its EAX");
  // Checked at once: the next fibers' host stacks may be mapped where it was.
  Check(g_exited_host_local && !HostPageMapped(g_exited_host_local),
        "the host stack of a fiber that ended its thread is still mapped");
  Check(RunThread(kExitMain, kExitThreadFiber) == 0x55,
        "ExitThread in a fiber did not end its thread with its code");
  Check(RunThread(kExitMain, kDeleteSelfFiber) == 1,
        "DeleteFiber of the running fiber did not end its thread with code 1");
  Check(!g_came_back, "a fiber that ended its thread switched back");
  RunThread(kStackMain, 0);
  Check(g_left_host_local && !HostPageMapped(g_left_host_local),
        "the host stack of a fiber left suspended is mapped after its thread ended");
  RunThread(kCleanupMain, 0);

  g_float_switch = true;
  RunThread(kFloatMain, 0);
  g_float_switch = false;
  RunThread(kFloatMain, 0);

  Ret4(c, 0);
  g_done->set_value();
}

}  // namespace
