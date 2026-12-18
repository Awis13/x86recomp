// kernel32: fibers (CreateFiber, ConvertThreadToFiber, SwitchToFiber,
// DeleteFiber and their Ex forms) for 32-bit guests. See ARCHITECTURE.md,
// "Fibers".
//
// Lifted code mirrors the guest's call stack on the host stack, so a fiber
// needs a host stack of its own besides its guest stack, and SwitchToFiber
// switches both: the host one with platform::SwitchFiberContext (the
// callee-saved host registers), the guest one by saving the registers
// SwitchToFiber's caller keeps (ebx, esi, edi, ebp, esp; ecx, edx and
// EFLAGS as well, which costs nothing) and the TEB fields that belong to a
// fiber (fs:[0] ExceptionList, fs:[4] StackBase, fs:[8] StackLimit,
// fs:[0x10] FiberData), and loading the target's. Both fibers are inside a
// SwitchToFiber call at that point (or the target is new), so each resumes
// by returning from its own call.

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <map>
#include <mutex>

#include "runtime/hle/hle.h"
#include "runtime/hle/kernel32_state.h"
#include "runtime/hle/win32.h"
#include "runtime/lifted.h"
#include "runtime/log.h"
#include "runtime/platform.h"
#include "runtime/sse.h"
#include "runtime/watchdog.h"

// Exported by both C++ ABI libraries; Apple's <cxxabi.h> does not declare it.
namespace __cxxabiv1 {
struct __cxa_eh_globals;
extern "C" __cxa_eh_globals* __cxa_get_globals() noexcept;
}  // namespace __cxxabiv1

namespace recomp::hle {
namespace {

using win32::kErrorAlreadyFiber;
using win32::kErrorAlreadyThread;

constexpr uint32_t kFiberFlagFloatSwitch = 0x1;
// Host stacks of fibers, mapped untouched, with an inaccessible page below.
// Every guest call is a host call, so a deep guest recursion is as deep on
// the host, and the host stack is sized to outlast the guest's: 32 times
// the guest stack. That ratio was measured once, on one game's lifted code
// (arm64, -O2): host frames against the guest stack bytes the same
// function holds at its deepest call site, where most functions were far
// below it and few above. Other games and compilers may differ. At least
// 16 MiB, for host code that runs on the fiber without guest frames (a
// graphics call), at most the 256 MiB a thread has.
constexpr size_t kHostPerGuest = 32, kHostStackMin = 16u << 20, kHostStackMax = 256u << 20;
// The guest FIBER structure, as on Windows: FiberData, ExceptionList,
// StackBase, StackLimit, DeallocationStack, written when the fiber is
// made and each time it is switched away from. The rest of Windows'
// structure (the saved CONTEXT, FLS data) is kept on the host side.
constexpr uint32_t kBlockSize = 0x40;

// The C++ runtime's per-thread exception state (libc++abi and libstdc++
// both start their __cxa_eh_globals with these): the stack of exceptions
// being handled, and the count of those thrown and not yet caught. A
// fiber suspended inside a catch block keeps its own; the next fiber must
// not end that catch for it.
struct EhState {
  void* caught = nullptr;
  unsigned int uncaught = 0;
};
EhState& Eh() { return *reinterpret_cast<EhState*>(__cxxabiv1::__cxa_get_globals()); }

struct Fiber {
  gaddr block = 0;        // the guest FIBER (0 once the guest freed it)
  Thread* thread = nullptr;  // the thread it runs on, from its first run
  // kExiting: it ended its thread, which is switching away from it for good
  // (EndThread); kExited: it will not run again (it ended its thread, or
  // its thread ended while it was suspended).
  enum State { kNew, kRunning, kSuspended, kExiting, kExited } state = kNew;
  bool converted = false;  // a converted thread: runs on the thread's own stacks
  bool float_switch = false;  // FIBER_FLAG_FLOAT_SWITCH
  gaddr start = 0, param = 0;
  // Guest stack the fiber owns (not a converted thread's).
  gaddr stack_lo = 0, stack_hi = 0;
  // Guest state while it is not running.
  uint32_t ebx = 0, ecx = 0, edx = 0, esi = 0, edi = 0, ebp = 0, esp = 0, eflags = 0x202;
  uint32_t except_list = kSehChainEnd, teb_stack_base = 0, teb_stack_limit = 0;
  uint16_t fpu_cw = kThreadFpuControlWord;
  uint32_t mxcsr = sse::kMxcsrDefault;
  // The import call the watchdog names for the thread (t_wd_hle_name,
  // t_wd_hle_ret) while it is not running: its SwitchToFiber, none if new.
  const char* wd_name = nullptr;
  uint64_t wd_ret = 0;
  // Host side.
  void* host_sp = nullptr;      // the suspended context
  void* host_map = nullptr;     // mmap of its host stack (guard page included)
  size_t host_map_size = 0;
  EhState eh;
};

std::mutex g_mu;  // g_fibers and every Fiber's state, block and thread
std::map<gaddr, Fiber*> g_fibers;  // by guest FIBER address

// The calling thread's fibers.
struct ThreadFibers {
  Fiber* current = nullptr;    // the fiber this thread runs (also after ConvertFiberToThread)
  Fiber* converted = nullptr;  // the thread's own stacks, from its first ConvertThreadToFiber
  bool is_fiber = false;       // between ConvertThreadToFiber and ConvertFiberToThread
  // Set by a fiber that ends the thread, for the converted fiber, which the
  // thread then unwinds from (EndThread).
  bool exit_pending = false;
  uint32_t exit_code = 0;
  Fiber* exited = nullptr;
  // The fiber just switched away from: running until the switch is done
  // (so that no other thread frees its host stack under it), suspended by
  // the context switched to (Arrived).
  Fiber* switched_from = nullptr;
};
thread_local ThreadFibers t_fibers;

Fiber* FindLocked(gaddr block) {
  auto it = g_fibers.find(block);
  return it == g_fibers.end() ? nullptr : it->second;
}

gaddr NewBlock(gaddr param) {
  gaddr b = HeapAllocProcess(kBlockSize, true);
  if (!b) FatalF("out of guest memory for a fiber");
  Wr32(b + 0x00, uint32_t(param));
  return b;
}

void WriteBlockStack(const Fiber* f) {
  if (!f->block) return;
  Wr32(f->block + 0x04, f->except_list);
  Wr32(f->block + 0x08, f->teb_stack_base);
  Wr32(f->block + 0x0C, f->teb_stack_limit);
}

// Frees f's guest FIBER: the guest can no longer name it.
void FreeBlockLocked(Fiber* f) {
  if (!f->block) return;
  g_fibers.erase(f->block);
  HeapFreeProcess(f->block);
  f->block = 0;
}

void FreeHostStack(Fiber* f) {
  if (f->host_map) munmap(f->host_map, f->host_map_size);
  f->host_map = nullptr;
  f->host_map_size = 0;
}

// Frees what a fiber that will not run again owns; the converted fiber of a
// thread is the thread's own and keeps its object while the thread lives.
void FreeFiberLocked(Fiber* f) {
  FreeBlockLocked(f);
  if (f->converted) return;
  FreeHostStack(f);
  if (f->stack_lo) g_proc->vm.Release(f->stack_lo);
  delete f;
}

// The registers and TEB fields of the calling (32-bit) guest thread that
// belong to its current fiber, saved into it and loaded from another.
void SaveGuest(const Ctx& c, Fiber* f) {
  f->ebx = c.ebx;
  f->ecx = c.ecx;
  f->edx = c.edx;
  f->esi = c.esi;
  f->edi = c.edi;
  f->ebp = c.ebp;
  f->esp = c.esp;
  f->eflags = c.eflags;
  const gaddr teb = c.fs_base;
  f->except_list = Rd32(teb + 0x00);
  f->teb_stack_base = Rd32(teb + 0x04);
  f->teb_stack_limit = Rd32(teb + 0x08);
  if (f->float_switch) {
    f->fpu_cw = x87::ControlWord(c.fpu);
    f->mxcsr = c.mxcsr;
  }
  WriteBlockStack(f);
}

void LoadGuest(Ctx& c, const Fiber* f) {
  c.ebx = f->ebx;
  c.ecx = f->ecx;
  c.edx = f->edx;
  c.esi = f->esi;
  c.edi = f->edi;
  c.ebp = f->ebp;
  c.esp = f->esp;
  c.eflags = f->eflags;
  const gaddr teb = c.fs_base;
  Wr32(teb + 0x00, f->except_list);
  Wr32(teb + 0x04, f->teb_stack_base);
  Wr32(teb + 0x08, f->teb_stack_limit);
  Wr32(teb + 0x10, uint32_t(f->block));
  if (f->float_switch) {
    x87::SetControlWord(c.fpu, f->fpu_cw);
    c.mxcsr = f->mxcsr;
  }
}

// First thing in a context that was switched to.
void Arrived() {
  ThreadFibers& tf = t_fibers;
  std::lock_guard<std::mutex> l(g_mu);
  if (tf.switched_from && tf.switched_from->state == Fiber::kRunning)
    tf.switched_from->state = Fiber::kSuspended;
  tf.switched_from = nullptr;
}

// Runs in the context `from` once something switched back to it.
void Resumed() {
  Arrived();
  ThreadFibers& tf = t_fibers;
  if (!tf.exit_pending) return;
  // A fiber ended the thread and switched here, to the converted fiber,
  // whose host stack goes down to RunGuestThread: unwind it from here, as
  // ExitThread does. The fiber that ended is not running any more, so its
  // host stack can go; the rest goes with DeleteFiber (or now, if the
  // guest has already freed its FIBER, DeleteFiber having left the rest to
  // this side while the thread was still on that stack).
  tf.exit_pending = false;
  {
    std::lock_guard<std::mutex> l(g_mu);
    Fiber* x = tf.exited;
    tf.exited = nullptr;
    FreeHostStack(x);
    x->state = Fiber::kExited;
    if (!x->block) FreeFiberLocked(x);
  }
  GuestSyncFence();  // as ExitThread
  throw GuestThreadExit{tf.exit_code};
}

// Leaves the current fiber `from` for `to` (both on this thread; `to` new
// or suspended, and checked by the caller). A fiber that is ending its
// thread (kExiting) is not saved: it never runs again, and another thread
// may free its FIBER as soon as the lock is released.
void SwitchLocked(Ctx& c, ThreadFibers& tf, Fiber* from, Fiber* to,
                  std::unique_lock<std::mutex>& lock) {
  to->thread = c.thread;
  to->state = Fiber::kRunning;
  tf.switched_from = from;
  const bool save = from->state != Fiber::kExiting;
  lock.unlock();
  if (save) SaveGuest(c, from);
  LoadGuest(c, to);
  tf.current = to;
  from->wd_name = t_wd_hle_name;
  from->wd_ret = t_wd_hle_ret;
  t_wd_hle_name = to->wd_name;
  t_wd_hle_ret = to->wd_ret;
  from->eh = Eh();
  Eh() = to->eh;
  platform::SwitchFiberContext(&from->host_sp, to->host_sp);
  Resumed();
}

// Ends the thread from a fiber that is not its converted one (its start
// routine returned, or it called ExitThread or deleted itself): the
// thread's own host stack, held by the converted fiber, is where the
// thread unwinds from (Resumed). Never returns.
[[noreturn]] void EndThread(Ctx& c, Fiber* f, uint32_t code) {
  ThreadFibers& tf = t_fibers;
  Fiber* base = tf.converted;
  std::unique_lock<std::mutex> lock(g_mu);
  if (!base || base == f || base->state != Fiber::kSuspended)
    FatalF("fiber %08X ends its thread, whose own fiber is not suspended", uint32_t(f->block));
  f->state = Fiber::kExiting;
  tf.exit_pending = true;
  tf.exit_code = code;
  tf.exited = f;
  SwitchLocked(c, tf, f, base, lock);
  FatalF("an ended fiber was resumed");
}

// The first frame on a fiber's host stack: runs its start routine on its
// guest stack. Returning from the start routine ends the thread, with the
// routine's EAX as exit code (a LPFIBER_START_ROUTINE returns nothing; on
// Windows the thread exits with whatever it left there).
void FiberMain(void* arg) {
  Arrived();
  Fiber* f = static_cast<Fiber*>(arg);
  Ctx& c = f->thread->ctx;
  uint32_t code;
  try {
    code = uint32_t(CallGuest(c, f->start, {f->param}));
  } catch (const GuestThreadExit& e) {
    code = e.code;
  } catch (const GuestResume& r) {
    FatalF("guest exception continuation to %08llX (frame %08llX) left fiber %08X",
           (unsigned long long)r.target, (unsigned long long)r.ebp, uint32_t(f->block));
  }
  EndThread(c, f, code);
}

uint32_t NewFiber(uint64_t commit, uint64_t reserve, uint32_t flags, gaddr start, gaddr param) {
  if (g_proc->x64) FatalF("fibers in x64 guests are not supported");
  // Stack sizes as Windows takes them: the EXE's reserve by default, more
  // if the commit size asks for more (then in whole megabytes). The whole
  // reservation is committed, as for threads.
  constexpr uint64_t kMiB = 0x100000;
  if (!reserve) reserve = g_proc->img.stack_reserve ? g_proc->img.stack_reserve : kMiB;
  if (commit >= reserve) reserve = (commit + kMiB - 1) & ~(kMiB - 1);
  reserve = (reserve + 0xFFFF) & ~uint64_t(0xFFFF);
  const gaddr lo = g_proc->vm.Reserve(0, reserve);
  if (!lo || !g_proc->vm.Commit(lo, reserve, Prot::RW)) {
    if (lo) g_proc->vm.Release(lo);
    SetLastError(win32::kErrorNotEnoughMemory);
    return 0;
  }
  auto* f = new Fiber;
  f->float_switch = flags & kFiberFlagFloatSwitch;
  f->start = start;
  f->param = param;
  f->stack_lo = lo;
  f->stack_hi = lo + reserve;
  f->esp = uint32_t(f->stack_hi - 16);
  f->teb_stack_base = uint32_t(f->stack_hi);
  f->teb_stack_limit = uint32_t(f->stack_lo);

  const size_t page = size_t(sysconf(_SC_PAGESIZE));
  const size_t host =
      std::clamp<size_t>(size_t(reserve) * kHostPerGuest, kHostStackMin, kHostStackMax);
  void* m = mmap(nullptr, host + page, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (m == MAP_FAILED) FatalF("cannot map a %zu byte host stack for a fiber", host + page);
  if (mprotect(m, page, PROT_NONE) != 0)  // the guard page: an overflow faults
    FatalF("cannot protect the guard page of a fiber's host stack");
  f->host_map = m;
  f->host_map_size = host + page;
  f->host_sp = platform::MakeFiberContext(static_cast<uint8_t*>(m) + page, host, FiberMain, f);

  f->block = NewBlock(param);
  WriteBlockStack(f);
  Wr32(f->block + 0x10, uint32_t(f->stack_lo));  // DeallocationStack
  std::lock_guard<std::mutex> l(g_mu);
  g_fibers[f->block] = f;
  return uint32_t(f->block);
}

uint32_t ConvertThread(Ctx& c, gaddr param, uint32_t flags) {
  if (g_proc->x64) FatalF("fibers in x64 guests are not supported");
  ThreadFibers& tf = t_fibers;
  if (tf.is_fiber) {
    SetLastError(kErrorAlreadyFiber);
    return 0;
  }
  std::lock_guard<std::mutex> l(g_mu);
  Fiber* f = tf.current;
  if (!f) {  // the thread's own stacks
    f = tf.converted = tf.current = new Fiber;
    f->converted = true;
    f->thread = c.thread;
    f->state = Fiber::kRunning;
  }
  f->float_switch = flags & kFiberFlagFloatSwitch;
  f->param = param;
  f->block = NewBlock(param);
  const gaddr teb = c.fs_base;
  f->except_list = Rd32(teb + 0x00);
  f->teb_stack_base = Rd32(teb + 0x04);
  f->teb_stack_limit = Rd32(teb + 0x08);
  WriteBlockStack(f);
  Wr32(f->block + 0x10, f->converted ? uint32_t(c.thread->stack_lo) : uint32_t(f->stack_lo));
  g_fibers[f->block] = f;
  Wr32(teb + 0x10, uint32_t(f->block));
  tf.is_fiber = true;
  return uint32_t(f->block);
}

HLE("kernel32.dll", CreateFiber, 3) {
  return NewFiber(Arg(c, 0), 0, 0, Arg(c, 1), Arg(c, 2));
}

// CreateFiberEx(commit, reserve, flags, start, param).
HLE("kernel32.dll", CreateFiberEx, 5) {
  return NewFiber(Arg(c, 0), Arg(c, 1), uint32_t(Arg(c, 2)), Arg(c, 3), Arg(c, 4));
}

HLE("kernel32.dll", ConvertThreadToFiber, 1) { return ConvertThread(c, Arg(c, 0), 0); }

HLE("kernel32.dll", ConvertThreadToFiberEx, 2) {
  return ConvertThread(c, Arg(c, 0), uint32_t(Arg(c, 1)));
}

HLE("kernel32.dll", ConvertFiberToThread, 0) {
  ThreadFibers& tf = t_fibers;
  if (!tf.is_fiber) {
    SetLastError(kErrorAlreadyThread);
    return 0;
  }
  // The thread goes on where it is, on the current fiber's stacks; only the
  // guest FIBER goes. The host side stays the thread's current context.
  std::lock_guard<std::mutex> l(g_mu);
  FreeBlockLocked(tf.current);
  Wr32(c.fs_base + 0x10, 0);
  tf.is_fiber = false;
  return 1;
}

HLE("kernel32.dll", IsThreadAFiber, 0) { return t_fibers.is_fiber ? 1 : 0; }

HLE("kernel32.dll", SwitchToFiber, 1) {
  const gaddr target = Arg(c, 0);
  ThreadFibers& tf = t_fibers;
  std::unique_lock<std::mutex> lock(g_mu);
  Fiber* to = FindLocked(target);
  if (!to) FatalF("SwitchToFiber(%08X): not a fiber", uint32_t(target));
  if (!tf.is_fiber)
    FatalF("SwitchToFiber(%08X) on thread %04X, which is not a fiber", uint32_t(target),
           c.thread->tid);
  Fiber* from = tf.current;
  if (to == from) return 0;
  if (to->state == Fiber::kRunning)
    FatalF("SwitchToFiber(%08X): the fiber is running on thread %04X", uint32_t(target),
           to->thread ? to->thread->tid : 0);
  if (to->state == Fiber::kExiting || to->state == Fiber::kExited)
    FatalF("SwitchToFiber(%08X): the fiber has ended, or its thread has", uint32_t(target));
  // Lifted frames keep the Ctx of the thread they started on, so a fiber
  // stays on that thread (on Windows one may move to another thread).
  if (to->thread && to->thread != c.thread)
    FatalF("SwitchToFiber(%08X) on thread %04X: the fiber ran on thread %04X, and fibers "
           "cannot move between threads here", uint32_t(target), c.thread->tid,
           to->thread->tid);
  SwitchLocked(c, tf, from, to, lock);
  return 0;
}

HLE("kernel32.dll", DeleteFiber, 1) {
  const gaddr target = Arg(c, 0);
  ThreadFibers& tf = t_fibers;
  std::unique_lock<std::mutex> lock(g_mu);
  Fiber* f = FindLocked(target);
  if (!f) FatalF("DeleteFiber(%08X): not a fiber", uint32_t(target));
  if (f == tf.current && tf.is_fiber) {
    // Deleting the running fiber ends the thread (exit code 1, as in Wine).
    FreeBlockLocked(f);
    Wr32(c.fs_base + 0x10, 0);
    tf.is_fiber = false;
    if (f->converted) {
      lock.unlock();
      GuestSyncFence();
      throw GuestThreadExit{1};
    }
    lock.unlock();
    EndThread(c, f, 1);
  }
  if (f->state == Fiber::kRunning)
    FatalF("DeleteFiber(%08X): the fiber is running on thread %04X", uint32_t(target),
           f->thread ? f->thread->tid : 0);
  if (f->state == Fiber::kExiting) {
    // Its thread is still switching away from it, on its host stack: the
    // FIBER goes now, the rest once the thread has left it (Resumed).
    FreeBlockLocked(f);
    return 0;
  }
  // A suspended fiber's host frames are dropped without unwinding them, as
  // Windows drops its stack.
  FreeFiberLocked(f);
  return 0;
}

}  // namespace

void FibersThreadFinished() {
  ThreadFibers& tf = t_fibers;
  if (!tf.converted) return;
  std::lock_guard<std::mutex> l(g_mu);
  // The thread's suspended fibers can never run again (a fiber stays on its
  // thread): their host stacks go now, their frames dropped as DeleteFiber
  // drops them; their FIBERs and guest stacks stay until DeleteFiber. New
  // fibers may still run on another thread.
  for (auto& [block, s] : g_fibers) {
    if (s->thread != tf.converted->thread || s->converted || s->state != Fiber::kSuspended)
      continue;
    FreeHostStack(s);
    s->state = Fiber::kExited;
  }
  Fiber* f = tf.converted;
  if (f->block) {
    f->state = Fiber::kExited;
    f->converted = false;  // DeleteFiber frees the object now
  } else {
    delete f;
  }
  tf = ThreadFibers{};
}

}  // namespace recomp::hle
