#pragma once
// Host platform specifics (Linux, macOS) that the runtime cannot express
// in plain POSIX: signal contexts, stack switching, stat's time fields,
// precise sleeps.
// Everything here is behind one interface so the rest of the runtime has
// no #ifdef __linux__ / __APPLE__.

#include <sys/stat.h>

#include <cfenv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>

#include "runtime/platform_fiber.h"

namespace recomp::platform {

// ---- files
inline timespec StatAccessTime(const struct stat& st) {
#if defined(__APPLE__)
  return st.st_atimespec;
#else
  return st.st_atim;
#endif
}
inline timespec StatModifyTime(const struct stat& st) {
#if defined(__APPLE__)
  return st.st_mtimespec;
#else
  return st.st_mtim;
#endif
}

// Per-user data under $HOME (without XDG_DATA_HOME), with a trailing '/'.
#if defined(__APPLE__)
inline constexpr const char* kUserDataDir = "/Library/Application Support/";
#else
inline constexpr const char* kUserDataDir = "/.local/share/";
#endif

// ---- floating point
// Why this thread's floating-point environment is not the default one the
// x87 model's host-double paths rely on (round to nearest, no flush-to-
// zero or denormals-are-zero, no traps), or nullptr. Checks the control
// register (MXCSR on x86-64, FPCR on arm64) and the behaviour itself.
inline const char* HostFpProblem() {
  if (std::fegetround() != FE_TONEAREST) return "rounding mode is not to nearest";
  std::fenv_t env;
  if (std::fegetenv(&env)) return "fegetenv failed";
#if defined(__x86_64__)
  // FTZ (15), RC (13-14), the exception masks (7-12, all set), DAZ (6).
  if ((env.__mxcsr & 0xFFC0u) != 0x1F80u) return "MXCSR is not the default";
#elif defined(__aarch64__)
  // FZ (24), RMode (22-23), the trap enables IDE (15) and IXE..IOE
  // (8-12), and FEAT_AFP's NEP, AH and FIZ (0-2).
  if (env.__fpcr & 0x01C09F07u) return "FPCR is not the default";
#endif
  volatile double one = 1.0, tiny = 0x1p-1022, denormal = 0x1p-1060;
  if (one + 0x1p-53 != 1.0 || one + 0x1.8p-53 == 1.0 || -one - 0x1.8p-53 == -1.0)
    return "rounding is not to nearest even";
  if (tiny / 4 == 0) return "denormal results are flushed to zero";
  if (denormal * 0x1p100 == 0) return "denormal operands are treated as zero";
  return nullptr;
}

// ---- time
// The host's monotonic clock in nanoseconds (not a guest tick counter).
uint64_t MonotonicNs();
// Sleeps until MonotonicNs() reaches t, without spinning. On an idle
// host it wakes within some tens of microseconds of t (Linux: absolute
// clock_nanosleep with the thread's timer slack at 1 us; macOS:
// mach_wait_until with the thread real-time while it waits).
void SleepUntilNs(uint64_t t);
// The same absolute deadline, but without changing this thread's
// scheduling class: for a thread that called SetThreadRealTime, whose own
// policy a temporary one would overwrite.
void WaitUntilNs(uint64_t t);

// ---- threads
// Gives the calling thread the host scheduling class for a Windows thread
// priority (THREAD_PRIORITY_*: -15 idle .. 15 time critical). macOS: QoS
// classes, user-interactive for highest and time critical (an audio
// engine's thread), utility below normal. Linux: lower priorities only
// (a nicer nice value; raising needs privileges).
void SetThreadPriorityClass(int win_priority);
// A host scheduling class chosen for what a thread does (GameConfig::
// thread_qos). On Apple silicon the QoS class is the only say a process
// has in where a thread runs: user-interactive and user-initiated prefer
// performance cores, utility prefers efficiency cores. `relative` (-15..0)
// ranks a thread below others of its class (a frame's job workers below
// the threads that wait for them). Linux: utility is a nicer nice value;
// the others leave the thread as it is (raising needs privileges).
struct ThreadQos {
  enum Class : uint8_t { kUtility, kUserInitiated, kUserInteractive };
  Class cls = kUserInitiated;
  int relative = 0;
};
// Gives the calling thread class q.
void SetThreadQos(ThreadQos q);
// The calling thread's host scheduling class, for logs ("user-interactive",
// "utility -5", ...; "n/a" where there are none). Valid until the thread
// calls it again.
const char* ThreadQosName();
// Names the calling thread where the host has names (a debugger, Instruments,
// the stack and fault reports); at most 15 bytes are kept.
void SetThreadName(const char* name);
// Makes the calling thread real-time, as an audio render thread is: it is
// woken every period_ns and may compute for computation_ns of it, done by
// constraint_ns (macOS: a Mach time-constraint policy, preemptible; the
// values are clamped to computation <= constraint <= period). Linux: not
// attempted without privileges, false. True if the host granted it.
bool SetThreadRealTime(uint64_t period_ns, uint64_t computation_ns, uint64_t constraint_ns);

// ---- stacks
// Runs fn() on [stack, stack + size) on the calling thread and returns
// when it does (the process main thread must stay the UI thread, but the
// guest needs a bigger stack than the OS gives it).
void RunOnStack(void* stack, size_t size, void (*fn)());

// ---- fibers: resumable switches between host stacks (platform_fiber.S;
// hand-written for arm64 and x86-64 on every host, Apple's included,
// where the ucontext routines are deprecated and swapcontext returns at
// once on iOS and tvOS). A suspended context is a stack pointer; the
// callee-saved registers of the host ABI are stored on that stack, as
// platform_fiber.h lays them out (arm64: x19-x30, d8-d15; x86-64: rbx,
// rbp, r12-r15, MXCSR, x87 CW).
//
// Inline here, so that only code using fibers needs platform_fiber.S (some
// targets build platform.cpp on its own).
extern "C" void recomp_fiber_switch(void** from, void* to);
extern "C" void recomp_fiber_start();

// A context on [stack, stack + size) that, the first time it is switched
// to, calls entry(arg) as the outermost frame of that stack (no caller for
// unwinders or backtraces). entry must never return: it ends by switching
// away for good.
inline void* MakeFiberContext(void* stack, size_t size, void (*entry)(void*), void* arg) {
  // The register frame recomp_fiber_switch pops, below a 16-byte aligned
  // top: it returns into recomp_fiber_start, which calls entry(arg) with
  // the stack aligned as the ABI wants at a call.
  const uintptr_t top = (reinterpret_cast<uintptr_t>(stack) + size) & ~uintptr_t(15);
  static_assert(RECOMP_FIBER_FRAME % 16 == 0);
  auto* f = reinterpret_cast<uint8_t*>(top - RECOMP_FIBER_FRAME);
  auto slot = [f](size_t off, uint64_t v) { std::memcpy(f + off, &v, sizeof v); };
  std::memset(f, 0, RECOMP_FIBER_FRAME);  // the frame pointer 0 ends the frame chain
#if defined(__aarch64__)
  slot(RECOMP_FIBER_X19, reinterpret_cast<uint64_t>(entry));
  slot(RECOMP_FIBER_X20, reinterpret_cast<uint64_t>(arg));
  slot(RECOMP_FIBER_X30, reinterpret_cast<uint64_t>(&recomp_fiber_start));
#else
  // After the switch's `ret` (the return address is the frame's last slot)
  // rsp is 16-byte aligned, as it must be at recomp_fiber_start's call.
  static_assert(RECOMP_FIBER_RET + 8 == RECOMP_FIBER_FRAME);
  constexpr uint32_t kMxcsrDefault = 0x1F80;
  constexpr uint16_t kHostFpuCwDefault = 0x037F;  // 64-bit precision, nearest, all masked
  std::memcpy(f + RECOMP_FIBER_MXCSR, &kMxcsrDefault, 4);
  std::memcpy(f + RECOMP_FIBER_FPUCW, &kHostFpuCwDefault, 2);
  slot(RECOMP_FIBER_R12, reinterpret_cast<uint64_t>(arg));
  slot(RECOMP_FIBER_RBX, reinterpret_cast<uint64_t>(entry));
  slot(RECOMP_FIBER_RET, reinterpret_cast<uint64_t>(&recomp_fiber_start));
#endif
  return f;
}

// Suspends the calling context into *from and resumes `to`; returns when
// some context switches back to *from.
inline void SwitchFiberContext(void** from, void* to) { recomp_fiber_switch(from, to); }

// ---- faults (SIGSEGV/SIGBUS handlers; `uc` is the handler's ucontext)
struct FaultContext {
  bool write_known = false;  // whether `write` comes from the CPU
  bool write = false;
  uintptr_t pc = 0;
  // Return address of the faulting function's caller as far as the
  // registers show it: [sp] on x86-64 at a call through null, the link
  // register on arm64. 0 when unknown.
  uintptr_t caller = 0;
  // The frame pointer and stack pointer then (0 when unknown): the fault
  // report walks the interrupted thread's frames from them.
  uintptr_t fp = 0, sp = 0;
};
FaultContext ReadFaultContext(const void* uc);

// Whether a C++ exception thrown inside a signal handler unwinds through
// the signal frame into the interrupted code. glibc's unwinder steps
// through the kernel's signal trampoline; Darwin's does not.
#if defined(__APPLE__)
inline constexpr bool kThrowThroughSignalFrames = false;
#else
inline constexpr bool kThrowThroughSignalFrames = true;
#endif

// Where kThrowThroughSignalFrames is false: makes the interrupted thread
// resume, when the handler returns, in fn() as if the faulting instruction
// had called it. An exception fn() throws then unwinds through the
// faulting function like one thrown by a call made there. The faulting
// function must have a frame record (lifted code is built with
// -mno-omit-leaf-frame-pointer on such hosts: the link register is
// overwritten). False if this host has no implementation.
bool RedirectToCall(void* uc, void (*fn)());

}  // namespace recomp::platform
