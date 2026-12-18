// Resumable switches between host stacks, for guest fibers (platform.h,
// "fibers"; ARCHITECTURE.md, "Fibers").
//
// A separate assembly file, not inline assembly: switching the stack
// pointer cannot be written in C++, and the ucontext routines are
// deprecated on macOS and do nothing on iOS and tvOS. Product constraints
// (ARCHITECTURE.md, "Goals and hard constraints") allow this one file.
//
// recomp_fiber_switch(void** from, void* to): pushes the callee-saved
// registers of the host ABI on the current stack, stores the stack pointer
// in *from, loads `to` as the stack pointer, pops the registers saved there
// and returns into the context that saved them. Everything else is
// caller-saved, so the C++ call to this function already preserves it.
//
// recomp_fiber_start: where a context made by MakeFiberContext first
// returns to. It calls entry(arg), which must never return. It is the
// outermost frame of the fiber's stack: no return address (CFI) and a null
// frame pointer, so unwinders and backtraces stop there.
//
// The register frame's layout is platform_fiber.h's.

#include "runtime/platform_fiber.h"

#if defined(__APPLE__)
#define F(name) _##name
#else
#define F(name) name
#endif

#if defined(__aarch64__)

#if !defined(__APPLE__)
#define TYPE(name) .type name, %function
#else
#define TYPE(name)
#endif

  .text
  .globl F(recomp_fiber_switch)
  TYPE(recomp_fiber_switch)
  .p2align 2
F(recomp_fiber_switch):
  sub sp, sp, #RECOMP_FIBER_FRAME
  stp x19, x20, [sp, #RECOMP_FIBER_X19]
  stp x21, x22, [sp, #RECOMP_FIBER_X19 + 16]
  stp x23, x24, [sp, #RECOMP_FIBER_X19 + 32]
  stp x25, x26, [sp, #RECOMP_FIBER_X19 + 48]
  stp x27, x28, [sp, #RECOMP_FIBER_X19 + 64]
  stp x29, x30, [sp, #RECOMP_FIBER_X29]
  stp d8, d9, [sp, #RECOMP_FIBER_D8]
  stp d10, d11, [sp, #RECOMP_FIBER_D8 + 16]
  stp d12, d13, [sp, #RECOMP_FIBER_D8 + 32]
  stp d14, d15, [sp, #RECOMP_FIBER_D8 + 48]
  mov x9, sp
  str x9, [x0]
  mov sp, x1
  ldp x19, x20, [sp, #RECOMP_FIBER_X19]
  ldp x21, x22, [sp, #RECOMP_FIBER_X19 + 16]
  ldp x23, x24, [sp, #RECOMP_FIBER_X19 + 32]
  ldp x25, x26, [sp, #RECOMP_FIBER_X19 + 48]
  ldp x27, x28, [sp, #RECOMP_FIBER_X19 + 64]
  ldp x29, x30, [sp, #RECOMP_FIBER_X29]
  ldp d8, d9, [sp, #RECOMP_FIBER_D8]
  ldp d10, d11, [sp, #RECOMP_FIBER_D8 + 16]
  ldp d12, d13, [sp, #RECOMP_FIBER_D8 + 32]
  ldp d14, d15, [sp, #RECOMP_FIBER_D8 + 48]
  add sp, sp, #RECOMP_FIBER_FRAME
  ret
#if !defined(__APPLE__)
  .size recomp_fiber_switch, . - recomp_fiber_switch
#endif

  .globl F(recomp_fiber_start)
  TYPE(recomp_fiber_start)
  .p2align 2
F(recomp_fiber_start):
  .cfi_startproc
  .cfi_undefined 30
  mov x29, #0
  mov x0, x20
  blr x19
  brk #1
  .cfi_endproc
#if !defined(__APPLE__)
  .size recomp_fiber_start, . - recomp_fiber_start
  .section .note.GNU-stack, "", %progbits
#endif

#elif defined(__x86_64__)

#if !defined(__APPLE__)
#define TYPE(name) .type name, @function
#else
#define TYPE(name)
#endif

// The SysV ABI makes the control bits of MXCSR and the x87 control word
// callee-saved, so a switch keeps each context's own: this saves and loads
// host state, it never sets a mode of its own (a new context starts with
// the defaults, MakeFiberContext).
  .text
  .globl F(recomp_fiber_switch)
  TYPE(recomp_fiber_switch)
  .p2align 4
F(recomp_fiber_switch):
  subq $RECOMP_FIBER_RET, %rsp
  movq %r15, RECOMP_FIBER_R15(%rsp)
  movq %r14, RECOMP_FIBER_R14(%rsp)
  movq %r13, RECOMP_FIBER_R13(%rsp)
  movq %r12, RECOMP_FIBER_R12(%rsp)
  movq %rbx, RECOMP_FIBER_RBX(%rsp)
  movq %rbp, RECOMP_FIBER_RBP(%rsp)
  stmxcsr RECOMP_FIBER_MXCSR(%rsp)
  fnstcw RECOMP_FIBER_FPUCW(%rsp)
  movq %rsp, (%rdi)
  movq %rsi, %rsp
  ldmxcsr RECOMP_FIBER_MXCSR(%rsp)
  fldcw RECOMP_FIBER_FPUCW(%rsp)
  movq RECOMP_FIBER_R15(%rsp), %r15
  movq RECOMP_FIBER_R14(%rsp), %r14
  movq RECOMP_FIBER_R13(%rsp), %r13
  movq RECOMP_FIBER_R12(%rsp), %r12
  movq RECOMP_FIBER_RBX(%rsp), %rbx
  movq RECOMP_FIBER_RBP(%rsp), %rbp
  addq $RECOMP_FIBER_RET, %rsp
  ret
#if !defined(__APPLE__)
  .size recomp_fiber_switch, . - recomp_fiber_switch
#endif

  .globl F(recomp_fiber_start)
  TYPE(recomp_fiber_start)
  .p2align 4
F(recomp_fiber_start):
  .cfi_startproc
  .cfi_undefined rip
  xorl %ebp, %ebp
  movq %r12, %rdi
  callq *%rbx
  ud2
  .cfi_endproc
#if !defined(__APPLE__)
  .size recomp_fiber_start, . - recomp_fiber_start
  .section .note.GNU-stack, "", @progbits
#endif

#endif
