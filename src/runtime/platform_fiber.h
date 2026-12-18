// The register frame of a suspended fiber context (lowest address first),
// shared by recomp_fiber_switch (platform_fiber.S), which pushes and pops
// it, and platform::MakeFiberContext (platform.h), which lays out a new
// one. Plain #defines: the assembler reads this file too.
#pragma once

#if defined(__aarch64__)
// x19 ... x28, x29 (fp), x30 (lr), d8 ... d15.
#define RECOMP_FIBER_FRAME 160
#define RECOMP_FIBER_X19 0   // a new context: its entry
#define RECOMP_FIBER_X20 8   // a new context: the entry's argument
#define RECOMP_FIBER_X29 80  // a new context: 0, the end of the frame chain
#define RECOMP_FIBER_X30 88  // where the switch returns to
#define RECOMP_FIBER_D8 96
#elif defined(__x86_64__)
// MXCSR (4 bytes) and the x87 CW (2), r15 r14 r13 r12 rbx rbp, the return
// address (the call's own, below the switch's caller frame).
#define RECOMP_FIBER_FRAME 64
#define RECOMP_FIBER_MXCSR 0
#define RECOMP_FIBER_FPUCW 4
#define RECOMP_FIBER_R15 8
#define RECOMP_FIBER_R14 16
#define RECOMP_FIBER_R13 24
#define RECOMP_FIBER_R12 32  // a new context: the entry's argument
#define RECOMP_FIBER_RBX 40  // a new context: its entry
#define RECOMP_FIBER_RBP 48  // a new context: 0
#define RECOMP_FIBER_RET 56  // where the switch returns to
#else
#error "no fiber context switch for this host architecture"
#endif
