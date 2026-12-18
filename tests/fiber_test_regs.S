// fiber_test's register check of recomp_fiber_switch (runtime/
// platform_fiber.S): each callee-saved register of the host ABI must hold
// its value across a switch away and back, while the other context puts
// other values in all of them.
//
// uint64_t recomp_test_switch_keeps_regs(void** from, void* to): loads a
// pattern into every callee-saved register, switches from -> to, and once
// switched back returns a mask of the registers that changed.
//   arm64:  bit i for x19+i (0-9), bit 10+j for d8+j (0-7), bit 18 for x29
//   x86-64: bit 0 rbx, 1 rbp, 2-5 r12-r15, 6 MXCSR, 7 x87 CW
// void recomp_test_clobber_switch(void** from, void* to): puts other values
// in all of them, switches from -> to, and restores its caller's once
// switched back.

#if defined(__aarch64__) || defined(__arm64__)

#if defined(__APPLE__)
#define F(name) _##name
#else
#define F(name) name
#endif

.macro SAVE_ALL
  stp x29, x30, [sp, #-16]!
  mov x29, sp
  sub sp, sp, #144
  stp x19, x20, [sp, #0]
  stp x21, x22, [sp, #16]
  stp x23, x24, [sp, #32]
  stp x25, x26, [sp, #48]
  stp x27, x28, [sp, #64]
  stp d8, d9, [sp, #80]
  stp d10, d11, [sp, #96]
  stp d12, d13, [sp, #112]
  stp d14, d15, [sp, #128]
.endm

.macro RESTORE_ALL
  ldp x19, x20, [sp, #0]
  ldp x21, x22, [sp, #16]
  ldp x23, x24, [sp, #32]
  ldp x25, x26, [sp, #48]
  ldp x27, x28, [sp, #64]
  ldp d8, d9, [sp, #80]
  ldp d10, d11, [sp, #96]
  ldp d12, d13, [sp, #112]
  ldp d14, d15, [sp, #128]
  add sp, sp, #144
  ldp x29, x30, [sp], #16
.endm

// x<n> = (tag << 48) | n
.macro SETX n, tag
  mov x\n, #\n
  movk x\n, #\tag, lsl #48
.endm
// d<n> = (tag << 48) | 0x100 | n
.macro SETD n, tag
  mov x9, #(0x100 + \n)
  movk x9, #\tag, lsl #48
  fmov d\n, x9
.endm
.macro CHECKX n, tag, bit
  mov x9, #\n
  movk x9, #\tag, lsl #48
  cmp x\n, x9
  cset x10, ne
  orr x12, x12, x10, lsl #\bit
.endm
.macro CHECKD n, tag, bit
  mov x9, #(0x100 + \n)
  movk x9, #\tag, lsl #48
  fmov x11, d\n
  cmp x11, x9
  cset x10, ne
  orr x12, x12, x10, lsl #\bit
.endm

  .text
  .globl F(recomp_test_switch_keeps_regs)
  .p2align 2
F(recomp_test_switch_keeps_regs):
  SAVE_ALL
  SETX 19, 0xA119
  SETX 20, 0xA119
  SETX 21, 0xA119
  SETX 22, 0xA119
  SETX 23, 0xA119
  SETX 24, 0xA119
  SETX 25, 0xA119
  SETX 26, 0xA119
  SETX 27, 0xA119
  SETX 28, 0xA119
  SETD 8, 0xA1D8
  SETD 9, 0xA1D8
  SETD 10, 0xA1D8
  SETD 11, 0xA1D8
  SETD 12, 0xA1D8
  SETD 13, 0xA1D8
  SETD 14, 0xA1D8
  SETD 15, 0xA1D8
  bl F(recomp_fiber_switch)
  mov x12, #0
  CHECKX 19, 0xA119, 0
  CHECKX 20, 0xA119, 1
  CHECKX 21, 0xA119, 2
  CHECKX 22, 0xA119, 3
  CHECKX 23, 0xA119, 4
  CHECKX 24, 0xA119, 5
  CHECKX 25, 0xA119, 6
  CHECKX 26, 0xA119, 7
  CHECKX 27, 0xA119, 8
  CHECKX 28, 0xA119, 9
  CHECKD 8, 0xA1D8, 10
  CHECKD 9, 0xA1D8, 11
  CHECKD 10, 0xA1D8, 12
  CHECKD 11, 0xA1D8, 13
  CHECKD 12, 0xA1D8, 14
  CHECKD 13, 0xA1D8, 15
  CHECKD 14, 0xA1D8, 16
  CHECKD 15, 0xA1D8, 17
  add x9, sp, #144  // x29 as SAVE_ALL left it
  cmp x29, x9
  cset x10, ne
  orr x12, x12, x10, lsl #18
  mov x0, x12
  add x29, sp, #144  // the epilogue below does not depend on it
  RESTORE_ALL
  ret

  .globl F(recomp_test_clobber_switch)
  .p2align 2
F(recomp_test_clobber_switch):
  SAVE_ALL
  SETX 19, 0xBAD0
  SETX 20, 0xBAD0
  SETX 21, 0xBAD0
  SETX 22, 0xBAD0
  SETX 23, 0xBAD0
  SETX 24, 0xBAD0
  SETX 25, 0xBAD0
  SETX 26, 0xBAD0
  SETX 27, 0xBAD0
  SETX 28, 0xBAD0
  SETD 8, 0xBAD1
  SETD 9, 0xBAD1
  SETD 10, 0xBAD1
  SETD 11, 0xBAD1
  SETD 12, 0xBAD1
  SETD 13, 0xBAD1
  SETD 14, 0xBAD1
  SETD 15, 0xBAD1
  mov x29, #0xBAD
  bl F(recomp_fiber_switch)
  RESTORE_ALL
  ret

#if !defined(__APPLE__)
  .section .note.GNU-stack, "", %progbits
#endif

#elif defined(__x86_64__)

#if defined(__APPLE__)
#define F(name) _##name
#else
#define F(name) name
#endif

  .text
  .globl F(recomp_test_switch_keeps_regs)
  .p2align 4
F(recomp_test_switch_keeps_regs):
  pushq %rbp
  pushq %rbx
  pushq %r12
  pushq %r13
  pushq %r14
  pushq %r15
  subq $24, %rsp            // MXCSR and CW of the caller, then scratch
  stmxcsr (%rsp)
  fnstcw 4(%rsp)
  movq $0xA1190001, %rbx
  movq $0xA1190002, %rbp
  movq $0xA1190003, %r12
  movq $0xA1190004, %r13
  movq $0xA1190005, %r14
  movq $0xA1190006, %r15
  movl $0x7F80, 8(%rsp)     // round toward zero, all masked
  ldmxcsr 8(%rsp)
  movw $0x0C7F, 12(%rsp)    // round toward zero, 24-bit precision
  fldcw 12(%rsp)
  callq F(recomp_fiber_switch)
  xorl %eax, %eax
  movl $0x01, %ecx
  movq $0xA1190001, %rdx
  cmpq %rdx, %rbx
  cmovneq %rcx, %rax
  movq $0xA1190002, %rdx
  cmpq %rdx, %rbp
  movl $0x02, %ecx
  leaq (%rax,%rcx), %rdx
  cmovneq %rdx, %rax
  movq $0xA1190003, %rdx
  cmpq %rdx, %r12
  movl $0x04, %ecx
  leaq (%rax,%rcx), %rdx
  cmovneq %rdx, %rax
  movq $0xA1190004, %rdx
  cmpq %rdx, %r13
  movl $0x08, %ecx
  leaq (%rax,%rcx), %rdx
  cmovneq %rdx, %rax
  movq $0xA1190005, %rdx
  cmpq %rdx, %r14
  movl $0x10, %ecx
  leaq (%rax,%rcx), %rdx
  cmovneq %rdx, %rax
  movq $0xA1190006, %rdx
  cmpq %rdx, %r15
  movl $0x20, %ecx
  leaq (%rax,%rcx), %rdx
  cmovneq %rdx, %rax
  stmxcsr 8(%rsp)
  cmpl $0x7F80, 8(%rsp)
  movl $0x40, %ecx
  leaq (%rax,%rcx), %rdx
  cmovneq %rdx, %rax
  fnstcw 12(%rsp)
  cmpw $0x0C7F, 12(%rsp)
  movl $0x80, %ecx
  leaq (%rax,%rcx), %rdx
  cmovneq %rdx, %rax
  ldmxcsr (%rsp)
  fldcw 4(%rsp)
  addq $24, %rsp
  popq %r15
  popq %r14
  popq %r13
  popq %r12
  popq %rbx
  popq %rbp
  ret

  .globl F(recomp_test_clobber_switch)
  .p2align 4
F(recomp_test_clobber_switch):
  pushq %rbp
  pushq %rbx
  pushq %r12
  pushq %r13
  pushq %r14
  pushq %r15
  subq $24, %rsp
  stmxcsr (%rsp)
  fnstcw 4(%rsp)
  movq $0xBAD00001, %rbx
  movq $0xBAD00002, %rbp
  movq $0xBAD00003, %r12
  movq $0xBAD00004, %r13
  movq $0xBAD00005, %r14
  movq $0xBAD00006, %r15
  movl $0x3F80, 8(%rsp)     // round down
  ldmxcsr 8(%rsp)
  movw $0x047F, 12(%rsp)    // round down
  fldcw 12(%rsp)
  callq F(recomp_fiber_switch)
  ldmxcsr (%rsp)
  fldcw 4(%rsp)
  addq $24, %rsp
  popq %r15
  popq %r14
  popq %r13
  popq %r12
  popq %rbx
  popq %rbp
  ret

#if !defined(__APPLE__)
  .section .note.GNU-stack, "", @progbits
#endif

#else
#error "no register check for this host architecture"
#endif
