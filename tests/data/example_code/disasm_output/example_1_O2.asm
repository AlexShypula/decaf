
obj_output/example_1_O2.o:     file format elf64-x86-64


Disassembly of section .text:

0000000000000000 <fib>:
   0:	41 54                	push   %r12
   2:	55                   	push   %rbp
   3:	53                   	push   %rbx
   4:	89 fb                	mov    %edi,%ebx
   6:	48 8d 3d 00 00 00 00 	lea    0x0(%rip),%rdi        # d <fib+0xd>
   d:	e8 00 00 00 00       	call   12 <fib+0x12>
  12:	83 05 00 00 00 00 01 	addl   $0x1,0x0(%rip)        # 19 <fib+0x19>
  19:	83 fb 01             	cmp    $0x1,%ebx
  1c:	7e 32                	jle    50 <fib+0x50>
  1e:	e8 00 00 00 00       	call   23 <fib+0x23>
  23:	8d 7b ff             	lea    -0x1(%rbx),%edi
  26:	41 89 c4             	mov    %eax,%r12d
  29:	e8 00 00 00 00       	call   2e <fib+0x2e>
  2e:	8d 7b fe             	lea    -0x2(%rbx),%edi
  31:	89 c5                	mov    %eax,%ebp
  33:	e8 00 00 00 00       	call   38 <fib+0x38>
  38:	01 c5                	add    %eax,%ebp
  3a:	89 ef                	mov    %ebp,%edi
  3c:	e8 00 00 00 00       	call   41 <fib+0x41>
  41:	41 8d 04 2c          	lea    (%r12,%rbp,1),%eax
  45:	5b                   	pop    %rbx
  46:	5d                   	pop    %rbp
  47:	41 5c                	pop    %r12
  49:	c3                   	ret    
  4a:	66 0f 1f 44 00 00    	nopw   0x0(%rax,%rax,1)
  50:	66 0f ef c0          	pxor   %xmm0,%xmm0
  54:	f2 0f 2a c3          	cvtsi2sd %ebx,%xmm0
  58:	f2 0f 59 05 00 00 00 	mulsd  0x0(%rip),%xmm0        # 60 <fib+0x60>
  5f:	00 
  60:	5b                   	pop    %rbx
  61:	5d                   	pop    %rbp
  62:	41 5c                	pop    %r12
  64:	f2 0f 2c c0          	cvttsd2si %xmm0,%eax
  68:	c3                   	ret    
