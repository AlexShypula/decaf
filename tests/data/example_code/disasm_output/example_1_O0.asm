
obj_output/example_1_O0.o:     file format elf64-x86-64


Disassembly of section .text:

0000000000000000 <fib>:
   0:	55                   	push   %rbp
   1:	48 89 e5             	mov    %rsp,%rbp
   4:	53                   	push   %rbx
   5:	48 83 ec 28          	sub    $0x28,%rsp
   9:	89 7d dc             	mov    %edi,-0x24(%rbp)
   c:	48 8d 05 00 00 00 00 	lea    0x0(%rip),%rax        # 13 <fib+0x13>
  13:	48 89 c7             	mov    %rax,%rdi
  16:	e8 00 00 00 00       	call   1b <fib+0x1b>
  1b:	8b 05 00 00 00 00    	mov    0x0(%rip),%eax        # 21 <fib+0x21>
  21:	83 c0 01             	add    $0x1,%eax
  24:	89 05 00 00 00 00    	mov    %eax,0x0(%rip)        # 2a <fib+0x2a>
  2a:	83 7d dc 01          	cmpl   $0x1,-0x24(%rbp)
  2e:	7f 1b                	jg     4b <fib+0x4b>
  30:	66 0f ef c9          	pxor   %xmm1,%xmm1
  34:	f2 0f 2a 4d dc       	cvtsi2sdl -0x24(%rbp),%xmm1
  39:	f2 0f 10 05 00 00 00 	movsd  0x0(%rip),%xmm0        # 41 <fib+0x41>
  40:	00 
  41:	f2 0f 59 c1          	mulsd  %xmm1,%xmm0
  45:	f2 0f 2c c0          	cvttsd2si %xmm0,%eax
  49:	eb 3b                	jmp    86 <fib+0x86>
  4b:	e8 00 00 00 00       	call   50 <fib+0x50>
  50:	89 45 e8             	mov    %eax,-0x18(%rbp)
  53:	8b 45 dc             	mov    -0x24(%rbp),%eax
  56:	83 e8 01             	sub    $0x1,%eax
  59:	89 c7                	mov    %eax,%edi
  5b:	e8 00 00 00 00       	call   60 <fib+0x60>
  60:	89 c3                	mov    %eax,%ebx
  62:	8b 45 dc             	mov    -0x24(%rbp),%eax
  65:	83 e8 02             	sub    $0x2,%eax
  68:	89 c7                	mov    %eax,%edi
  6a:	e8 00 00 00 00       	call   6f <fib+0x6f>
  6f:	01 d8                	add    %ebx,%eax
  71:	89 45 ec             	mov    %eax,-0x14(%rbp)
  74:	8b 45 ec             	mov    -0x14(%rbp),%eax
  77:	89 c7                	mov    %eax,%edi
  79:	e8 00 00 00 00       	call   7e <fib+0x7e>
  7e:	8b 55 ec             	mov    -0x14(%rbp),%edx
  81:	8b 45 e8             	mov    -0x18(%rbp),%eax
  84:	01 d0                	add    %edx,%eax
  86:	48 8b 5d f8          	mov    -0x8(%rbp),%rbx
  8a:	c9                   	leave  
  8b:	c3                   	ret    
