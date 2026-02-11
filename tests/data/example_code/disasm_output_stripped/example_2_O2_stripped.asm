
obj_output_stripped/example_2_O2_stripped.o:     file format elf64-x86-64


Disassembly of section .text:

0000000000000000 <.text>:
   0:	41 54                	push   %r12
   2:	41 bc 01 00 00 00    	mov    $0x1,%r12d
   8:	55                   	push   %rbp
   9:	89 fd                	mov    %edi,%ebp
   b:	53                   	push   %rbx
   c:	bb 02 00 00 00       	mov    $0x2,%ebx
  11:	e8 00 00 00 00       	call   0x16
  16:	89 05 00 00 00 00    	mov    %eax,0x0(%rip)        # 0x1c
  1c:	83 fd 01             	cmp    $0x1,%ebp
  1f:	7e 2d                	jle    0x4e
  21:	0f 1f 80 00 00 00 00 	nopl   0x0(%rax)
  28:	39 1d 00 00 00 00    	cmp    %ebx,0x0(%rip)        # 0x2e
  2e:	7e 14                	jle    0x44
  30:	89 df                	mov    %ebx,%edi
  32:	44 0f af e3          	imul   %ebx,%r12d
  36:	89 ee                	mov    %ebp,%esi
  38:	83 c3 01             	add    $0x1,%ebx
  3b:	e8 00 00 00 00       	call   0x40
  40:	39 dd                	cmp    %ebx,%ebp
  42:	7d e4                	jge    0x28
  44:	44 89 e6             	mov    %r12d,%esi
  47:	89 ef                	mov    %ebp,%edi
  49:	e8 00 00 00 00       	call   0x4e
  4e:	44 89 e0             	mov    %r12d,%eax
  51:	5b                   	pop    %rbx
  52:	5d                   	pop    %rbp
  53:	41 5c                	pop    %r12
  55:	c3                   	ret    
