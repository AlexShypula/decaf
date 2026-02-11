
obj_output/example_3_O2.o:     file format elf64-x86-64


Disassembly of section .text:

0000000000000000 <count_chars>:
   0:	41 57                	push   %r15
   2:	41 56                	push   %r14
   4:	41 55                	push   %r13
   6:	41 54                	push   %r12
   8:	41 89 f4             	mov    %esi,%r12d
   b:	55                   	push   %rbp
   c:	48 89 fd             	mov    %rdi,%rbp
   f:	53                   	push   %rbx
  10:	48 83 ec 18          	sub    $0x18,%rsp
  14:	8b 05 00 00 00 00    	mov    0x0(%rip),%eax        # 1a <count_chars+0x1a>
  1a:	85 c0                	test   %eax,%eax
  1c:	75 7a                	jne    98 <count_chars+0x98>
  1e:	48 89 ef             	mov    %rbp,%rdi
  21:	e8 00 00 00 00       	call   26 <count_chars+0x26>
  26:	85 c0                	test   %eax,%eax
  28:	7e 7f                	jle    a9 <count_chars+0xa9>
  2a:	c7 44 24 0c 00 00 00 	movl   $0x0,0xc(%rsp)
  31:	00 
  32:	44 8d 68 ff          	lea    -0x1(%rax),%r13d
  36:	31 db                	xor    %ebx,%ebx
  38:	45 0f be f4          	movsbl %r12b,%r14d
  3c:	eb 0e                	jmp    4c <count_chars+0x4c>
  3e:	66 90                	xchg   %ax,%ax
  40:	48 8d 43 01          	lea    0x1(%rbx),%rax
  44:	4c 39 eb             	cmp    %r13,%rbx
  47:	74 38                	je     81 <count_chars+0x81>
  49:	48 89 c3             	mov    %rax,%rbx
  4c:	48 3b 1d 00 00 00 00 	cmp    0x0(%rip),%rbx        # 53 <count_chars+0x53>
  53:	41 89 df             	mov    %ebx,%r15d
  56:	7d 29                	jge    81 <count_chars+0x81>
  58:	44 38 64 1d 00       	cmp    %r12b,0x0(%rbp,%rbx,1)
  5d:	75 e1                	jne    40 <count_chars+0x40>
  5f:	44 89 f7             	mov    %r14d,%edi
  62:	e8 00 00 00 00       	call   67 <count_chars+0x67>
  67:	85 c0                	test   %eax,%eax
  69:	74 d5                	je     40 <count_chars+0x40>
  6b:	44 89 ff             	mov    %r15d,%edi
  6e:	83 44 24 0c 01       	addl   $0x1,0xc(%rsp)
  73:	e8 00 00 00 00       	call   78 <count_chars+0x78>
  78:	48 8d 43 01          	lea    0x1(%rbx),%rax
  7c:	4c 39 eb             	cmp    %r13,%rbx
  7f:	75 c8                	jne    49 <count_chars+0x49>
  81:	8b 44 24 0c          	mov    0xc(%rsp),%eax
  85:	48 83 c4 18          	add    $0x18,%rsp
  89:	5b                   	pop    %rbx
  8a:	5d                   	pop    %rbp
  8b:	41 5c                	pop    %r12
  8d:	41 5d                	pop    %r13
  8f:	41 5e                	pop    %r14
  91:	41 5f                	pop    %r15
  93:	c3                   	ret    
  94:	0f 1f 40 00          	nopl   0x0(%rax)
  98:	48 8d 3d 00 00 00 00 	lea    0x0(%rip),%rdi        # 9f <count_chars+0x9f>
  9f:	e8 00 00 00 00       	call   a4 <count_chars+0xa4>
  a4:	e9 75 ff ff ff       	jmp    1e <count_chars+0x1e>
  a9:	c7 44 24 0c 00 00 00 	movl   $0x0,0xc(%rsp)
  b0:	00 
  b1:	eb ce                	jmp    81 <count_chars+0x81>
