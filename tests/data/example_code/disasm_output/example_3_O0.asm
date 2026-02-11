
obj_output/example_3_O0.o:     file format elf64-x86-64


Disassembly of section .text:

0000000000000000 <count_chars>:
   0:	55                   	push   %rbp
   1:	48 89 e5             	mov    %rsp,%rbp
   4:	48 83 ec 20          	sub    $0x20,%rsp
   8:	48 89 7d e8          	mov    %rdi,-0x18(%rbp)
   c:	89 f0                	mov    %esi,%eax
   e:	88 45 e4             	mov    %al,-0x1c(%rbp)
  11:	8b 05 00 00 00 00    	mov    0x0(%rip),%eax        # 17 <count_chars+0x17>
  17:	85 c0                	test   %eax,%eax
  19:	74 0f                	je     2a <count_chars+0x2a>
  1b:	48 8d 05 00 00 00 00 	lea    0x0(%rip),%rax        # 22 <count_chars+0x22>
  22:	48 89 c7             	mov    %rax,%rdi
  25:	e8 00 00 00 00       	call   2a <count_chars+0x2a>
  2a:	c7 45 f4 00 00 00 00 	movl   $0x0,-0xc(%rbp)
  31:	48 8b 45 e8          	mov    -0x18(%rbp),%rax
  35:	48 89 c7             	mov    %rax,%rdi
  38:	e8 00 00 00 00       	call   3d <count_chars+0x3d>
  3d:	89 45 fc             	mov    %eax,-0x4(%rbp)
  40:	c7 45 f8 00 00 00 00 	movl   $0x0,-0x8(%rbp)
  47:	eb 45                	jmp    8e <count_chars+0x8e>
  49:	8b 45 f8             	mov    -0x8(%rbp),%eax
  4c:	48 63 d0             	movslq %eax,%rdx
  4f:	48 8b 45 e8          	mov    -0x18(%rbp),%rax
  53:	48 01 d0             	add    %rdx,%rax
  56:	0f b6 00             	movzbl (%rax),%eax
  59:	38 45 e4             	cmp    %al,-0x1c(%rbp)
  5c:	75 2c                	jne    8a <count_chars+0x8a>
  5e:	8b 45 f8             	mov    -0x8(%rbp),%eax
  61:	48 63 d0             	movslq %eax,%rdx
  64:	48 8b 45 e8          	mov    -0x18(%rbp),%rax
  68:	48 01 d0             	add    %rdx,%rax
  6b:	0f b6 00             	movzbl (%rax),%eax
  6e:	0f be c0             	movsbl %al,%eax
  71:	89 c7                	mov    %eax,%edi
  73:	e8 00 00 00 00       	call   78 <count_chars+0x78>
  78:	85 c0                	test   %eax,%eax
  7a:	74 0e                	je     8a <count_chars+0x8a>
  7c:	83 45 f4 01          	addl   $0x1,-0xc(%rbp)
  80:	8b 45 f8             	mov    -0x8(%rbp),%eax
  83:	89 c7                	mov    %eax,%edi
  85:	e8 00 00 00 00       	call   8a <count_chars+0x8a>
  8a:	83 45 f8 01          	addl   $0x1,-0x8(%rbp)
  8e:	8b 45 f8             	mov    -0x8(%rbp),%eax
  91:	3b 45 fc             	cmp    -0x4(%rbp),%eax
  94:	7d 12                	jge    a8 <count_chars+0xa8>
  96:	8b 45 f8             	mov    -0x8(%rbp),%eax
  99:	48 63 d0             	movslq %eax,%rdx
  9c:	48 8b 05 00 00 00 00 	mov    0x0(%rip),%rax        # a3 <count_chars+0xa3>
  a3:	48 39 c2             	cmp    %rax,%rdx
  a6:	7c a1                	jl     49 <count_chars+0x49>
  a8:	8b 45 f4             	mov    -0xc(%rbp),%eax
  ab:	c9                   	leave  
  ac:	c3                   	ret    
