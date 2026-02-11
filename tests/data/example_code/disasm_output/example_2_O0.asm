
obj_output/example_2_O0.o:     file format elf64-x86-64


Disassembly of section .text:

0000000000000000 <factorial>:
   0:	55                   	push   %rbp
   1:	48 89 e5             	mov    %rsp,%rbp
   4:	48 83 ec 20          	sub    $0x20,%rsp
   8:	89 7d ec             	mov    %edi,-0x14(%rbp)
   b:	8b 45 ec             	mov    -0x14(%rbp),%eax
   e:	89 c7                	mov    %eax,%edi
  10:	e8 00 00 00 00       	call   15 <factorial+0x15>
  15:	89 05 00 00 00 00    	mov    %eax,0x0(%rip)        # 1b <factorial+0x1b>
  1b:	83 7d ec 01          	cmpl   $0x1,-0x14(%rbp)
  1f:	7f 07                	jg     28 <factorial+0x28>
  21:	b8 01 00 00 00       	mov    $0x1,%eax
  26:	eb 52                	jmp    7a <factorial+0x7a>
  28:	c7 45 f8 01 00 00 00 	movl   $0x1,-0x8(%rbp)
  2f:	c7 45 fc 02 00 00 00 	movl   $0x2,-0x4(%rbp)
  36:	eb 1d                	jmp    55 <factorial+0x55>
  38:	8b 45 f8             	mov    -0x8(%rbp),%eax
  3b:	0f af 45 fc          	imul   -0x4(%rbp),%eax
  3f:	89 45 f8             	mov    %eax,-0x8(%rbp)
  42:	8b 55 ec             	mov    -0x14(%rbp),%edx
  45:	8b 45 fc             	mov    -0x4(%rbp),%eax
  48:	89 d6                	mov    %edx,%esi
  4a:	89 c7                	mov    %eax,%edi
  4c:	e8 00 00 00 00       	call   51 <factorial+0x51>
  51:	83 45 fc 01          	addl   $0x1,-0x4(%rbp)
  55:	8b 45 fc             	mov    -0x4(%rbp),%eax
  58:	3b 45 ec             	cmp    -0x14(%rbp),%eax
  5b:	7f 0b                	jg     68 <factorial+0x68>
  5d:	8b 05 00 00 00 00    	mov    0x0(%rip),%eax        # 63 <factorial+0x63>
  63:	39 45 fc             	cmp    %eax,-0x4(%rbp)
  66:	7c d0                	jl     38 <factorial+0x38>
  68:	8b 55 f8             	mov    -0x8(%rbp),%edx
  6b:	8b 45 ec             	mov    -0x14(%rbp),%eax
  6e:	89 d6                	mov    %edx,%esi
  70:	89 c7                	mov    %eax,%edi
  72:	e8 00 00 00 00       	call   77 <factorial+0x77>
  77:	8b 45 f8             	mov    -0x8(%rbp),%eax
  7a:	c9                   	leave  
  7b:	c3                   	ret    
