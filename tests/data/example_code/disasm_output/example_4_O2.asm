
obj_output/example_4_O2.o:     file format elf64-x86-64


Disassembly of section .text:

0000000000000000 <bubble_sort>:
   0:	41 55                	push   %r13
   2:	41 54                	push   %r12
   4:	44 8d 66 ff          	lea    -0x1(%rsi),%r12d
   8:	55                   	push   %rbp
   9:	53                   	push   %rbx
   a:	48 83 ec 08          	sub    $0x8,%rsp
   e:	c7 05 00 00 00 00 00 	movl   $0x0,0x0(%rip)        # 18 <bubble_sort+0x18>
  15:	00 00 00 
  18:	c7 05 00 00 00 00 00 	movl   $0x0,0x0(%rip)        # 22 <bubble_sort+0x22>
  1f:	00 00 00 
  22:	45 85 e4             	test   %r12d,%r12d
  25:	7e 62                	jle    89 <bubble_sort+0x89>
  27:	49 89 fd             	mov    %rdi,%r13
  2a:	66 0f 1f 44 00 00    	nopw   0x0(%rax,%rax,1)
  30:	e8 00 00 00 00       	call   35 <bubble_sort+0x35>
  35:	89 c5                	mov    %eax,%ebp
  37:	85 c0                	test   %eax,%eax
  39:	75 4e                	jne    89 <bubble_sort+0x89>
  3b:	4c 89 eb             	mov    %r13,%rbx
  3e:	eb 09                	jmp    49 <bubble_sort+0x49>
  40:	48 83 c3 04          	add    $0x4,%rbx
  44:	44 39 e5             	cmp    %r12d,%ebp
  47:	74 3a                	je     83 <bubble_sort+0x83>
  49:	8b 3b                	mov    (%rbx),%edi
  4b:	8b 73 04             	mov    0x4(%rbx),%esi
  4e:	e8 00 00 00 00       	call   53 <bubble_sort+0x53>
  53:	83 05 00 00 00 00 01 	addl   $0x1,0x0(%rip)        # 5a <bubble_sort+0x5a>
  5a:	8b 03                	mov    (%rbx),%eax
  5c:	89 ef                	mov    %ebp,%edi
  5e:	8b 53 04             	mov    0x4(%rbx),%edx
  61:	83 c5 01             	add    $0x1,%ebp
  64:	39 d0                	cmp    %edx,%eax
  66:	7e d8                	jle    40 <bubble_sort+0x40>
  68:	89 13                	mov    %edx,(%rbx)
  6a:	89 ee                	mov    %ebp,%esi
  6c:	48 83 c3 04          	add    $0x4,%rbx
  70:	89 03                	mov    %eax,(%rbx)
  72:	83 05 00 00 00 00 01 	addl   $0x1,0x0(%rip)        # 79 <bubble_sort+0x79>
  79:	e8 00 00 00 00       	call   7e <bubble_sort+0x7e>
  7e:	44 39 e5             	cmp    %r12d,%ebp
  81:	75 c6                	jne    49 <bubble_sort+0x49>
  83:	41 83 ec 01          	sub    $0x1,%r12d
  87:	75 a7                	jne    30 <bubble_sort+0x30>
  89:	48 83 c4 08          	add    $0x8,%rsp
  8d:	5b                   	pop    %rbx
  8e:	5d                   	pop    %rbp
  8f:	41 5c                	pop    %r12
  91:	41 5d                	pop    %r13
  93:	c3                   	ret    
