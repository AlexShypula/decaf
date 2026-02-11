
obj_output/example_4_O0.o:     file format elf64-x86-64


Disassembly of section .text:

0000000000000000 <bubble_sort>:
   0:	55                   	push   %rbp
   1:	48 89 e5             	mov    %rsp,%rbp
   4:	48 83 ec 20          	sub    $0x20,%rsp
   8:	48 89 7d e8          	mov    %rdi,-0x18(%rbp)
   c:	89 75 e4             	mov    %esi,-0x1c(%rbp)
   f:	c7 05 00 00 00 00 00 	movl   $0x0,0x0(%rip)        # 19 <bubble_sort+0x19>
  16:	00 00 00 
  19:	c7 05 00 00 00 00 00 	movl   $0x0,0x0(%rip)        # 23 <bubble_sort+0x23>
  20:	00 00 00 
  23:	c7 45 f4 00 00 00 00 	movl   $0x0,-0xc(%rbp)
  2a:	e9 3b 01 00 00       	jmp    16a <bubble_sort+0x16a>
  2f:	e8 00 00 00 00       	call   34 <bubble_sort+0x34>
  34:	85 c0                	test   %eax,%eax
  36:	0f 85 3f 01 00 00    	jne    17b <bubble_sort+0x17b>
  3c:	c7 45 f8 00 00 00 00 	movl   $0x0,-0x8(%rbp)
  43:	e9 0c 01 00 00       	jmp    154 <bubble_sort+0x154>
  48:	8b 45 f8             	mov    -0x8(%rbp),%eax
  4b:	48 98                	cltq   
  4d:	48 83 c0 01          	add    $0x1,%rax
  51:	48 8d 14 85 00 00 00 	lea    0x0(,%rax,4),%rdx
  58:	00 
  59:	48 8b 45 e8          	mov    -0x18(%rbp),%rax
  5d:	48 01 d0             	add    %rdx,%rax
  60:	8b 10                	mov    (%rax),%edx
  62:	8b 45 f8             	mov    -0x8(%rbp),%eax
  65:	48 98                	cltq   
  67:	48 8d 0c 85 00 00 00 	lea    0x0(,%rax,4),%rcx
  6e:	00 
  6f:	48 8b 45 e8          	mov    -0x18(%rbp),%rax
  73:	48 01 c8             	add    %rcx,%rax
  76:	8b 00                	mov    (%rax),%eax
  78:	89 d6                	mov    %edx,%esi
  7a:	89 c7                	mov    %eax,%edi
  7c:	e8 00 00 00 00       	call   81 <bubble_sort+0x81>
  81:	8b 05 00 00 00 00    	mov    0x0(%rip),%eax        # 87 <bubble_sort+0x87>
  87:	83 c0 01             	add    $0x1,%eax
  8a:	89 05 00 00 00 00    	mov    %eax,0x0(%rip)        # 90 <bubble_sort+0x90>
  90:	8b 45 f8             	mov    -0x8(%rbp),%eax
  93:	48 98                	cltq   
  95:	48 8d 14 85 00 00 00 	lea    0x0(,%rax,4),%rdx
  9c:	00 
  9d:	48 8b 45 e8          	mov    -0x18(%rbp),%rax
  a1:	48 01 d0             	add    %rdx,%rax
  a4:	8b 10                	mov    (%rax),%edx
  a6:	8b 45 f8             	mov    -0x8(%rbp),%eax
  a9:	48 98                	cltq   
  ab:	48 83 c0 01          	add    $0x1,%rax
  af:	48 8d 0c 85 00 00 00 	lea    0x0(,%rax,4),%rcx
  b6:	00 
  b7:	48 8b 45 e8          	mov    -0x18(%rbp),%rax
  bb:	48 01 c8             	add    %rcx,%rax
  be:	8b 00                	mov    (%rax),%eax
  c0:	39 c2                	cmp    %eax,%edx
  c2:	0f 8e 88 00 00 00    	jle    150 <bubble_sort+0x150>
  c8:	8b 45 f8             	mov    -0x8(%rbp),%eax
  cb:	48 98                	cltq   
  cd:	48 8d 14 85 00 00 00 	lea    0x0(,%rax,4),%rdx
  d4:	00 
  d5:	48 8b 45 e8          	mov    -0x18(%rbp),%rax
  d9:	48 01 d0             	add    %rdx,%rax
  dc:	8b 00                	mov    (%rax),%eax
  de:	89 45 fc             	mov    %eax,-0x4(%rbp)
  e1:	8b 45 f8             	mov    -0x8(%rbp),%eax
  e4:	48 98                	cltq   
  e6:	48 83 c0 01          	add    $0x1,%rax
  ea:	48 8d 14 85 00 00 00 	lea    0x0(,%rax,4),%rdx
  f1:	00 
  f2:	48 8b 45 e8          	mov    -0x18(%rbp),%rax
  f6:	48 01 d0             	add    %rdx,%rax
  f9:	8b 55 f8             	mov    -0x8(%rbp),%edx
  fc:	48 63 d2             	movslq %edx,%rdx
  ff:	48 8d 0c 95 00 00 00 	lea    0x0(,%rdx,4),%rcx
 106:	00 
 107:	48 8b 55 e8          	mov    -0x18(%rbp),%rdx
 10b:	48 01 ca             	add    %rcx,%rdx
 10e:	8b 00                	mov    (%rax),%eax
 110:	89 02                	mov    %eax,(%rdx)
 112:	8b 45 f8             	mov    -0x8(%rbp),%eax
 115:	48 98                	cltq   
 117:	48 83 c0 01          	add    $0x1,%rax
 11b:	48 8d 14 85 00 00 00 	lea    0x0(,%rax,4),%rdx
 122:	00 
 123:	48 8b 45 e8          	mov    -0x18(%rbp),%rax
 127:	48 01 c2             	add    %rax,%rdx
 12a:	8b 45 fc             	mov    -0x4(%rbp),%eax
 12d:	89 02                	mov    %eax,(%rdx)
 12f:	8b 05 00 00 00 00    	mov    0x0(%rip),%eax        # 135 <bubble_sort+0x135>
 135:	83 c0 01             	add    $0x1,%eax
 138:	89 05 00 00 00 00    	mov    %eax,0x0(%rip)        # 13e <bubble_sort+0x13e>
 13e:	8b 45 f8             	mov    -0x8(%rbp),%eax
 141:	8d 50 01             	lea    0x1(%rax),%edx
 144:	8b 45 f8             	mov    -0x8(%rbp),%eax
 147:	89 d6                	mov    %edx,%esi
 149:	89 c7                	mov    %eax,%edi
 14b:	e8 00 00 00 00       	call   150 <bubble_sort+0x150>
 150:	83 45 f8 01          	addl   $0x1,-0x8(%rbp)
 154:	8b 45 e4             	mov    -0x1c(%rbp),%eax
 157:	2b 45 f4             	sub    -0xc(%rbp),%eax
 15a:	83 e8 01             	sub    $0x1,%eax
 15d:	39 45 f8             	cmp    %eax,-0x8(%rbp)
 160:	0f 8c e2 fe ff ff    	jl     48 <bubble_sort+0x48>
 166:	83 45 f4 01          	addl   $0x1,-0xc(%rbp)
 16a:	8b 45 e4             	mov    -0x1c(%rbp),%eax
 16d:	83 e8 01             	sub    $0x1,%eax
 170:	39 45 f4             	cmp    %eax,-0xc(%rbp)
 173:	0f 8c b6 fe ff ff    	jl     2f <bubble_sort+0x2f>
 179:	eb 01                	jmp    17c <bubble_sort+0x17c>
 17b:	90                   	nop
 17c:	90                   	nop
 17d:	c9                   	leave  
 17e:	c3                   	ret    
