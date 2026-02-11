	.file	"example_3.c"
	.text
	.section	.rodata.str1.1,"aMS",@progbits,1
.LC0:
	.string	"Starting count_chars"
	.text
	.p2align 4
	.globl	count_chars
	.type	count_chars, @function
count_chars:
	pushq	%r15
	pushq	%r14
	pushq	%r13
	pushq	%r12
	movl	%esi, %r12d
	pushq	%rbp
	movq	%rdi, %rbp
	pushq	%rbx
	subq	$24, %rsp
	movl	debug_mode(%rip), %eax
	testl	%eax, %eax
	jne	.L13
.L2:
	movq	%rbp, %rdi
	call	strlen@PLT
	testl	%eax, %eax
	jle	.L7
	movl	$0, 12(%rsp)
	leal	-1(%rax), %r13d
	xorl	%ebx, %ebx
	movsbl	%r12b, %r14d
	jmp	.L4
	.p2align 4,,10
	.p2align 3
.L5:
	leaq	1(%rbx), %rax
	cmpq	%r13, %rbx
	je	.L1
.L14:
	movq	%rax, %rbx
.L4:
	cmpq	search_limit(%rip), %rbx
	movl	%ebx, %r15d
	jge	.L1
	cmpb	%r12b, 0(%rbp,%rbx)
	jne	.L5
	movl	%r14d, %edi
	call	is_valid_char@PLT
	testl	%eax, %eax
	je	.L5
	movl	%r15d, %edi
	addl	$1, 12(%rsp)
	call	record_match@PLT
	leaq	1(%rbx), %rax
	cmpq	%r13, %rbx
	jne	.L14
.L1:
	movl	12(%rsp), %eax
	addq	$24, %rsp
	popq	%rbx
	popq	%rbp
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	ret
	.p2align 4,,10
	.p2align 3
.L13:
	leaq	.LC0(%rip), %rdi
	call	debug_print@PLT
	jmp	.L2
.L7:
	movl	$0, 12(%rsp)
	jmp	.L1
	.size	count_chars, .-count_chars
	.ident	"GCC: (Ubuntu 11.4.0-1ubuntu1~22.04) 11.4.0"
	.section	.note.GNU-stack,"",@progbits
