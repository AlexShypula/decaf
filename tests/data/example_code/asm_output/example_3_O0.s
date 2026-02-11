	.file	"example_3.c"
	.text
	.section	.rodata
.LC0:
	.string	"Starting count_chars"
	.text
	.globl	count_chars
	.type	count_chars, @function
count_chars:
	pushq	%rbp
	movq	%rsp, %rbp
	subq	$32, %rsp
	movq	%rdi, -24(%rbp)
	movl	%esi, %eax
	movb	%al, -28(%rbp)
	movl	debug_mode(%rip), %eax
	testl	%eax, %eax
	je	.L2
	leaq	.LC0(%rip), %rax
	movq	%rax, %rdi
	call	debug_print@PLT
.L2:
	movl	$0, -12(%rbp)
	movq	-24(%rbp), %rax
	movq	%rax, %rdi
	call	strlen@PLT
	movl	%eax, -4(%rbp)
	movl	$0, -8(%rbp)
	jmp	.L3
.L6:
	movl	-8(%rbp), %eax
	movslq	%eax, %rdx
	movq	-24(%rbp), %rax
	addq	%rdx, %rax
	movzbl	(%rax), %eax
	cmpb	%al, -28(%rbp)
	jne	.L4
	movl	-8(%rbp), %eax
	movslq	%eax, %rdx
	movq	-24(%rbp), %rax
	addq	%rdx, %rax
	movzbl	(%rax), %eax
	movsbl	%al, %eax
	movl	%eax, %edi
	call	is_valid_char@PLT
	testl	%eax, %eax
	je	.L4
	addl	$1, -12(%rbp)
	movl	-8(%rbp), %eax
	movl	%eax, %edi
	call	record_match@PLT
.L4:
	addl	$1, -8(%rbp)
.L3:
	movl	-8(%rbp), %eax
	cmpl	-4(%rbp), %eax
	jge	.L5
	movl	-8(%rbp), %eax
	movslq	%eax, %rdx
	movq	search_limit(%rip), %rax
	cmpq	%rax, %rdx
	jl	.L6
.L5:
	movl	-12(%rbp), %eax
	leave
	ret
	.size	count_chars, .-count_chars
	.ident	"GCC: (Ubuntu 11.4.0-1ubuntu1~22.04) 11.4.0"
	.section	.note.GNU-stack,"",@progbits
