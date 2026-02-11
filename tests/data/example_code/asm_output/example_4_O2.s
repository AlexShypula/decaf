	.file	"example_4.c"
	.text
	.p2align 4
	.globl	bubble_sort
	.type	bubble_sort, @function
bubble_sort:
	pushq	%r13
	pushq	%r12
	leal	-1(%rsi), %r12d
	pushq	%rbp
	pushq	%rbx
	subq	$8, %rsp
	movl	$0, swap_count(%rip)
	movl	$0, comparison_count(%rip)
	testl	%r12d, %r12d
	jle	.L1
	movq	%rdi, %r13
	.p2align 4,,10
	.p2align 3
.L5:
	call	should_abort@PLT
	movl	%eax, %ebp
	testl	%eax, %eax
	jne	.L1
	movq	%r13, %rbx
	jmp	.L4
	.p2align 4,,10
	.p2align 3
.L6:
	addq	$4, %rbx
	cmpl	%r12d, %ebp
	je	.L14
.L4:
	movl	(%rbx), %edi
	movl	4(%rbx), %esi
	call	log_comparison@PLT
	addl	$1, comparison_count(%rip)
	movl	(%rbx), %eax
	movl	%ebp, %edi
	movl	4(%rbx), %edx
	addl	$1, %ebp
	cmpl	%edx, %eax
	jle	.L6
	movl	%edx, (%rbx)
	movl	%ebp, %esi
	addq	$4, %rbx
	movl	%eax, (%rbx)
	addl	$1, swap_count(%rip)
	call	notify_swap@PLT
	cmpl	%r12d, %ebp
	jne	.L4
.L14:
	subl	$1, %r12d
	jne	.L5
.L1:
	addq	$8, %rsp
	popq	%rbx
	popq	%rbp
	popq	%r12
	popq	%r13
	ret
	.size	bubble_sort, .-bubble_sort
	.ident	"GCC: (Ubuntu 11.4.0-1ubuntu1~22.04) 11.4.0"
	.section	.note.GNU-stack,"",@progbits
