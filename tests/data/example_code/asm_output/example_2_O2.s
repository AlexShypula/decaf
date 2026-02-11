	.file	"example_2.c"
	.text
	.p2align 4
	.globl	factorial
	.type	factorial, @function
factorial:
	pushq	%r12
	movl	$1, %r12d
	pushq	%rbp
	movl	%edi, %ebp
	pushq	%rbx
	movl	$2, %ebx
	call	validate_input@PLT
	movl	%eax, error_code(%rip)
	cmpl	$1, %ebp
	jle	.L1
	.p2align 4,,10
	.p2align 3
.L3:
	cmpl	%ebx, max_iterations(%rip)
	jle	.L4
	movl	%ebx, %edi
	imull	%ebx, %r12d
	movl	%ebp, %esi
	addl	$1, %ebx
	call	report_progress@PLT
	cmpl	%ebx, %ebp
	jge	.L3
.L4:
	movl	%r12d, %esi
	movl	%ebp, %edi
	call	cache_result@PLT
.L1:
	movl	%r12d, %eax
	popq	%rbx
	popq	%rbp
	popq	%r12
	ret
	.size	factorial, .-factorial
	.ident	"GCC: (Ubuntu 11.4.0-1ubuntu1~22.04) 11.4.0"
	.section	.note.GNU-stack,"",@progbits
