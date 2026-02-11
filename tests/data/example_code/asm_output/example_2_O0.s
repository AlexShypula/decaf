	.file	"example_2.c"
	.text
	.globl	factorial
	.type	factorial, @function
factorial:
	pushq	%rbp
	movq	%rsp, %rbp
	subq	$32, %rsp
	movl	%edi, -20(%rbp)
	movl	-20(%rbp), %eax
	movl	%eax, %edi
	call	validate_input@PLT
	movl	%eax, error_code(%rip)
	cmpl	$1, -20(%rbp)
	jg	.L2
	movl	$1, %eax
	jmp	.L3
.L2:
	movl	$1, -8(%rbp)
	movl	$2, -4(%rbp)
	jmp	.L4
.L6:
	movl	-8(%rbp), %eax
	imull	-4(%rbp), %eax
	movl	%eax, -8(%rbp)
	movl	-20(%rbp), %edx
	movl	-4(%rbp), %eax
	movl	%edx, %esi
	movl	%eax, %edi
	call	report_progress@PLT
	addl	$1, -4(%rbp)
.L4:
	movl	-4(%rbp), %eax
	cmpl	-20(%rbp), %eax
	jg	.L5
	movl	max_iterations(%rip), %eax
	cmpl	%eax, -4(%rbp)
	jl	.L6
.L5:
	movl	-8(%rbp), %edx
	movl	-20(%rbp), %eax
	movl	%edx, %esi
	movl	%eax, %edi
	call	cache_result@PLT
	movl	-8(%rbp), %eax
.L3:
	leave
	ret
	.size	factorial, .-factorial
	.ident	"GCC: (Ubuntu 11.4.0-1ubuntu1~22.04) 11.4.0"
	.section	.note.GNU-stack,"",@progbits
