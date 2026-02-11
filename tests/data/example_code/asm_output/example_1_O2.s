	.file	"example_1.c"
	.text
	.section	.rodata.str1.1,"aMS",@progbits,1
.LC0:
	.string	"fib"
	.text
	.p2align 4
	.globl	fib
	.type	fib, @function
fib:
	pushq	%r12
	pushq	%rbp
	pushq	%rbx
	movl	%edi, %ebx
	leaq	.LC0(%rip), %rdi
	call	log_function_call@PLT
	addl	$1, global_counter(%rip)
	cmpl	$1, %ebx
	jle	.L6
	call	get_config_value@PLT
	leal	-1(%rbx), %edi
	movl	%eax, %r12d
	call	fib
	leal	-2(%rbx), %edi
	movl	%eax, %ebp
	call	fib
	addl	%eax, %ebp
	movl	%ebp, %edi
	call	update_stats@PLT
	leal	(%r12,%rbp), %eax
	popq	%rbx
	popq	%rbp
	popq	%r12
	ret
	.p2align 4,,10
	.p2align 3
.L6:
	pxor	%xmm0, %xmm0
	cvtsi2sdl	%ebx, %xmm0
	mulsd	global_scale(%rip), %xmm0
	popq	%rbx
	popq	%rbp
	popq	%r12
	cvttsd2sil	%xmm0, %eax
	ret
	.size	fib, .-fib
	.ident	"GCC: (Ubuntu 11.4.0-1ubuntu1~22.04) 11.4.0"
	.section	.note.GNU-stack,"",@progbits
