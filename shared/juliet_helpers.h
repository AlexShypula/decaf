/*
 * shared/juliet_helpers.h
 *
 * Fallback stubs for Juliet's std_testcase.h helpers.
 * For _reference, prefer -DJULIET_SUPPORT_DIR pointing at the real
 * testcasesupport/ directory instead of this file.
 * Use this (--juliet-helpers) for decompiled conditions only if the
 * decompiled code retained #include "std_testcase.h".
 */
#ifndef DECOMPEVAL_JULIET_HELPERS_H
#define DECOMPEVAL_JULIET_HELPERS_H

#include <stdio.h>
#include <stdlib.h>
#include <wchar.h>

static inline int  globalReturnsTrue(void)         { return 1; }
static inline int  globalReturnsFalse(void)        { return 0; }
static inline int  globalReturnsTrueOrFalse(void)  { return rand() % 2; }

static inline void printLine(const char *line)     { puts(line ? line : ""); }
static inline void printWLine(const wchar_t *line) { if (line) wprintf(L"%ls\n", line); else wprintf(L"\n"); }
static inline void printIntLine(int i)             { printf("%d\n", i); }
static inline void printShortLine(short s)         { printf("%hd\n", s); }
static inline void printLongLine(long l)           { printf("%ld\n", l); }
static inline void printFloatLine(float f)         { printf("%f\n", f); }
static inline void printDoubleLine(double d)       { printf("%f\n", d); }
static inline void printUnsignedLine(unsigned u)   { printf("%u\n", u); }
static inline void printHexCharLine(char c)        { printf("%02x\n", (unsigned)(unsigned char)c); }
static inline void printLongLongLine(long long ll) { printf("%lld\n", ll); }

#ifndef GLOBAL_CONST_TRUE
# define GLOBAL_CONST_TRUE  1
#endif
#ifndef GLOBAL_CONST_FALSE
# define GLOBAL_CONST_FALSE 0
#endif
#ifndef GLOBAL_CONST_FIVE
# define GLOBAL_CONST_FIVE  5
#endif

#endif /* DECOMPEVAL_JULIET_HELPERS_H */
