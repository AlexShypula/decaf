/*
 * shared/common_headers.h
 *
 * Opt-in catch-all header. Enable with `-DUSE_COMMON_HEADERS=ON` in cmake.
 * Provides declarations for every C/POSIX symbol that Juliet testcases
 * typically touch, so decompiled code with missing/inconsistent #include
 * lines still compiles. Use only when a condition has a high
 * compile-failure rate due to missing declarations.
 */
#ifndef DECOMPEVAL_COMMON_HEADERS_H
#define DECOMPEVAL_COMMON_HEADERS_H

/* ── C standard library ───────────────────────────────────────── */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>
#include <stdarg.h>
#include <stdbool.h>
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <time.h>
#include <assert.h>
#include <setjmp.h>
#include <signal.h>
#include <locale.h>
#include <wchar.h>
#include <wctype.h>

/* ── POSIX ────────────────────────────────────────────────────── */
#include <unistd.h>
#include <fcntl.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <netdb.h>
#include <pthread.h>
#include <dirent.h>
#include <pwd.h>
#include <grp.h>
#include <syslog.h>
#include <poll.h>
#include <dlfcn.h>

#endif /* DECOMPEVAL_COMMON_HEADERS_H */
