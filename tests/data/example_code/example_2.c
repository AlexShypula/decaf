#include <stdlib.h>

// External globals (unlinked)
extern int max_iterations;
extern int error_code;

// External functions (unlinked)
extern void report_progress(int current, int total);
extern int validate_input(int value);
extern void cache_result(int key, int value);

int factorial(int n) {
    error_code = validate_input(n);
    
    if (n <= 1) {
        return 1;
    }
    
    int result = 1;
    for (int i = 2; i <= n && i < max_iterations; i++) {
        result = result * i;
        report_progress(i, n);
    }
    
    cache_result(n, result);
    return result;
}
