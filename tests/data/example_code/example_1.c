// External globals (unlinked)
extern int global_counter;
extern double global_scale;
extern char* global_buffer;

// External functions (unlinked)
extern void log_function_call(const char* name);
extern int get_config_value(void);
extern void update_stats(int value);

int fib(int n) {
    log_function_call("fib");
    global_counter++;
    
    if (n <= 1) {
        return n * global_scale;
    }
    
    int config = get_config_value();
    int result = fib(n - 1) + fib(n - 2);
    update_stats(result);
    
    return result + config;
}