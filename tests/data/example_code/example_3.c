#include <string.h>
#include <stdlib.h>

// External globals (unlinked)
extern int debug_mode;
extern char* default_charset;
extern long search_limit;

// External functions (unlinked)
extern void debug_print(const char* msg);
extern int is_valid_char(char c);
extern void record_match(int position);

int count_chars(const char* str, char target) {
    if (debug_mode) {
        debug_print("Starting count_chars");
    }
    
    int count = 0;
    int len = strlen(str);
    
    for (int i = 0; i < len && i < search_limit; i++) {
        if (str[i] == target && is_valid_char(str[i])) {
            count++;
            record_match(i);
        }
    }
    
    return count;
}

