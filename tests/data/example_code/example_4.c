#include <string.h>

// External globals (unlinked)
extern int swap_count;
extern int comparison_count;
extern int sort_direction;

// External functions (unlinked)
extern void notify_swap(int index1, int index2);
extern int should_abort(void);
extern void log_comparison(int val1, int val2);

void bubble_sort(int* arr, int n) {
    swap_count = 0;
    comparison_count = 0;
    
    for (int i = 0; i < n - 1; i++) {
        if (should_abort()) {
            break;
        }
        
        for (int j = 0; j < n - i - 1; j++) {
            log_comparison(arr[j], arr[j + 1]);
            comparison_count++;
            
            if (arr[j] > arr[j + 1]) {
                int temp = arr[j];
                arr[j] = arr[j + 1];
                arr[j + 1] = temp;
                swap_count++;
                notify_swap(j, j + 1);
            }
        }
    }
}

