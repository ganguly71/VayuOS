#include "scheduler.h"
#include <unistd.h>

#define MAX_TASKS 16

static task_t *tasks[MAX_TASKS];
static int task_count = 0;

void scheduler_add(task_t *t) {
    tasks[task_count++] = t;
}

void scheduler_run(void) {
    while (1) {
        for (int i = 0; i < task_count; i++) {
            tasks[i]->fn();
            usleep(tasks[i]->period_ms * 1000);
        }
    }
}
