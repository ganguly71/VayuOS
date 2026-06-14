#pragma once

typedef void (*task_fn)(void);

typedef struct {
    task_fn fn;
    int priority;
    int period_ms;
} task_t;
