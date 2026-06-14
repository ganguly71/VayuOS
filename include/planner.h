#pragma once
#include <stdbool.h>

typedef struct {
    int x[512];
    int y[512];
    int length;
} path_t;

void dstar_init(int sx, int sy, int gx, int gy);
void dstar_replan(void);
bool planner_get_path(path_t *out);
