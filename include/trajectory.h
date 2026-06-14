#pragma once

typedef struct {
    float x;
    float y;
    float v;
} traj_point_t;

void generate_trajectory(traj_point_t *traj, int n);
