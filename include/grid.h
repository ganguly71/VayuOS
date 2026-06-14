#pragma once
#include <stdint.h>

#define GRID_W 100
#define GRID_H 100

extern uint8_t grid[GRID_W][GRID_H];

void grid_set(int x, int y, uint8_t val);
uint8_t grid_get(int x, int y);
void inflate_obstacles(int radius);
