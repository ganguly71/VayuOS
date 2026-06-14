#include "grid.h"

uint8_t grid[GRID_W][GRID_H];

void grid_set(int x, int y, uint8_t val) {
    grid[x][y] = val;
}

uint8_t grid_get(int x, int y) {
    return grid[x][y];
}

void inflate_obstacles(int r) {
    for (int x=0;x<GRID_W;x++)
    for (int y=0;y<GRID_H;y++)
        if (grid[x][y]) {
            for (int dx=-r;dx<=r;dx++)
            for (int dy=-r;dy<=r;dy++)
                if (x+dx>=0 && y+dy>=0 &&
                    x+dx<GRID_W && y+dy<GRID_H)
                    grid[x+dx][y+dy] = 1;
        }
}
