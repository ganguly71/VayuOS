#include "planner.h"
#include "grid.h"
#include <math.h>
#include <float.h>

#define INF 1e9f

typedef struct {
    float g;
    float rhs;
} node_t;

static node_t nodes[GRID_W][GRID_H];

static int sx, sy, gx, gy;

static float cost(int x, int y) {
    return grid_get(x, y) ? INF : 1.0f;
}

static void update_node(int x, int y) {
    if (x == gx && y == gy) return;

    float min_rhs = INF;
    int dx[4] = {1,-1,0,0};
    int dy[4] = {0,0,1,-1};

    for (int i=0;i<4;i++) {
        int nx = x + dx[i];
        int ny = y + dy[i];
        if (nx>=0 && ny>=0 && nx<GRID_W && ny<GRID_H) {
            float v = nodes[nx][ny].g + cost(nx, ny);
            if (v < min_rhs)
                min_rhs = v;
        }
    }
    nodes[x][y].rhs = min_rhs;
}

void dstar_init(int start_x, int start_y, int goal_x, int goal_y) {
    sx = start_x;
    sy = start_y;
    gx = goal_x;
    gy = goal_y;

    for (int x=0;x<GRID_W;x++)
    for (int y=0;y<GRID_H;y++) {
        nodes[x][y].g = INF;
        nodes[x][y].rhs = INF;
    }

    nodes[gx][gy].rhs = 0.0f;
}

void dstar_replan(void) {
    for (int iter = 0; iter < 300; iter++) {
        for (int x=0;x<GRID_W;x++)
        for (int y=0;y<GRID_H;y++) {
            if (fabsf(nodes[x][y].g - nodes[x][y].rhs) > 0.001f) {
                nodes[x][y].g = nodes[x][y].rhs;
                int dx[4] = {1,-1,0,0};
                int dy[4] = {0,0,1,-1};
                for (int i=0;i<4;i++) {
                    int nx = x + dx[i];
                    int ny = y + dy[i];
                    if (nx>=0 && ny>=0 && nx<GRID_W && ny<GRID_H)
                        update_node(nx, ny);
                }
            }
        }
    }
}

bool planner_get_path(path_t *out) {
    int x = sx;
    int y = sy;
    out->length = 0;

    while (!(x == gx && y == gy)) {
        out->x[out->length] = x;
        out->y[out->length] = y;
        out->length++;

        float best = INF;
        int bx = x, by = y;

        int dx[4] = {1,-1,0,0};
        int dy[4] = {0,0,1,-1};

        for (int i=0;i<4;i++) {
            int nx = x + dx[i];
            int ny = y + dy[i];
            if (nx>=0 && ny>=0 && nx<GRID_W && ny<GRID_H) {
                if (nodes[nx][ny].g < best) {
                    best = nodes[nx][ny].g;
                    bx = nx;
                    by = ny;
                }
            }
        }

        if (best == INF || out->length >= 512)
            return false;

        x = bx;
        y = by;
    }

    return true;
}
