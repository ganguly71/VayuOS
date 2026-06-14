#include <math.h>

void shortcut_smooth(float *path, int *n) {
    if (*n < 3) return;
    for (int i = 1; i < *n-1; i++) {
        path[i*2]   = (path[(i-1)*2] + path[(i+1)*2]) / 2;
        path[i*2+1] = (path[(i-1)*2+1] + path[(i+1)*2+1]) / 2;
    }
}
