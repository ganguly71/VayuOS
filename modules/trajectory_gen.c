#include "trajectory.h"
#include "mode_manager.h"

#define DT 0.1f

#define MAX_V_EXPLORE 2.0f
#define MAX_V_RETURN  1.0f
#define MAX_A         1.0f

void generate_trajectory(traj_point_t *traj, int n) {
    float v = 0.0f;

    for (int i = 0; i < n; i++) {
        float vmax = (get_mode() == MODE_RETURN)
                        ? MAX_V_RETURN
                        : MAX_V_EXPLORE;

        if (v < vmax)
            v += MAX_A * DT;

        if (v > vmax)
            v = vmax;

        traj[i].v = v;
    }
}
