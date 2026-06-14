#include <stdio.h>
#include "vayuos.h"
#include "scheduler.h"
#include "mode_manager.h"

task_t mode_task = {
    .fn = mode_manager_tick,
    .priority = 1,
    .period_ms = 500
};

int main() {
    printf("%s %s | %s\n",
           VAYUOS_NAME,
           VAYUOS_VERSION,
           VAYUOS_TARGET);

    scheduler_add(&mode_task);
    scheduler_run();
}
