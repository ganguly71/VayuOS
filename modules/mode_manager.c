#include "mode_manager.h"
#include "energy.h"

static mode_t current = MODE_EXPLORE;

void mode_manager_tick(void) {
    if (energy_remaining() < 0.25f)
        current = MODE_RETURN;
}

mode_t get_mode(void) {
    return current;
}
