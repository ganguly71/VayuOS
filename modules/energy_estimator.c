#include "energy.h"

static float soc = 1.0f;

void energy_update(float voltage, float current) {
    soc -= current * 0.0001f;
    if (soc < 0) soc = 0;
}

float energy_remaining(void) {
    return soc;
}
