#pragma once

typedef enum {
    MODE_EXPLORE,
    MODE_RETURN
} mode_t;

mode_t get_mode(void);
void mode_manager_tick(void);
