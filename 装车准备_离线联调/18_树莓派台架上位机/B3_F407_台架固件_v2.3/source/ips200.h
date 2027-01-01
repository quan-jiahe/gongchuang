#ifndef B3_IPS200_H
#define B3_IPS200_H
#include <stdint.h>

/* A snapshot only. The display never owns the controller, UART or timers. */
typedef struct {
    uint16_t left, right, errors;
    uint8_t phase, sw1, status_recent, page, mode, pwm;
} PanelData;

void ips200_start(uint32_t now);
void ips200_tick(uint32_t now, PanelData view);
#endif
