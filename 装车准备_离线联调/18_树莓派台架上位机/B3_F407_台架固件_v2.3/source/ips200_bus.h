#ifndef B3_IPS200_BUS_H
#define B3_IPS200_BUS_H
#include <stdint.h>

void panel_bus_init(void); /* hold hardware reset low */
void panel_release_reset(void);
/* Send one command, leaving CS asserted for any following pixel slices. */
int panel_command(uint8_t cmd, const uint8_t *args, unsigned count);
int panel_pixels(const uint8_t *bytes, unsigned count);
void panel_deselect(void);
#endif
