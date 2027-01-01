#ifndef B3_IMU_H
#define B3_IMU_H
#include <stdint.h>
void imu_spi_init(void);
void imu_tick(uint32_t now);
unsigned imu_sample(uint32_t now,int16_t out[3],int accel);
#endif
