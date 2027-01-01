#ifndef B3_BENCH_CONTROL_H
#define B3_BENCH_CONTROL_H
#include <stdint.h>

enum { STATUS=0x10, STOP=0x11, PREP=0x12, INFO=0x13, GYRO=0x14, BOARD_TIME=0x15,
       DIAG=0x16, REFS=0x17, AB_LEFT=0x18, AB_RIGHT=0x19, AB_SOFT=0x1a, ACCEL=0x1b, BUTTONS=0x1c, MENU=0x1d,
       DUAL=0x26, KEEP=0x27, PC6_ANGLE=0x28, PC7_ANGLE=0x29, NAV=0x2a, BOTH_ANGLE=0x2b };
enum { IDLE, SW_STOP, ARMED, RUNNING, DONE, ABORTED };
enum { OK, BAD, LOCKED, KEY_DOWN, BUSY };
enum { BENCH_SIGNATURE=0xb307, BENCH_VERSION=0x0203, BENCH_CAPS=0x007f };
enum { WIRE_LEN=30, ARM_MS=300, MAX_MOTOR_MS=250, HOLD_MS=150,
       GATE_FLAT_US=1167, GATE_OPEN_US=1667,
       ANGLE_MS=350, POS_SETTLE_MS=60, POS_STEP_US=15, POS_HOLD_MS=120 };

typedef struct { int left,right; uint16_t pc6,pc7; } Outputs;
typedef struct { uint8_t op; uint16_t seq,token,a,b,c; } Frame;
typedef struct {
    Outputs out;
    uint32_t start_at, beat_at;
    uint16_t token,generation,ref,ref_r,active_token,beat_seq,limit_ms;
    uint16_t last_us[2]; /* commanded widths only, never position feedback */
    int value,value_r;
    uint8_t phase,act;
} Controller;
typedef struct { uint8_t buf[WIRE_LEN], used; uint32_t last; } Parser;
static inline uint16_t button_mask(uint32_t idr){return (uint16_t)((~idr>>3)&15u);}
uint16_t crc(const uint8_t *src, unsigned len);
void encode(uint8_t *dst, Frame f);
int feed(Parser *p,uint8_t v,uint32_t now,Frame *out);
void tick(Controller *s,uint32_t now,int down);
void abort_outputs(Controller *s);
unsigned command(Controller *s,Frame f,uint32_t now,int down);
#endif
