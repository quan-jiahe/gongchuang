/* Seekfree IPS200, 4-wire serial mode, portrait 240x320 RGB565.
 * Register settings: Seekfree TC264_Library, zf_device_ips200.c, SPI panel
 * profile 3cd50dcb5febfeb32003980bf073b6fe2b05fd47. PCB wiring: U5 only.
 * A tick sends one short command or at most 32 pixel bytes. CS may remain
 * low across ticks: SPI3 is dedicated to U5, independently of SPI2/USART1.
 */
#include "ips200.h"
#include "ips200_bus.h"
#include "control.h"

enum { WIDTH=240, HEIGHT=320, COLS=18, ROWS=9, CELL_W=12, CELL_H=16 };
enum { NAVY=0x0863, WHITE=0xffff, MINT=0x3f97, BLUE=0x55bf, GOLD=0xfe06, RED=0xfa28 };
enum { RESET_LOW, RESET_WAIT, WAKE_WAIT, SETUP, CLEAR, PAINT, FAILED };
static const struct { uint8_t op,len,args[14]; } setup[]={
    {0x36,1,{0}}, {0x3a,1,{5}}, {0xb2,5,{12,12,0,0x33,0x33}},
    {0xb7,1,{0x35}}, {0xbb,1,{0x29}}, {0xc2,1,{1}}, {0xc3,1,{0x19}},
    {0xc4,1,{0x20}}, {0xc5,1,{0x1a}}, {0xc6,1,{0x1f}}, {0xd0,2,{0xa4,0xa1}},
    {0xe0,14,{0xd0,8,14,9,9,5,0x31,0x33,0x48,0x17,0x14,0x15,0x31,0x34}},
    {0xe1,14,{0xd0,8,14,9,9,0x15,0x31,0x33,0x48,0x17,0x14,0x15,0x31,0x34}},
    {0x21,0,{0}}, {0x29,0,{0}}
};

/* 5x7 row masks; no fonts, frame buffer or heap required at runtime. */
static const uint8_t glyphs[][7]={
    {14,17,19,21,25,17,14},{4,12,4,4,4,4,14},{14,17,1,2,4,8,31},
    {30,1,1,14,1,1,30},{2,6,10,18,31,2,2},{31,16,16,30,1,1,30},
    {6,8,16,30,17,17,14},{31,1,2,4,8,8,8},{14,17,17,14,17,17,14},
    {14,17,17,15,1,2,12}, /* 0..9 */
    {14,17,17,31,17,17,17},{30,17,17,30,17,17,30},{15,16,16,16,16,16,15},
    {30,17,17,17,17,17,30},{31,16,16,30,16,16,31},{31,16,16,30,16,16,16},
    {15,16,16,23,17,17,15},{17,17,17,31,17,17,17},{14,4,4,4,4,4,14},
    {7,2,2,2,2,18,12},{17,18,20,24,20,18,17},{16,16,16,16,16,16,31},
    {17,27,21,21,17,17,17},{17,25,21,19,17,17,17},{14,17,17,17,17,17,14},
    {30,17,17,30,16,16,16},{14,17,17,17,21,18,13},{30,17,17,30,20,18,17},
    {15,16,16,14,1,1,30},{31,4,4,4,4,4,4},{17,17,17,17,17,17,14},
    {17,17,17,17,17,10,4},{17,17,17,21,21,21,10},{17,17,10,4,10,17,17},
    {17,17,10,4,4,4,4},{31,1,2,4,8,16,31}, /* A..Z */
    {0,0,0,0,0,6,6},{0,0,0,0,0,0,0}
};
typedef struct { char ch; uint16_t ink; } Cell;
static Cell target[ROWS*COLS], shown[ROWS*COLS], active;
static uint32_t due,offset;
static unsigned state,step,cursor,painting,scan;
static uint8_t pixels[32];

static void label(unsigned row,unsigned col,const char *s,uint16_t ink){
    while(col<COLS && *s)target[row*COLS+col++]=(Cell){*s++,ink};
}
static void number(unsigned row,unsigned value,uint16_t ink){
    for(unsigned i=0;i<5;i++){
        target[row*COLS+COLS-1-i]=(Cell){(char)('0'+value%10),ink};
        value/=10;
    }
}
static void snapshot(uint32_t now,PanelData v){
    static const char *const phase[]={"IDLE","SW STOP","ARMED","RUNNING","DONE","ABORTED"};
    static const char *const fields[]={"B3 F407  2.3.7 IPS","PI STATUS","SW1 STOP","STATE","ENC LEFT","ENC RIGHT","RX ERR","UPTIME S","IPS200  SPI3  4M"};
    for(unsigned i=0;i<ROWS*COLS;i++)target[i]=(Cell){' ',NAVY};
    if(v.page && v.page<=8 && v.mode<=6){
        static const char *const names[]={"KEY TEST","TURN 45","SPIN 360","RUSH","OPENING","FIRST TRIP","FULL MATCH"};
        unsigned blue=(v.page%2)==0;
        label(0,0,"B3  2.3.7",MINT);
        label(1,0,names[v.mode],WHITE);
        if(v.pwm){
            char val[]="00";
            val[0]+=(char)(v.pwm/10);val[1]+=(char)(v.pwm%10);
            label(1,11,"PWM",GOLD);label(1,15,val,GOLD);
        }
        if(v.page<=2){
            label(3,0,v.page==1?"ZERO  KEEP STILL":"WAIT CAMERA",GOLD);
            label(6,0,"WAIT FOR MENU",MINT);
        }else{
            label(2,0,v.page<5?"1  SELECT TEAM":v.page<7?"2  CONFIRM":"RUN",GOLD);
            label(3,0,blue?"TEAM   BLUE":"TEAM   RED",blue?BLUE:RED);
            if(v.page<7){
                label(4,0,v.page<5?"SW4  NEXT":v.mode?"SW4  START":"SW4  TEST",MINT);
                label(6,0,v.page<5?"SW1  RESET":"SW1  BACK",WHITE);
                label(7,0,"SW3  CHANGE TEAM",WHITE);
                label(8,0,v.page<5?"SW4  CONFIRM":v.mode?"SW4  START":"SW4  TEST",MINT);
            }else{
                label(4,0,v.mode?phase[v.phase]:"TEST ONLY",MINT);
                label(7,0,"SW1  STOP",RED);
            }
        }
        return;
    }
    for(unsigned i=0;i<ROWS;i++)label(i,0,fields[i],i==0?MINT:i==ROWS-1?BLUE:WHITE);
    label(1,10,v.status_recent?"RX":"WAIT",v.status_recent?MINT:GOLD);
    label(2,10,v.sw1?"DOWN":"UP",v.sw1?GOLD:MINT);
    label(3,10,phase[v.phase],v.phase==ABORTED?RED:v.phase==RUNNING?GOLD:BLUE);
    number(4,v.left,MINT);number(5,v.right,MINT);
    number(6,v.errors,v.errors?RED:MINT);
    number(7,(now/1000u)%100000u,BLUE);
}
static int window(unsigned x,unsigned y,unsigned w,unsigned h){
    unsigned right=x+w-1,bottom=y+h-1;
    uint8_t xs[]={x>>8,x,right>>8,right},ys[]={y>>8,y,bottom>>8,bottom};
    return panel_command(0x2a,xs,4) && panel_command(0x2b,ys,4) &&
           panel_command(0x2c,0,0);
}
static void fail(void){
    panel_deselect();
    state=FAILED; /* optional screen cannot stall control or reset the MCU */
}
void ips200_start(uint32_t now){
    panel_bus_init();
    state=RESET_LOW;step=cursor=painting=offset=scan=0;
    due=now+10;
}
static void paint_row(void){
    unsigned ch=(unsigned)active.ch;
    unsigned index=(ch>='0'&&ch<='9')?ch-'0':
                   (ch>='A'&&ch<='Z')?ch-'A'+10u:ch=='.'?36u:37u;
    unsigned mask=scan<14?glyphs[index][scan/2]:0;
    for(unsigned x=0;x<CELL_W;x++){
        uint16_t color=x<10 && (mask&(16u>>(x/2)))?active.ink:NAVY;
        pixels[2*x]=color>>8;pixels[2*x+1]=(uint8_t)color;
    }
    if(!panel_pixels(pixels,2*CELL_W)){fail();return;}
    if(++scan==CELL_H){
        panel_deselect();shown[cursor]=active;
        painting=0;cursor=(cursor+1)%(ROWS*COLS);
    }
}
void ips200_tick(uint32_t now,PanelData view){
    if(state==FAILED)return;
    if(state<=WAKE_WAIT && (int32_t)(now-due)<0)return;
    switch(state){
    case RESET_LOW:
        panel_release_reset();due=now+125;state=RESET_WAIT;return;
    case RESET_WAIT:
        if(!panel_command(0x11,0,0)){fail();return;}
        panel_deselect();due=now+125;state=WAKE_WAIT;return;
    case WAKE_WAIT:
        state=SETUP;return;
    case SETUP:
        if(step<sizeof(setup)/sizeof(setup[0])){
            if(!panel_command(setup[step].op,setup[step].args,setup[step].len)){fail();return;}
            panel_deselect();step++;return;
        }
        if(!window(0,0,WIDTH,HEIGHT)){fail();return;}
        state=CLEAR;return;
    case CLEAR:{
        /* Leave a permanent RGB test strip; no second full-screen refresh. */
        uint16_t color=offset<WIDTH*8u?
            (offset%WIDTH<80?0xf800:offset%WIDTH<160?0x07e0:0x001f):NAVY;
        for(unsigned i=0;i<sizeof(pixels);i+=2){
            pixels[i]=color>>8;pixels[i+1]=(uint8_t)color;
        }
        if(!panel_pixels(pixels,sizeof(pixels))){fail();return;}
        offset+=sizeof(pixels)/2;
        if(offset==WIDTH*HEIGHT){
            panel_deselect();
            for(unsigned i=0;i<ROWS*COLS;i++)shown[i]=(Cell){' ',NAVY};
            state=PAINT;due=now;
        }
        return;
    }
    case PAINT:
        if(painting){paint_row();return;}
        if((int32_t)(now-due)>=0){snapshot(now,view);due=now+150;return;}
        if(target[cursor].ch!=shown[cursor].ch || target[cursor].ink!=shown[cursor].ink){
            active=target[cursor];
            if(!window(12+CELL_W*(cursor%COLS),20+33*(cursor/COLS),CELL_W,CELL_H)){
                fail();return;
            }
            painting=1;scan=0;
        }else cursor=(cursor+1)%(ROWS*COLS);
        return;
    }
}
