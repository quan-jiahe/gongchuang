/* Native regression: feed the real renderer into a fake write-only panel. */
#include <assert.h>
#include <stdio.h>
#include <stdint.h>
#include "control.h"
#include "ips200.h"
#include "ips200_bus.h"

static unsigned cmd_count, windows, remaining, pos, begins, selected, broken;
static unsigned x0,x1,y0,y1, bytes_this_tick;
static uint32_t stamp, release_at, wake_at, start;
static uint16_t screen[320][240];

void panel_bus_init(void){start=stamp;begins++;selected=remaining=0;}
void panel_release_reset(void){assert(stamp-start>=5);release_at=stamp;}
void panel_deselect(void){assert(!remaining || broken);selected=0;}
int panel_command(uint8_t cmd,const uint8_t *p,unsigned count){
    cmd_count++;bytes_this_tick+=1+count;
    if(broken)return 0;
    selected=1;
    if(cmd==0x11){assert(stamp-release_at>=120);wake_at=stamp;}
    else assert(stamp-wake_at>=120);
    if(cmd==0x3a)assert(count==1 && p[0]==5);
    if(cmd==0x36)assert(count==1 && p[0]==0);
    if(cmd==0x2a || cmd==0x2b){
        assert(!remaining && count==4);
        unsigned a=256u*p[0]+p[1],b=256u*p[2]+p[3];
        assert(a<=b);
        if(cmd==0x2a){x0=a;x1=b;assert(x1<240);}
        else{y0=a;y1=b;assert(y1<320);}
    }
    if(cmd==0x2c){
        assert(!remaining);pos=0;remaining=(x1-x0+1)*(y1-y0+1);
        assert(remaining==(windows?12u*16u:240u*320u));
        windows++;
    }
    return 1;
}
int panel_pixels(const uint8_t *p,unsigned count){
    assert(selected && count%2==0 && remaining>=count/2);
    bytes_this_tick+=count;
    for(unsigned i=0;i<count;i+=2){
        unsigned x=x0+pos%(x1-x0+1),y=y0+pos/(x1-x0+1);
        assert(x<=x1 && y<=y1);
        screen[y][x]=(uint16_t)(p[i]*256u+p[i+1]);pos++;remaining--;
    }
    return 1;
}
static void run(unsigned ms,PanelData v){
    for(unsigned i=0;i<ms;i++,stamp++)for(unsigned n=0;n<12;n++){
        bytes_this_tick=0;ips200_tick(stamp,v);assert(bytes_this_tick<=32);
    }
}
int main(void){
    stamp=UINT32_MAX-100;ips200_start(stamp);
    PanelData v={0};
    run(1200,v);
    assert(!selected && !remaining && windows>60);
    assert(screen[0][0]==0xf800 && screen[0][80]==0x07e0 && screen[7][239]==0x001f);
    assert(screen[20][12]==0x3f97); /* B */
    assert(screen[53][132]==0xfe06); /* WAIT */
    unsigned prev=windows;
    run(200,v);assert(windows==prev); /* stationary, no flashing */
    v.sw1=v.status_recent=1;v.right=123;v.phase=SW_STOP;v.errors=1;
    run(300,v);
    assert(windows>prev && windows-prev<35 && !remaining);
    assert(screen[53][132]==0x3f97 && screen[86][132]==0xfe06); /* RX / DOWN */
    assert(screen[53][168]==0x0863); /* WAIT trailing T erased */
    v.page=3;v.mode=1;v.pwm=30;v.sw1=0;
    run(500,v);uint16_t red=screen[119][12];assert(red!=0x0863);
    v.page=6;run(400,v);assert(screen[119][12]!=red && screen[119][12]!=0x0863);
    v.page=8;run(400,v);assert(!remaining);
    broken=1;ips200_start(stamp);run(300,v);
    prev=cmd_count;run(1000,v);assert(cmd_count==prev && !selected && begins==2);
    puts("IPS200 PASS: reset/wake incl. rollover, RGB, bounds, status/key, dirty cells, 32-byte limit, bus failure.");
}
