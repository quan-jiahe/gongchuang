#include "control.h"
#include <assert.h>
#include <stdio.h>

static uint16_t grant(Controller *s,uint32_t t){
    assert(command(s,(Frame){.op=PREP,.a=BENCH_VERSION},t,0)==OK);
    assert(s->phase==ARMED);return s->token;
}
static void zero(Controller *s){assert(!s->out.left&&!s->out.right&&!s->out.pc6&&!s->out.pc7);}
static void beat(Controller *s,uint32_t t,unsigned n){
    assert(command(s,(Frame){KEEP,1,s->active_token,(uint16_t)n,0,0},t,0)==OK);
}
int main(void){
    Controller s={0};
    uint32_t start=UINT32_MAX-200;
    uint16_t token=grant(&s,start);
    assert(command(&s,(Frame){DUAL,1,token,10,(uint16_t)-10,0},start,0)==OK);
    tick(&s,start+1,0);zero(&s);
    for(unsigned i=1;i<=65537;i++){
        beat(&s,start+60*i,i);
        assert(s.out.left==10&&s.out.right==-10);
    }
    start+=65537*60;
    assert(command(&s,(Frame){KEEP,2,token,1,0,0},start+90,0)==BAD);
    assert(command(&s,(Frame){.op=STATUS},start+149,0)==OK&&s.phase==RUNNING);
    assert(command(&s,(Frame){KEEP,3,token,2,0,0},start+150,0)==LOCKED);
    assert(s.phase==ABORTED);zero(&s);
    token=grant(&s,start+200);
    assert(command(&s,(Frame){DUAL,4,token,0,10,250},start+210,0)==OK);
    tick(&s,start+360,0);assert(s.phase==ABORTED);zero(&s);
    for(unsigned i=0;i<2;i++){
        uint8_t op=i?PC7_ANGLE:PC6_ANGLE;
        Controller a={0};
        token=grant(&a,1);
        assert(command(&a,(Frame){op,1,token,1500,1500,0},2,0)==OK);
        tick(&a,5,0);assert(a.last_us[i]==1500);
        tick(&a,152,0);assert(a.phase==ABORTED);zero(&a);
        token=grant(&a,200);
        unsigned target=i?1450:1528;
        assert(command(&a,(Frame){op,2,token,1500,target,0},210,0)==OK);
        for(unsigned n=1;n<7;n++){
            beat(&a,210+100*n,n);
            assert(!(i?a.out.pc6:a.out.pc7)&&!a.out.left&&!a.out.right);
            if(n<=2)assert(a.last_us[i]==1500);
        }
        assert(a.last_us[i]==target);
        assert(a.limit_ms==(i?750:700));
        tick(&a,210+a.limit_ms,0);assert(a.phase==DONE);zero(&a);
        token=grant(&a,1000);
        assert(command(&a,(Frame){op,3,token,1500,1500,0},1001,0)==BAD);
        token=grant(&a,1100);
        unsigned goal=i?2000:1667;
        assert(command(&a,(Frame){op,4,token,target,goal,0},1101,0)==OK);
        unsigned duration=a.limit_ms;
        assert(duration>700 && duration<=4550);
        for(unsigned n=1;100*n<duration;n++)beat(&a,1101+100*n,n);
        assert(a.last_us[i]==goal);
        tick(&a,1101+duration,0);assert(a.phase==DONE);zero(&a);
        for(unsigned high=0;high<2;high++){
            int limit=i?(high?2000:1000):(high?1667:1167);
            a.last_us[i]=limit;
            token=grant(&a,1180);
            assert(command(&a,(Frame){op,5,token,limit,limit,0},1181,0)==OK);
            tick(&a,1182,0);assert(a.last_us[i]==limit);
            abort_outputs(&a);
            token=grant(&a,1200);
            assert(command(&a,(Frame){op,5,token,limit,limit+(high?1:-1),0},1201,0)==BAD);
            token=grant(&a,1210);
            assert(command(&a,(Frame){op,6,token,limit,limit+(high?-1:1),0},1211,0)==OK);
            tick(&a,1212,0);assert(a.last_us[i]==limit);
            tick(&a,1213,1);zero(&a);assert(a.phase==SW_STOP);
            tick(&a,1214,0);zero(&a);assert(a.phase==ABORTED);
        }
    }
    puts("C PASS: held motion, heartbeat wrap/replay/deadline, jog, servo init/slew/limits/STOP");
    return 0;
}
