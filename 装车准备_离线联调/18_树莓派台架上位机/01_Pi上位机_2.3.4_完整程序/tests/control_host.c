#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "control.h"

static void empty(Controller *s) {
    assert(!s->out.left && !s->out.right && !s->out.pc6 && !s->out.pc7);
}
static uint16_t permit(Controller *s,uint32_t t) {
    assert(command(s,(Frame){.op=PREP,.a=BENCH_VERSION},t,0)==OK);
    assert(s->phase==ARMED && s->token);
    empty(s);
    return s->token;
}
int main(void) {
    {
        const uint8_t data[]="123456789";
        assert(crc(data,9)==0x29b1);
        const Frame f={DUAL,273,0x1234,0xfff6,150,0};
        uint8_t wire[WIRE_LEN];encode(wire,f);
        assert(wire[0]==0xb6 && wire[1]==0x49 && wire[2]=='0' && wire[3]=='1');
        for(unsigned i=0;i<WIRE_LEN;i++)assert(wire[i]!=0xaa && wire[i]!=0x55);
        Frame g;
        Parser p={0};
        assert(feed(&p,0x00,0,&g)==0);
        assert(feed(&p,wire[0],1,&g)==0);
        assert(feed(&p,wire[0],2,&g)==0);
        for(unsigned i=1;i<WIRE_LEN-1;i++)assert(feed(&p,wire[i],2+i,&g)==0);
        assert(feed(&p,wire[WIRE_LEN-1],31,&g)==1 && g.seq==f.seq && g.a==f.a && g.token==f.token);
        wire[7]^=1;
        for(unsigned i=0;i<WIRE_LEN-1;i++)assert(feed(&p,wire[i],32+i,&g)==0);
        assert(feed(&p,wire[WIRE_LEN-1],61,&g)==-1);
        assert(feed(&p,0xb6,80,&g)==0 && feed(&p,0x49,102,&g)==0 && p.used==0);
    }
    for(unsigned i=0;i<2;i++)for(int sign=-1;sign<=1;sign+=2){
        Controller s={0};
        Frame f={DUAL,0,42,(uint16_t)(i?0:sign*10),(uint16_t)(i?sign*10:0),150};
        assert(command(&s,f,0,0)==LOCKED);
        assert(command(&s,(Frame){.op=PREP},0,0)==BAD);
        assert(command(&s,(Frame){.op=PREP,.a=BENCH_VERSION},0,1)==KEY_DOWN);
        empty(&s);
        f.token=permit(&s,100);
        assert(command(&s,f,127,0)==OK);
        tick(&s,128,0);empty(&s);
        tick(&s,129,0);assert((i?s.out.right:s.out.left)==sign*10);
        assert(!(i?s.out.left:s.out.right) && !s.out.pc6 && !s.out.pc7);
        assert(command(&s,f,150,0)==BUSY);
        assert(command(&s,(Frame){.op=STATUS},220,0)==OK);
        tick(&s,276,0);assert(s.phase==RUNNING);
        tick(&s,277,0);assert(s.phase==DONE);empty(&s);
        assert(command(&s,f,280,0)==LOCKED);
    }
    {
        Controller s={0};uint32_t t=0xfffffff0u;
        Frame f={DUAL,0,permit(&s,t),10,0,150};
        assert(command(&s,f,t+27,0)==OK);
        tick(&s,t+35,0);assert(s.out.left==10);
        tick(&s,t+36,1);empty(&s);assert(s.phase==SW_STOP);
        tick(&s,t+38,0);assert(command(&s,f,t+38,0)==LOCKED);
        uint16_t again=permit(&s,t+100);
        assert(f.token!=again && command(&s,f,t+128,0)==LOCKED);
        f.token=again;
        assert(command(&s,f,t+129,0)==OK);
        tick(&s,t+140,0);assert(s.out.left==10);
        assert(command(&s,(Frame){.op=STOP},t+141,0)==OK);
        assert(s.phase==IDLE);empty(&s);
        f.token=permit(&s,t+150);
        assert(command(&s,f,t+150+ARM_MS,0)==LOCKED);empty(&s);
        f.token=permit(&s,t+500);
        assert(command(&s,f,t+501,1)==KEY_DOWN);
        assert(command(&s,f,t+502,0)==LOCKED);empty(&s);
    }
    Frame bad[]={ {DUAL,0,0,21,0,150},{DUAL,0,0,10,0,251},{DUAL,0,0,10,0,49},
       {DUAL,0,0,65515,0,150},{DUAL,0,0,0,0,150},{DUAL,0,0,10,10,150},
       {DUAL,0,0,10,3,0},{0x20,0,0,10,150,0},{0x24,0,0,1500,1510,100},
       {PC6_ANGLE,0,0,1500,2501,0},{PC7_ANGLE,0,0,1499,1500,0} };
    for(unsigned i=0;i<sizeof(bad)/sizeof(*bad);i++){
        Controller s={0};bad[i].token=permit(&s,120);
        assert(command(&s,bad[i],150,0)==BAD && s.phase==ABORTED);
        empty(&s);
    }
    puts("C PASS: CRC, parser, ranges, four wheel signs, SW1 stop/inhibit, version, replay, rollover, STOP");
    return 0;
}
