#include <assert.h>
#include <stdio.h>
#include "control.h"

int main(void){
    for(unsigned key=0;key<16;key++)assert(button_mask(~(key<<3))==key);
    Controller s={0};
    assert(command(&s,(Frame){.op=BUTTONS},0,0)==OK && s.phase==IDLE);
    assert(command(&s,(Frame){.op=BUTTONS,.a=1},0,0)==BAD);
    assert(command(&s,(Frame){.op=BUTTONS},0,1)==OK && s.phase==SW_STOP);
    for(int trial=0;trial<4;trial++){
        assert(!command(&s,(Frame){.op=PREP,.a=BENCH_VERSION},0,0));
        unsigned token=s.token;
        Frame nav={.op=NAV,.token=token,.a=20,.b=(uint16_t)-20};
        if(trial==0){
            nav.a=70;
            assert(command(&s,nav,1,0)==BAD);
            continue;
        }
        assert(!command(&s,nav,1,0));
        for(int i=1;i<=25;i++){
            Frame keep={.op=KEEP,.token=token,.a=i,.b=20+2*i,.c=20+2*i};
            assert(!command(&s,keep,90*i,0));
            assert(command(&s,(Frame){.op=BUTTONS},90*i+1,0)==OK);
            assert(s.beat_at==90u*(unsigned)i);
            tick(&s,90*i+1,0);
            assert(s.out.left==keep.b && s.out.right==-keep.c);
        }
        if(trial==1)tick(&s,2400,0);
        if(trial==2)tick(&s,2252,1);
        if(trial==3)assert(command(&s,(Frame){.op=KEEP,.token=token,.a=26,.b=71,.c=70},2252,0)==BAD);
        assert(!s.out.left && !s.out.right && s.phase!=RUNNING);
        command(&s,(Frame){.op=STOP},2500,0);
    }
    puts("B3_NAV_C_OK");
}
