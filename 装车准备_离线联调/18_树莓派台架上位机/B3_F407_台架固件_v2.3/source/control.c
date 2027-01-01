#include "control.h"

static uint16_t get16(const uint8_t *p){return (uint16_t)(p[0]|p[1]<<8);}
static void put16(uint8_t *p,uint16_t n){p[0]=(uint8_t)n;p[1]=(uint8_t)(n>>8);}
uint16_t crc(const uint8_t *p,unsigned n){
    uint16_t c=0xffffu;
    for(unsigned i=0;i<n;i++){
        c^=(uint16_t)(p[i]<<8);
        for(unsigned j=0;j<8;j++) c=(uint16_t)((c<<1)^((c&0x8000u)?0x1021u:0u));
    }
    return c;
}
void encode(uint8_t *p,Frame f){
    static const char hex[]="0123456789abcdef";
    uint8_t b[14]={1,f.op};
    put16(b+2,f.seq);put16(b+4,f.token);put16(b+6,f.a);put16(b+8,f.b);put16(b+10,f.c);
    put16(b+12,crc(b,12));
    /* Hex body ensures the old AA/55 motor/vision parser doesn't see a frame
       marker even if this private bench client is aimed at the wrong image. */
    p[0]=0xb6;p[1]=0x49;
    for(unsigned i=0;i<14;i++){
        p[2+i*2]=(uint8_t)hex[b[i]>>4];p[3+i*2]=(uint8_t)hex[b[i]&15];
    }
}
static int nib(uint8_t b){
    if(b>='0'&&b<='9')return b-'0';
    if(b>='a'&&b<='f')return b-'a'+10;
    return -1;
}
int feed(Parser *p,uint8_t v,uint32_t now,Frame *out){
    if(p->used && now-p->last>20u)p->used=0;
    p->last=now;
    if(v==0xb6){p->used=1;return 0;}
    if(!p->used)return 0;
    if(p->used==1 && v!=0x49){p->used=0;return 0;}
    p->buf[p->used++]=v;
    if(p->used!=WIRE_LEN)return 0;
    p->used=0;
    uint8_t b[14];
    for(unsigned i=0;i<14;i++){
        int hi=nib(p->buf[2+i*2]),lo=nib(p->buf[3+i*2]);
        if(hi<0||lo<0)return -1;
        b[i]=(uint8_t)(hi*16+lo);
    }
    if(b[0]!=1 || crc(b,12)!=get16(b+12))return -1;
    *out=(Frame){b[1],get16(b+2),get16(b+4),get16(b+6),get16(b+8),get16(b+10)};
    return 1;
}
static void zero(Controller *s){s->out=(Outputs){0,0,0,0};}
static void end(Controller *s,unsigned phase){zero(s);s->phase=(uint8_t)phase;s->token=0;s->active_token=0;s->act=0;}
void abort_outputs(Controller *s){end(s,ABORTED);}
static unsigned min(unsigned a,unsigned b){return a<b?a:b;}
static uint16_t ramp_us(uint16_t start,int delta,uint32_t elapsed){
    int us=start;
    if(elapsed>=POS_SETTLE_MS){
        unsigned diff=(unsigned)(delta<0?-delta:delta);
        int step=(int)min(diff,POS_STEP_US*((elapsed-POS_SETTLE_MS)/20u+1u));
        us+=(delta<0?-step:step);
    }
    return (uint16_t)us;
}
void tick(Controller *s,uint32_t now,int down){
    if(down){end(s,SW_STOP);return;}
    if(s->phase==SW_STOP){end(s,ABORTED);return;} /* release never resumes */
    uint32_t elapsed=now-s->start_at;
    if(s->phase==ARMED && elapsed>=ARM_MS)end(s,ABORTED);
    if(s->phase!=RUNNING)return;
    if(s->limit_ms && elapsed>=s->limit_ms){end(s,DONE);return;}
    if(now-s->beat_at>=HOLD_MS){end(s,ABORTED);return;}
    if(s->act==DUAL||s->act==NAV){
        if(elapsed<2u)return;
        s->out.left=s->value;s->out.right=s->value_r;
    }else if(s->act==BOTH_ANGLE){
        uint16_t u0=ramp_us(s->ref,s->value,elapsed);
        uint16_t u1=ramp_us(s->ref_r,s->value_r,elapsed);
        s->last_us[0]=u0;s->last_us[1]=u1;
        s->out.pc6=u0;s->out.pc7=u1;
    }else{
        unsigned i=s->act==PC7_ANGLE;
        uint16_t us=ramp_us(s->ref,s->value,elapsed);
        s->last_us[i]=us;
        if(i)s->out.pc7=us;else s->out.pc6=us;
    }
}
static int signed16(uint16_t v){return v>32767u?(int)v-65536:(int)v;}
static int duty(int x){return x>=-20&&x<=20&&(x==0||x<=-4||x>=4);}
static unsigned reject(Controller *s){abort_outputs(s);return BAD;}
unsigned command(Controller *s,Frame f,uint32_t now,int down){
    tick(s,now,down); /* even a late KEEP cannot revive expired output */
    if(f.op==STOP){end(s,down?SW_STOP:IDLE);return OK;}
    if(f.op==PREP){
        if(f.a!=BENCH_VERSION||f.token||f.b||f.c)return BAD; /* reject old clients */
        if(down)return KEY_DOWN;
        if(s->phase==RUNNING||s->phase==ARMED)return BUSY;
        end(s,ARMED);
        if(++s->generation==0u)++s->generation;
        s->token=s->generation;s->start_at=now;
        return OK;
    }
    if(f.op==MENU)
        return !f.token && f.a<=8 && f.b<=6 && f.c<=70 ? OK : BAD;
    if(f.op>=STATUS && f.op<=BUTTONS)
        return f.a||f.b||f.c||f.token?BAD:OK; /* never refresh a heartbeat */
    if(down)return KEY_DOWN;
    if(f.op==KEEP){
        if(s->phase==DONE)return OK; /* completion raced final heartbeat; no renewal */
        if(s->phase!=RUNNING||!f.token||f.token!=s->active_token)return LOCKED;
        if(f.a!=(uint16_t)(s->beat_seq+1u))return BAD;
        if(s->act==NAV){
            /* Unsigned magnitudes only. No reversal within a run. */
            unsigned l=(unsigned)(s->value<0?-s->value:s->value);
            unsigned r=(unsigned)(s->value_r<0?-s->value_r:s->value_r);
            if(f.b<20||f.b>70||f.c<20||f.c>70||f.b>l+4||f.c>r+4){
                abort_outputs(s);return BAD;
            }
            s->value=s->value<0?-(int)f.b:f.b;
            s->value_r=s->value_r<0?-(int)f.c:f.c;
        }else if(f.b||f.c)return BAD;
        s->beat_at=now;s->beat_seq=f.a;return OK;
    }
    if(s->phase==RUNNING)return BUSY;
    if(s->phase!=ARMED||!f.token||f.token!=s->token)return LOCKED;
    s->token=0;
    int value=0,value_r=0;uint16_t ref=0,ref_r=0,limit=0;
    if(f.op==NAV){
        value=signed16(f.a);value_r=signed16(f.b);
        if(f.c || (value!=20&&value!=-20) || (value_r!=20&&value_r!=-20))return reject(s);
        limit=5200;
    }else if(f.op==DUAL){
        value=signed16(f.a);value_r=signed16(f.b);
        if(!duty(value)||!duty(value_r)||(!value&&!value_r))return reject(s);
        /* c=0: held motion. Timed pulses are single-wheel only. */
        if(f.c && (f.c<50||f.c>MAX_MOTOR_MS||(value&&value_r)))return reject(s);
        limit=f.c;
    }else if(f.op==PC6_ANGLE||f.op==PC7_ANGLE){
        unsigned i=f.op==PC7_ANGLE;
        ref=s->last_us[i];
        if(!ref)ref=1500u; /* first explicit request ramps from neutral */
        value=(int)f.b-(int)ref;
        /* H1 120..210 degrees. Validate both ends of the entire ramp. */
        unsigned lo=i?1000u:GATE_FLAT_US,hi=i?2000u:GATE_OPEN_US;
        if(f.a!=ref||ref<lo||ref>hi||f.b<lo||f.b>hi||f.c)return reject(s);
        unsigned span=(unsigned)(value<0?-value:value);
        unsigned duration=POS_SETTLE_MS+20u*((span+POS_STEP_US-1u)/POS_STEP_US)+POS_HOLD_MS;
        limit=(uint16_t)(duration<ANGLE_MS?ANGLE_MS:duration);
    }else if(f.op==BOTH_ANGLE){
        ref=s->last_us[0]?s->last_us[0]:1500u;
        ref_r=s->last_us[1]?s->last_us[1]:1500u;
        if(ref<GATE_FLAT_US||ref>GATE_OPEN_US||f.a<GATE_FLAT_US||f.a>GATE_OPEN_US||
           ref_r<1000u||ref_r>2000u||f.b<1000u||f.b>2000u||f.c)return reject(s);
        value=(int)f.a-(int)ref;
        value_r=(int)f.b-(int)ref_r;
        unsigned sp0=(unsigned)(value<0?-value:value);
        unsigned sp1=(unsigned)(value_r<0?-value_r:value_r);
        unsigned span=sp0>sp1?sp0:sp1;
        unsigned duration=POS_SETTLE_MS+20u*((span+POS_STEP_US-1u)/POS_STEP_US)+POS_HOLD_MS;
        limit=(uint16_t)(duration<ANGLE_MS?ANGLE_MS:duration);
    }else return reject(s);
    zero(s);s->phase=RUNNING;s->act=f.op;s->start_at=now;
    s->beat_at=now;s->beat_seq=0;s->active_token=f.token;
    s->value=value;s->value_r=value_r;s->ref=ref;s->ref_r=ref_r;s->limit_ms=limit;
    return OK;
}
