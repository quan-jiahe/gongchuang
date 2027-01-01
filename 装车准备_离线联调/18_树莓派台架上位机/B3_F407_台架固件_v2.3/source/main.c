/* STM32F407VET6 test image only. No visual/competition code. */
#include "stm32f407xx.h"
#include "control.h"
#include "imu.h"
#include "ips200.h"

static volatile uint32_t ticks;
void SysTick_Handler(void){++ticks;}
void __libc_init_array(void){}

/* 最新原理图.png: SW1 goes to GND; R7 is an external 2.2k pull-up. */
static int sw1_down(void){return (GPIOD->IDR & (1u<<3))==0u;}

/* At 115200 8N1 the DR service deadline is ~87 us. Only the IRQ reads
   DR; parsing, SPI, CRC, motor control and reply generation stay in main.
   Single producer/single consumer, with a latched fault on data loss. */
enum { RX_SIZE=128 };
typedef struct { uint32_t at; uint8_t byte; } Sample;
static volatile Sample queue[RX_SIZE];
static volatile unsigned head,tail,rx_fault;
static volatile uint16_t overruns,line_errors,drops;
static uint16_t rejected;
void USART1_IRQHandler(void){
    uint32_t sr=USART1->SR;
    if(!(sr & (USART_SR_RXNE|USART_SR_ORE|USART_SR_NE|USART_SR_FE|USART_SR_PE)))return;
    uint8_t b=(uint8_t)USART1->DR; /* SR then DR clears errors on STM32F4 */
    if(sr & (USART_SR_ORE|USART_SR_NE|USART_SR_FE|USART_SR_PE)){
        if(sr&USART_SR_ORE)++overruns;
        if(sr&(USART_SR_NE|USART_SR_FE|USART_SR_PE))++line_errors;
        rx_fault=1;return;
    }
    unsigned next=(head+1u)%RX_SIZE;
    if(next==tail){++drops;rx_fault=1;return;}
    queue[head].byte=b;queue[head].at=ticks;head=next;
}
static void mode(GPIO_TypeDef *p,unsigned i,unsigned v){
    p->MODER=(p->MODER&~(3u<<(2*i)))|(v<<(2*i));
}
static void pull(GPIO_TypeDef *p,unsigned i,unsigned v){
    p->PUPDR=(p->PUPDR&~(3u<<(2*i)))|(v<<(2*i));
}
static void af(GPIO_TypeDef *p,unsigned i,unsigned a){
    const unsigned shift=4*(i%8);
    p->AFR[i/8]=(p->AFR[i/8]&~(15u<<shift))|(a<<shift);mode(p,i,2);
}
static void low(GPIO_TypeDef *p,unsigned i){
    p->BSRR=1u<<(i+16);pull(p,i,2);mode(p,i,1);
}
static void pwm(TIM_TypeDef *t,unsigned psc,unsigned period,int advanced){
    t->CR1=0;t->CCER=0;t->PSC=psc;t->ARR=period-1;
    t->CCR1=0;t->CCR2=0;
    t->CCMR1=(6u<<4)|(6u<<12)|(advanced?(TIM_CCMR1_OC1PE|TIM_CCMR1_OC2PE):0);
    t->EGR=TIM_EGR_UG;t->SR=0;
    t->CCER=TIM_CCER_CC1E|TIM_CCER_CC2E;
    if(advanced)t->BDTR=TIM_BDTR_MOE;
    t->CR1=TIM_CR1_CEN;
}
static void enc(TIM_TypeDef *t){
    t->CR1=0;t->PSC=0;t->ARR=65535u;
    t->CCMR1=(3u<<12)|(1u<<8)|(3u<<4)|1u;
    t->CCER=TIM_CCER_CC1E|TIM_CCER_CC2E;
    t->SMCR=3u;t->EGR=1u;t->CNT=0u;t->CR1=1u;
}
static void init(void){
    RCC->AHB1ENR|=RCC_AHB1ENR_GPIOAEN|RCC_AHB1ENR_GPIOBEN|RCC_AHB1ENR_GPIOCEN|RCC_AHB1ENR_GPIODEN;
    (void)RCC->AHB1ENR;
    low(GPIOB,6);low(GPIOB,7);low(GPIOB,8);low(GPIOB,9);low(GPIOC,6);low(GPIOC,7);
    /* SW1..4: PD3..6, active low. Only SW1 can interrupt an active output. */
    for(unsigned pin=3;pin<=6;pin++){mode(GPIOD,pin,0);pull(GPIOD,pin,1);}
    /* Build assumes reset HSI 16 MHz, undivided AHB/APB1/APB2, no motor
       output at all if an unexpected boot loader left different clocks. */
    if((RCC->CFGR & (RCC_CFGR_SWS|RCC_CFGR_HPRE|RCC_CFGR_PPRE1|RCC_CFGR_PPRE2))
          || SysTick_Config(16000u))for(;;){}
    /* Independent watchdog. Reset on stalled main even if SysTick is blocked.
       Actual reset-to-EN-low also depends on external driver's input bias. */
    IWDG->KR=0xccccu;IWDG->KR=0x5555u;IWDG->PR=2u;IWDG->RLR=799u;
    uint32_t wait=ticks;
    while(IWDG->SR)if(ticks-wait>=20u)for(;;){}
    IWDG->KR=0xaaaau;
    RCC->APB1ENR|=RCC_APB1ENR_TIM2EN|RCC_APB1ENR_TIM3EN|RCC_APB1ENR_TIM4EN;
    RCC->APB2ENR|=RCC_APB2ENR_USART1EN|RCC_APB2ENR_TIM8EN;
    (void)RCC->APB2ENR;
    pwm(TIM4,0,800,0);pwm(TIM8,15,20000,1);
    af(GPIOB,6,2);af(GPIOB,7,2);af(GPIOC,6,3);af(GPIOC,7,3);
    af(GPIOA,0,1);af(GPIOA,1,1);af(GPIOA,6,2);af(GPIOA,7,2);enc(TIM2);enc(TIM3);
    pull(GPIOA,9,1);pull(GPIOA,10,1);af(GPIOA,9,7);af(GPIOA,10,7);
    USART1->BRR=139u;
    USART1->CR3=USART_CR3_EIE;
    USART1->CR1=USART_CR1_UE|USART_CR1_TE|USART_CR1_RE|USART_CR1_RXNEIE;
    NVIC_SetPriority(USART1_IRQn,2);
    NVIC_EnableIRQ(USART1_IRQn);
}
static void wheel(volatile uint32_t *reg,unsigned pin,int x){
    if(x==0){*reg=0;return;}
    int high=(GPIOB->ODR&(1u<<pin))!=0;
    if(high!=(x>0)){
        /* The state machine holds zero duty >=2 ms before every action.
           Additional guard: only write PH after PWM register is already 0. */
        if(*reg!=0u){*reg=0;return;}
        GPIOB->BSRR=1u<<(pin+(x<0?16u:0u));
    }
    *reg=(uint32_t)(x>0?x:-x)*8u;
}
static void apply(Outputs o){
    wheel(&TIM4->CCR1,8,o.left);wheel(&TIM4->CCR2,9,o.right);
    /* Keep TIM8 free-running. OC1PE/OC2PE latch zero at the next natural
       update, so a high pulse already in flight ends at its compare edge.
       Forcing UG here would turn a stop into a shorter position command. */
    static uint16_t old6,old7;
    if(old6!=o.pc6){TIM8->CCR1=o.pc6;old6=o.pc6;}
    if(old7!=o.pc7){TIM8->CCR2=o.pc7;old7=o.pc7;}
}
/* Passive GPIO samples, independent of the hardware quadrature count.
   For slow hand tests only. Both bits changing together may mean missed edges. */
typedef struct { uint16_t a,b,both,soft; unsigned prev; } EdgeLog;
static void observe(EdgeLog *e,unsigned pins){
    unsigned state=pins&3u;
    unsigned changed=e->prev^state;
    /* +1 for 00 -> 01 -> 11 -> 10 -> 00, -1 for reverse. */
    static const int8_t gray[16]={0,1,-1,0,-1,0,0,1,1,0,0,-1,0,-1,1,0};
    e->soft=(uint16_t)(e->soft+gray[(e->prev<<2)|state]);
    e->prev=state;
    if(changed&2u)++e->a;
    if(changed&1u)++e->b;
    if(changed==3u)++e->both;
}
static unsigned enc_fault(TIM_TypeDef *t,unsigned shift,unsigned mux){
    unsigned bad=0;
    if((t->CR1&1u)==0u || (t->SMCR&7u)!=3u)bad|=1;
    if((t->CCMR1&0xffffu)!=0x3131u || (t->CCER&0xffu)!=0x11u)bad|=2;
    if(((GPIOA->MODER>>(shift*2))&15u)!=10u ||
       ((GPIOA->AFR[0]>>(shift*4))&255u)!=mux)bad|=4;
    if(t->PSC!=0 || t->ARR!=65535u)bad|=8;
    return bad;
}
int main(void){
    init();
    static Controller c;static Parser rx;
    imu_spi_init();
    ips200_start(ticks);
    static EdgeLog edges[2];
    uint32_t last_status=0;int recent=0;uint8_t page=0,mode=0,pwm=0;uint32_t menu_at=0;
    static uint8_t tx[WIRE_LEN];unsigned sent=WIRE_LEN;
    for(;;){
        unsigned pins=GPIOA->IDR;
        observe(&edges[0],pins);observe(&edges[1],pins>>6);
        uint32_t now=ticks;
        int down=sw1_down();
        tick(&c,now,down);
        if(rx_fault){
            __disable_irq();
            tail=head;rx_fault=0;
            __enable_irq();
            rx.used=0;abort_outputs(&c);
        }else if(tail!=head){
            Sample sample=queue[tail];tail=(tail+1u)%RX_SIZE;
            Frame f;
            int parsed=feed(&rx,sample.byte,sample.at,&f);
            /* Never execute an unacknowledgeable command behind a reply.
               STOP always works; stale bytes must not refresh a heartbeat. */
            if(parsed<0 || (parsed>0 && (rx_fault || ticks-sample.at>20u ||
                         (sent!=WIRE_LEN && f.op!=STOP)))){
                ++rejected;rx.used=0;abort_outputs(&c);
            }else if(parsed>0){
                now=ticks;down=sw1_down();tick(&c,now,down);
                unsigned before=c.phase;
                unsigned error=command(&c,f,now,down);
                if(sent==WIRE_LEN){
                    Frame reply={(uint8_t)(0x80u|f.op),f.seq,c.token,
                        (uint16_t)((error<<8)|c.phase),
                        (uint16_t)TIM2->CNT,(uint16_t)TIM3->CNT};
                    if(!error){
                        if(f.op==STATUS){
                            last_status=now;recent=1;
                            if(down)reply.a|=0x80u; /* live SW1, even while armed */
                        }
                        else if(f.op==STOP)reply.token=(uint16_t)before;
                        else if(f.op==MENU){
                            page=f.a;mode=f.b;pwm=f.c;menu_at=now;
                            reply.token=0xb305u;reply.a=button_mask(GPIOD->IDR);
                            reply.b=page;reply.c=pwm;
                        }
                        else if(f.op==BUTTONS){
                            reply.token=0xb304u;reply.a=button_mask(GPIOD->IDR);
                            reply.b=0;reply.c=0;
                        }
                        else if(f.op==REFS){reply.b=c.last_us[0];reply.c=c.last_us[1];}
                        else if(f.op==AB_LEFT || f.op==AB_RIGHT){
                            const EdgeLog *e=&edges[f.op==AB_RIGHT];
                            reply.token=(uint16_t)(0xab00u|e->prev);
                            reply.a=e->both;reply.b=e->a;reply.c=e->b;
                        }
                        else if(f.op==AB_SOFT){
                            reply.token=0xab10u;
                            reply.a=(uint16_t)(enc_fault(TIM2,0,0x11)|(enc_fault(TIM3,6,0x22)<<4));
                            reply.b=edges[0].soft;reply.c=edges[1].soft;
                        }
                        else if(f.op==INFO){reply.token=BENCH_SIGNATURE;reply.b=BENCH_VERSION;reply.c=BENCH_CAPS;}
                        else if(f.op==DIAG){
                            reply.token=(uint16_t)((down?0x8000u:0u)|(overruns&0x7fffu));
                            reply.a=line_errors;reply.b=drops;reply.c=rejected;
                        }
                        else if(f.op==GYRO || f.op==ACCEL){
                            int16_t axis[3]={0};
                            unsigned age=imu_sample(now,axis,f.op==ACCEL);
                            if(age>=0x8000u)reply.token=0;
                            else reply.token=(uint16_t)(0x8000u|age);
                            reply.a=(uint16_t)axis[0];reply.b=(uint16_t)axis[1];reply.c=(uint16_t)axis[2];
                        }
                        else if(f.op==BOARD_TIME){reply.b=(uint16_t)now;reply.c=(uint16_t)(now>>16);}
                    }
                    encode(tx,reply);sent=0;
                }
            }
        }
        if(rx_fault || (sw1_down() && (c.phase==ARMED || c.phase==RUNNING)))
            abort_outputs(&c);
        apply(c.out);
        if(sent<WIRE_LEN&&(USART1->SR&USART_SR_TXE))USART1->DR=tx[sent++];
        if(head==tail && sent==WIRE_LEN){
            if(rx.used && ticks-rx.last>20u)rx.used=0;
            if(!rx.used){
                imu_tick(now);
                if(now-last_status>=500u)recent=0;
                if(now-menu_at>=600u && (page<7 || !recent))page=0;
                if(head==tail && !rx_fault)
                    ips200_tick(now,(PanelData){TIM2->CNT,TIM3->CNT,
                        (uint16_t)(overruns+line_errors+drops+rejected),c.phase,down,recent,page,mode,pwm});
            }
        }
        IWDG->KR=0xaaaau;
    }
}
