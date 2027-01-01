/* F407VE, 16 MHz HSI on reset. Diagnostic receiver only. No command path,
   no drive output, no TIM4/TIM8. Switch driver enables off physically. */
#include <stdint.h>
#include "stm32f407xx.h"
#include "wire.h"
/* Freestanding C only; startup already zeroes BSS and copies DATA. No constructors. */
void __libc_init_array(void){}
static volatile uint32_t ticks;
void SysTick_Handler(void){ ++ticks; }
static void af(GPIO_TypeDef *p, unsigned i,unsigned num){
  unsigned q=(i%8)*4;
  p->AFR[i/8]=(p->AFR[i/8]&~(15u<<q))|(num<<q);
  p->MODER=(p->MODER&~(3u<<(i*2)))|(2u<<(i*2));
}
static void enc(TIM_TypeDef *t){
  t->CR1=0; t->PSC=0; t->ARR=65535;
  t->CCMR1=(3u<<12)|(1u<<8)|(3u<<4)|1u; /* filtered TI2/TI1 */
  t->CCER=TIM_CCER_CC1E|TIM_CCER_CC2E;
  t->SMCR=3; t->EGR=1; t->CNT=0; t->CR1=1;
}
static void init(void){
  RCC->AHB1ENR|=RCC_AHB1ENR_GPIOAEN|RCC_AHB1ENR_GPIOBEN|RCC_AHB1ENR_GPIOCEN|RCC_AHB1ENR_GPIODEN;
  (void)RCC->AHB1ENR;
  GPIOB->BSRR=0x03c00000u; GPIOC->BSRR=0x00c00000u;
  GPIOB->MODER=(GPIOB->MODER&~0xff000u)|0x55000u;
  GPIOC->MODER=(GPIOC->MODER&~0xf000u)|0x5000u;
  GPIOD->MODER&=~(3u<<6);
  GPIOD->PUPDR=(GPIOD->PUPDR&~(3u<<6))|(1u<<6); /* SW1 / PD3 active low */
  RCC->APB1ENR|=RCC_APB1ENR_TIM2EN|RCC_APB1ENR_TIM3EN;
  RCC->APB2ENR|=RCC_APB2ENR_USART1EN;
  (void)RCC->APB2ENR;
  af(GPIOA,0,1); af(GPIOA,1,1); af(GPIOA,6,2); af(GPIOA,7,2);
  enc(TIM2); enc(TIM3);
  af(GPIOA,9,7); af(GPIOA,10,7);
  USART1->BRR=139u;
  USART1->CR1=USART_CR1_UE|USART_CR1_TE|USART_CR1_RE;
  if(SysTick_Config(16000u)!=0u){ for(;;){} }
}
int main(void){
  init();
  uint32_t last_tx=0, change=0;
  uint8_t down=1,stable=1,buttons=0; /* requires a released key before first press */
  static Receiver rx;
  char tx[32]; unsigned pos=0,len=0;
  for(;;){
    uint32_t now=ticks;
    uint8_t pin=(GPIOD->IDR & (1u<<3))?0u:1u;
    if(pin!=down){down=pin;change=now;}
    if(stable!=down && now-change>=25){
      stable=down;
      if(stable && buttons<2){buttons++; if(buttons==2)rx.fault|=64u;}
    }
    uint32_t sr=USART1->SR;
    if(sr & (USART_SR_RXNE|15u)){
      uint8_t b=(uint8_t)USART1->DR;
      if(sr&15u){rx.fault|=128u;rx.n=0;}
      else receive(&rx,b,now);
    }
    watchdog(&rx,now);
    if(pos==len && now-last_tx>=50u){
      uint8_t body[13]={2u};
      put16(body+1,rx.seq);put16(body+3,(uint16_t)TIM2->CNT);put16(body+5,(uint16_t)TIM3->CNT);
      body[7]=(uint8_t)(rx.fault|16u|(rx.seen?0:1u));
      put16(body+8,(uint16_t)now);put16(body+10,(uint16_t)(now>>16));body[12]=buttons;
      len=emit(tx,body);pos=0;last_tx=now;
    }
    if(pos<len && (sr&USART_SR_TXE))USART1->DR=(uint8_t)tx[pos++];
  }
}
