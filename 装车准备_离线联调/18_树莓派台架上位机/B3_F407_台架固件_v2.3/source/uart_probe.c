/* Standalone F407 diagnostic, no bench protocol, no actuator enable. */
#include "stm32f407xx.h"
void __libc_init_array(void){}
/* Non-intrusive SWD inspection. Order: magic, ms, RX bytes, UART errors,
   rising/falling transitions, current PA10 level, complete lines, last byte. */
volatile uint32_t probe[8];
static void off(GPIO_TypeDef *port,unsigned pin){
    port->BSRR=1u<<(pin+16);
    port->MODER=(port->MODER&~(3u<<(pin*2)))|(1u<<(pin*2));
}
static unsigned level(void){return (GPIOA->IDR>>10)&1u;}
static void sample(void){
    unsigned v=level();
    if(v!=probe[5]){probe[4]++;probe[5]=v;}
    uint32_t sr=USART1->SR;
    if(sr&(USART_SR_RXNE|USART_SR_ORE|USART_SR_NE|USART_SR_FE|USART_SR_PE)){
        uint8_t b=USART1->DR;
        if(sr&(USART_SR_ORE|USART_SR_NE|USART_SR_FE|USART_SR_PE))probe[3]++;
        else {probe[2]++;probe[7]=b;}
    }
}
static void put(char c){
    while(!(USART1->SR&USART_SR_TXE))sample();
    USART1->DR=(uint8_t)c;
}
static void word(const char *p){while(*p)put(*p++);}
static void number(unsigned v){
    char buf[10];unsigned i=0;
    do{buf[i++]=(char)('0'+v%10);v/=10;}while(v);
    while(i)put(buf[--i]);
}
int main(void){
    RCC->AHB1ENR|=RCC_AHB1ENR_GPIOAEN|RCC_AHB1ENR_GPIOBEN|RCC_AHB1ENR_GPIOCEN;
    (void)RCC->AHB1ENR;
    for(unsigned i=6;i<=9;i++)off(GPIOB,i);
    off(GPIOC,6);off(GPIOC,7);
    RCC->APB2ENR|=RCC_APB2ENR_USART1EN;
    (void)RCC->APB2ENR;
    GPIOA->PUPDR=(GPIOA->PUPDR&~(15u<<18))|(5u<<18);
    GPIOA->AFR[1]=(GPIOA->AFR[1]&~0xff0u)|0x770u;
    GPIOA->MODER=(GPIOA->MODER&~(15u<<18))|(10u<<18);
    USART1->BRR=139;
    USART1->CR1=USART_CR1_UE|USART_CR1_TE|USART_CR1_RE;
    probe[0]=0x42334447u;probe[5]=level();
    SysTick->LOAD=15999;SysTick->VAL=0;
    SysTick->CTRL=SysTick_CTRL_ENABLE_Msk|SysTick_CTRL_CLKSOURCE_Msk;
    unsigned next=500;
    for(;;){
        sample();
        if(SysTick->CTRL&SysTick_CTRL_COUNTFLAG_Msk)probe[1]++;
        if(probe[1]==next){
            next+=500;
            word("B3TEST PA10=");number(probe[5]);
            word(" EDGE=");number(probe[4]);
            word(" RX=");number(probe[2]);
            word(" ERR=");number(probe[3]);word("\r\n");
            probe[6]++;
        }
    }
}
