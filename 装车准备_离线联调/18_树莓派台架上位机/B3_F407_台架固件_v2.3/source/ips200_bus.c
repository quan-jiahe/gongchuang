/* U5, SPI only. PC10/PC12 = SPI3 SCK/MOSI AF6, no MISO.
 * PA8 = RST, PB11 = D/C, PB10 = CS, PC4 = BLK via R3.
 * GPIO clocks were already enabled by main. Do not touch SPI2 (IMU).
 */
#include "stm32f407xx.h"
#include "ips200_bus.h"

enum { RST=8, DC=11, CS=10, BLK=4 };
static void output(GPIO_TypeDef *port, unsigned pin, int high){
    port->BSRR=1u<<(pin+(high?0u:16u));
    port->MODER=(port->MODER & ~(3u<<(pin*2))) | (1u<<(pin*2));
}
static void spi_pin(unsigned pin){
    unsigned shift=4u*(pin-8u);
    GPIOC->AFR[1]=(GPIOC->AFR[1]&~(15u<<shift))|(6u<<shift);
    GPIOC->OSPEEDR=(GPIOC->OSPEEDR&~(3u<<(2*pin)))|(2u<<(2*pin));
    GPIOC->MODER=(GPIOC->MODER&~(3u<<(2*pin)))|(2u<<(2*pin));
}
void panel_bus_init(void){
    output(GPIOB,CS,1);
    output(GPIOB,DC,1);
    output(GPIOA,RST,0);
    output(GPIOC,BLK,1);
    RCC->APB1ENR|=RCC_APB1ENR_SPI3EN;
    (void)RCC->APB1ENR;
    /* Mode 0, MSB first, 8 bits. APB1 16 MHz / 4, transmit only. */
    SPI3->CR1=SPI_CR1_MSTR|SPI_CR1_SSM|SPI_CR1_SSI|SPI_CR1_BR_0|
               SPI_CR1_BIDIMODE|SPI_CR1_BIDIOE;
    spi_pin(10);spi_pin(12);
    SPI3->CR1|=SPI_CR1_SPE;
}
void panel_release_reset(void){GPIOA->BSRR=1u<<RST;}
void panel_deselect(void){GPIOB->BSRR=1u<<CS;}

/* Bounded waits. Never mask interrupts or service the watchdog here. */
static int wait_sr(uint32_t mask,uint32_t value){
    for(unsigned i=0;i<64u;i++)if((SPI3->SR&mask)==value)return 1;
    return 0;
}
static int write_bytes(const uint8_t *p,unsigned count){
    for(unsigned i=0;i<count;i++){
        if(!wait_sr(SPI_SR_TXE,SPI_SR_TXE))return 0;
        *(volatile uint8_t *)&SPI3->DR=p[i];
    }
    /* Never switch D/C or CS before the last bit left MOSI. */
    return wait_sr(SPI_SR_TXE|SPI_SR_BSY,SPI_SR_TXE);
}
int panel_command(uint8_t cmd,const uint8_t *args,unsigned count){
    GPIOB->BSRR=1u<<(CS+16u);
    GPIOB->BSRR=1u<<(DC+16u);
    if(!write_bytes(&cmd,1))return 0;
    GPIOB->BSRR=1u<<DC;
    return !count || write_bytes(args,count);
}
int panel_pixels(const uint8_t *bytes,unsigned count){
    return write_bytes(bytes,count);
}
