/* B3 wiring drawing: SPI2 PB12 CS, PB13 SCK, PB14 MISO, PB15 MOSI.
 * TDK DS-000577 rev1.0: sections 9, 16, 17.17, 17.21, 17.24, 17.27, 17.79.
 * One optional sensor; missing or stale is not 0 deg/s, and never authorizes motion.
 */
#include "stm32f407xx.h"
#include "imu.h"

enum { ACC_X=0, ACC_CFG=0x1b, REG_PWR=0x10, INT_EN=0x16, INT_STATUS=0x19, CFG=0x1c, WHO=0x72,
    DATA_READY=4, ICM45686=0xe9 };
static uint32_t next_at,last_sample, settle_at;
static int16_t xyz[6];
static unsigned state,has_sample,miss;
static void pin(unsigned i,unsigned mode,unsigned pull,unsigned af){
    GPIOB->PUPDR=(GPIOB->PUPDR&~(3u<<(2*i)))|(pull<<(2*i));
    if(mode==2){unsigned shift=(i%8u)*4u;
        GPIOB->AFR[i/8]=(GPIOB->AFR[i/8]&~(15u<<shift))|(af<<shift);}
    GPIOB->MODER=(GPIOB->MODER&~(3u<<(2*i)))|(mode<<(2*i));
}
void imu_spi_init(void){
    GPIOB->BSRR=1u<<12;
    pin(12,1,1,0);
    pin(13,2,0,5);pin(14,2,1,5);pin(15,2,0,5);
    RCC->APB1ENR|=RCC_APB1ENR_SPI2EN;
    (void)RCC->APB1ENR;
    /* Mode 0, 4-wire, manual CS, 4 MHz APB1 / 4, 8-bit, MSB first. */
    SPI2->CR1=SPI_CR1_MSTR|SPI_CR1_SSM|SPI_CR1_SSI|SPI_CR1_BR_0;
    SPI2->CR1|=SPI_CR1_SPE;
    next_at=35;
}
static int flag(unsigned bit,int high){
    for(unsigned i=0;i<64;i++)if(((SPI2->SR&bit)!=0)==high)return 1;
    return 0;
}
static int xfer(uint8_t tx,uint8_t *rx){
    if(!flag(SPI_SR_TXE,1))return 0;
    *(volatile uint8_t *)&SPI2->DR=tx;
    if(!flag(SPI_SR_RXNE,1))return 0;
    *rx=*(volatile uint8_t *)&SPI2->DR;
    return 1;
}
static int transact(unsigned reg,uint8_t *buf,unsigned n,int read){
    uint8_t r;
    GPIOB->BSRR=1u<<28;
    int ok=xfer((uint8_t)(reg|(read?0x80u:0)),&r);
    for(unsigned i=0;ok&&i<n;i++){
        ok=xfer(read?0:buf[i],&r);
        if(ok&&read)buf[i]=r;
    }
    ok=flag(SPI_SR_BSY,0)&&ok;
    GPIOB->BSRR=1u<<12;
    return ok;
}
static int wr(unsigned reg,uint8_t val){return transact(reg,&val,1,0);}
static int rd(unsigned reg,uint8_t *v){return transact(reg,v,1,1);}
static int16_t si(uint8_t lo,uint8_t hi){
    unsigned n=lo|((unsigned)hi<<8);
    return (int16_t)(n>32767u?(int)n-65536:(int)n);
}
void imu_tick(uint32_t now){
    if((int32_t)(now-next_at)<0)return;
    if(!state){
        uint8_t who=0,config=0;
        /* Default sensor register order is little-endian (DS-000577 §16).
           No pitch/yaw inference; mounting axes and bias require calibration. */
        next_at=now+500;
        if(!rd(WHO,&who)||who!=ICM45686 || !wr(REG_PWR,0) || !wr(CFG,0x39)
           || !rd(CFG,&config)||config!=0x39 || !wr(ACC_CFG,0x39)
           || !rd(ACC_CFG,&config)||config!=0x39 || !wr(INT_EN,DATA_READY)
           || !wr(REG_PWR,0x0f))return;
        state=1;miss=0;settle_at=now;next_at=now+70;
        return;
    }
    next_at=now+5;
    if(now-settle_at<65)return;
    uint8_t s=0;
    if(!rd(INT_STATUS,&s)||s==0xffu || !(s&DATA_READY)){
        if(++miss>40u){state=0;has_sample=0;next_at=now+500;}
        return;
    }
    /* 100 Hz, +/-4 g and +/-500 dps. Burst from ACCEL_DATA_X1_UI. */
    uint8_t b[12];
    if(!transact(ACC_X,b,12,1))return;
    int16_t raw[6];
    for(unsigned i=0;i<6;i++){
        raw[i]=si(b[i*2],b[i*2+1]);
        if(raw[i]==INT16_MIN)return;
    }
    for(unsigned i=0;i<6;i++)xyz[i]=raw[i];
    has_sample=1;last_sample=now;miss=0;
}
unsigned imu_sample(uint32_t now,int16_t out[3],int accel){
    if(!has_sample || now-last_sample>200u)return 0xffffu;
    for(unsigned i=0;i<3;i++)out[i]=xyz[i+(accel?0:3)];
    return now-last_sample;
}
