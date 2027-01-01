"""Native TIM8 register model. No hardware, motion or power assumptions."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parent
main = (root / 'main.c').read_text(encoding='utf8')


def routine(name):
    # Compile the real register writes with a small fake timer instead of CMSIS.
    start = main.index('static void ' + name + '(')
    return main[start:main.index('\n}', start) + 2] + '\n'


model = r'''
#include "control.h"
#include <assert.h>
#include <stdio.h>
typedef struct {
    uint32_t CR1,CCER,PSC,ARR,CCR1,CCR2,CCMR1,EGR,SR,BDTR;
} TIM_TypeDef;
enum {
    TIM_CCMR1_OC1PE=1u<<3, TIM_CCMR1_OC2PE=1u<<11, TIM_EGR_UG=1u,
    TIM_CCER_CC1E=1u, TIM_CCER_CC2E=1u<<4, TIM_BDTR_MOE=1u<<15, TIM_CR1_CEN=1u
};
static TIM_TypeDef timer8,timer4;
#define TIM8 (&timer8)
#define TIM4 (&timer4)
static void wheel(volatile uint32_t *reg,unsigned pin,int x){
    (void)reg;(void)pin;assert(!x);
}
''' + routine('pwm') + routine('apply') + r'''
int main(void){
    pwm(TIM8,15,20000,1);
    assert(TIM8->PSC==15 && TIM8->ARR==19999);
    assert(TIM8->CCMR1==0x6868u); /* both PWM1, compare preload enabled */
    TIM8->EGR=0; /* initialization UG consumed */
    const unsigned widths[2][5]={{500,1472,1500,1528,2500},{1000,1450,1500,1550,2000}};
    for(unsigned i=0;i<2;i++)for(unsigned j=0;j<5;j++){
        const unsigned us=widths[i][j];
        for(unsigned cnt=0;cnt<=TIM8->ARR;cnt++){
            apply((Outputs){0,0,i?0:us,i?us:0});
            assert(!TIM8->EGR && !(i?TIM8->CCR1:TIM8->CCR2));
            /* Natural overflow transfers the requested width. A forced
               update during the high interval would latch zero early. */
            unsigned active=i?TIM8->CCR2:TIM8->CCR1;
            apply((Outputs){0});
            assert(!TIM8->CCR1 && !TIM8->CCR2);
            unsigned pulse=(TIM8->EGR&TIM_EGR_UG) && cnt<active ? cnt:active;
            assert(pulse==us);
        }
    }
    puts("TIM8 register model PASS: both channels, ten widths, all 20000 stop phases.");
}
'''

if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / 'test_pwm'
        subprocess.run(['cc','-Wall','-Wextra','-Werror','-std=c11','-I',root,
                        '-x','c','-','-o',exe],input=model,text=True,check=True)
        subprocess.run([exe],check=True)
