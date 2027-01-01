"""Build only. No programmer, uploader, serial port, shell or network."""
import hashlib,os,shutil,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
def build():
    p=Path.home()/'.platformio'/'packages'
    cmsis=p/'framework-stm32cubef4'/'Drivers'/'CMSIS'
    device=cmsis/'Device'/'ST'/'STM32F4xx'
    template=device/'Source'/'Templates'
    link=p/'tool-ldscripts-ststm32'/'stm32f4'/'STM32F407VETX_FLASH.ld'
    out=root/'build';out.mkdir(exist_ok=True)
    gcc=shutil.which('arm-none-eabi-gcc')
    if not gcc:raise SystemExit('Missing local arm-none-eabi-gcc')
    flags=['-mcpu=cortex-m4','-mthumb','-mfloat-abi=soft','-DSTM32F407xx','-Os',
           '-ffreestanding','-ffunction-sections','-fdata-sections','-I'+str(cmsis/'Include'),'-I'+str(device/'Include')]
    def run(*args):subprocess.run(list(map(str,args)),cwd=out,check=True)
    run(gcc,*flags,'-std=c11','-Wall','-Wextra','-Werror','-c','../diag.c','-o','diag.o')
    run(gcc,*flags,'-c',template/'system_stm32f4xx.c','-o','system.o')
    run(gcc,*flags,'-c',template/'gcc'/'startup_stm32f407xx.s','-o','startup.o')
    run(gcc,*flags,'-T',link,'-nostdlib','-Wl,--gc-sections,-Map=diagnostic.map',
        'startup.o','diag.o','system.o','-lgcc','-o','diagnostic.elf')
    run('arm-none-eabi-size','diagnostic.elf')
    run('arm-none-eabi-objcopy','-Obinary','diagnostic.elf','diagnostic.bin')
    data=(out/'diagnostic.bin').read_bytes()
    stack=int.from_bytes(data[:4],'little'); reset=int.from_bytes(data[4:8],'little')
    if stack!=0x20020000 or not 0x08000000<=reset<0x08080000 or reset%2!=1:raise ValueError('Bad vector')
    msg=f'F407VE BUILD ONLY   {len(data)} bytes  SP={stack:#x} Reset={reset:#x}\nSHA256 {hashlib.sha256(data).hexdigest()}'
    print(msg)
    (root.parent/'reports'/'cross_build.txt').write_text(msg+'\n',encoding='utf8')
if __name__=='__main__':build()
