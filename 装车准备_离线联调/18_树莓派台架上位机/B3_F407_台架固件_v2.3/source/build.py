"""Build only; requires local ARM GCC, ST CMSIS device F4 and CMSIS core."""
import hashlib,os,shutil,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
build=root/'build'
release=root.parent
packages=Path(os.getenv('PLATFORMIO_CORE_DIR',str(Path.home()/'.platformio')))/'packages'
cmsis=packages/'framework-stm32cubef4'/'Drivers'/'CMSIS'
core=Path(os.getenv('CMSIS_CORE_INCLUDE',str(cmsis/'Include')))
dev=Path(os.getenv('CMSIS_DEVICE_F4',str(cmsis/'Device'/'ST'/'STM32F4xx')))
sources=dev/'Source'/'Templates'
for f in (core/'core_cm4.h',dev/'Include'/'stm32f407xx.h',sources/'system_stm32f4xx.c'):
    if not f.is_file(): raise SystemExit(f'缺少本机 CMSIS 文件: {f}')
def tool(n):
    t='arm-none-eabi-'+n
    if p:=shutil.which(t):return p
    for x in (t,t+'.exe'):
        p=packages/'toolchain-gccarmnoneeabi'/'bin'/x
        if p.is_file():return str(p)
    raise SystemExit(f'缺少本机 {t}')
def run(n,*args):
    subprocess.run([tool(n),*map(str,args)],cwd=build,check=True)
build.mkdir(exist_ok=True)
args=['-mcpu=cortex-m4','-mthumb','-mfloat-abi=soft','-DSTM32F407xx','-Os','-ffreestanding','-fdata-sections','-ffunction-sections','-I'+str(core),'-I'+str(dev/'Include')]
for f in ('main','control','imu','ips200','ips200_bus'):
    run('gcc',*args,'-Wall','-Wextra','-Werror','-std=c11','-c','../'+f+'.c','-o',f+'.o')
run('gcc',*args,'-c',sources/'system_stm32f4xx.c','-o','system.o')
run('gcc',*args,'-c',sources/'gcc'/'startup_stm32f407xx.s','-o','startup.o')
run('gcc',*args,'-T','../flash.ld','-nostdlib','-Wl,--gc-sections,-Map=dashboard.map',
    'startup.o','system.o','main.o','control.o','imu.o','ips200.o','ips200_bus.o','-lgcc','-o','dashboard.elf')
run('size','dashboard.elf')
run('objcopy','-O','binary','dashboard.elf','dashboard.bin')
data=(build/'dashboard.bin').read_bytes()
sp=int.from_bytes(data[:4],'little');entry=int.from_bytes(data[4:8],'little')
assert sp==0x20020000 and entry&1 and 0x08000000<=entry<0x08000000+len(data)
irq=int.from_bytes(data[4*(16+37):4*(17+37)],'little')
default=int.from_bytes(data[12:16],'little')
assert irq!=default and irq&1 and 0x08000000<=irq<0x08000000+len(data)
run('objcopy','-O','ihex','dashboard.elf','dashboard.hex')
for name in ('dashboard.bin','dashboard.hex'):
    (build/name).replace(release/name)
msg=f'B3 dashboard v2.3.7-IPS200 (wire v2.3), STM32F407VET6, 0x08000000\\n{len(data)} bytes, MSP {sp:#010x}, RESET {entry:#010x}\\nSHA256 {hashlib.sha256(data).hexdigest()}\\n'.replace('\\n','\n')
(release/'SHA256.txt').write_text(msg,encoding='utf8')
print(msg)
