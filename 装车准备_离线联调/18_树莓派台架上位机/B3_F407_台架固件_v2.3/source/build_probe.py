"""Build the isolated UART test only. No programmer or serial access."""
from pathlib import Path
import os, subprocess, tempfile, hashlib

src=Path(__file__).resolve().parent
cmsis=Path(os.getenv('PLATFORMIO_CORE_DIR',Path.home()/'.platformio'))/'packages/framework-stm32cubef4/Drivers/CMSIS'
dev=Path(os.getenv('CMSIS_DEVICE_F4',cmsis/'Device/ST/STM32F4xx'))
core=Path(os.getenv('CMSIS_CORE_INCLUDE',cmsis/'Include'))
template=dev/'Source/Templates'
with tempfile.TemporaryDirectory() as tmp:
    elf=Path(tmp)/'probe.elf'
    raw=Path(tmp)/'probe.bin'
    subprocess.run(['arm-none-eabi-gcc','-mcpu=cortex-m4','-mthumb','-mfloat-abi=soft',
        '-DSTM32F407xx','-Os','-ffreestanding','-Wall','-Wextra','-Werror','-nostdlib',
        '-ffunction-sections','-fdata-sections','-Wl,--gc-sections','-I'+str(core),
        '-I'+str(dev/'Include'),'-T',src/'flash.ld',template/'gcc/startup_stm32f407xx.s',
        template/'system_stm32f4xx.c',src/'uart_probe.c','-lgcc','-o',elf],check=True)
    subprocess.run(['arm-none-eabi-objcopy','-O','binary',elf,raw],check=True)
    data=raw.read_bytes()
    entry=int.from_bytes(data[4:8],'little')
    assert int.from_bytes(data[:4],'little')==0x20020000
    assert entry&1 and 0x08000000<=entry<0x08000000+len(data)
    symbols=subprocess.check_output(['arm-none-eabi-nm',elf],text=True)
    assert '20000000 B probe' in symbols and 'B3TEST'.encode() in data
    print('UART probe at 0x20000000',len(data),hashlib.sha256(data).hexdigest())
    (src.parent/'uart_probe.bin').write_bytes(data)
