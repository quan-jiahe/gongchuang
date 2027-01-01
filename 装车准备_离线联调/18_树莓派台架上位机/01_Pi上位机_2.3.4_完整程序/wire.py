"""Dedicated bench V2 binary contract over Linux 3.3V USART1, no pip dependency."""
import binascii
from contextlib import contextmanager
import os
import re
import secrets
import select
import stat
import struct
import sys
import time

MAGIC=b'\xb6\x49'
N=30
STATUS,STOP,PREP,INFO,GYRO,BOARD_TIME,DIAG=range(0x10,0x17)
DUAL,KEEP,PC6_ANGLE,PC7_ANGLE=range(0x26,0x2a)
REFS=0x17
VERSION=0x0203
IDLE,SW_STOP,ARMED,RUNNING,DONE,ABORTED=range(6)
PHASE=('空闲','SW1 停机','可发本次命令','动作中','已结束','已中止')
ERR={1:'参数错误',2:'操作票据无效或已过期',3:'SW1 (PD3) 已按下，请先松开',4:'已有动作或授权'}
class Fault(RuntimeError):pass
class FirmwareMismatch(Fault):pass
class NoReply(Fault):
    def __init__(self,op,received=0):
        super().__init__(f'命令 0x{op:02X} 无有效回包，本次收到 {received} 字节')
        self.op=op
        self.received=received

def enc(op,seq,token=0,a=0,b=0,c=0):
    p=struct.pack('<BBHHHHH',1,op,seq,token,a,b,c)
    return MAGIC+(p+struct.pack('<H',binascii.crc_hqx(p,0xffff))).hex().encode('ascii')

def dec(raw):
    if len(raw)!=N or raw[:4]!=MAGIC+b'01':
        raise Fault('帧界错误')
    try:
        p=binascii.unhexlify(raw[2:])
    except (binascii.Error,ValueError) as ex:
        raise Fault('编码错误') from ex
    if binascii.crc_hqx(p[:12],0xffff)!=int.from_bytes(p[12:],'little'):
        raise Fault('CRC 校验失败')
    return struct.unpack('<BBHHHHH',p[:12])[1:]

def signed(v):
    return v-65536 if v>=32768 else v

@contextmanager
def line(path,*,sim=False):
    if not sys.platform.startswith('linux'):
        raise Fault('真实 UART 需要 Raspberry Pi OS；请使用 --demo 预览')
    import fcntl
    import termios
    real=os.path.realpath(path)
    names=r'/dev/pts/\d+' if sim else r'/dev/(ttyAMA|ttyACM|ttyUSB|ttyS)\d+'
    if not re.fullmatch(names,real) or not stat.S_ISCHR(os.stat(real).st_mode):
        raise Fault('指定的串口不是已核对的 Linux 字符设备')
    if not sim:
        with open('/proc/consoles',encoding='ascii') as consoles:
            if any(row.split()[0]==os.path.basename(real) for row in consoles if row.strip()):
                raise Fault(f'{real} 是 Linux 控制台，先关闭串口登录/控制台再试')
    fd=os.open(real,os.O_RDWR|os.O_NONBLOCK|os.O_NOCTTY)
    orig=None
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.ioctl(fd,termios.TIOCEXCL)
        orig=termios.tcgetattr(fd);raw=termios.tcgetattr(fd)
        raw[:6]=[0,0,termios.CS8|termios.CREAD|termios.CLOCAL,0,termios.B115200,termios.B115200]
        raw[6][termios.VMIN]=0;raw[6][termios.VTIME]=0
        termios.tcsetattr(fd,termios.TCSANOW,raw);termios.tcflush(fd,termios.TCIFLUSH)
        link=Serial(fd)
        link.stats['device']=real
        yield link
    finally:
        try:
            if orig is not None:
                termios.tcsetattr(fd,termios.TCSANOW,orig)
                fcntl.ioctl(fd,termios.TIOCNXCL)
        finally:os.close(fd)

class Serial:
    def __init__(self,fd):
        self.fd=fd;self.seq=secrets.randbelow(65536);self.buf=bytearray()
        self.quiet_until=0.
        self.stats={"tx_frames":0,"rx_frames":0,"last_rtt_ms":None,"max_rtt_ms":0,
                    "discard_bytes":0,"bad_frame":0,"stale_seq":0,"reply_missing":0,
                    "silent_timeout":0,"invalid_timeout":0,"rx_bytes":0}
    def frame(self,op,token=0,a=0,b=0,c=0):
        # The Pi is the only initiator. Separate back-to-back idle queries;
        # never delay STOP, KEEP or a one-shot output command for pacing.
        gap=self.quiet_until-time.monotonic()
        if op in (INFO,STATUS,GYRO,BOARD_TIME,DIAG,REFS) and gap>0:time.sleep(gap)
        self.seq=(self.seq+1)&65535
        frame=enc(op,self.seq,token,a,b,c)
        started=time.monotonic();end=started+0.095
        if not select.select([], [self.fd], [], .035)[1] or os.write(self.fd,frame)!=len(frame):
            raise OSError('串口发送未完成，不自动重发')
        self.stats['tx_frames']+=1
        received=0
        while time.monotonic()<end:
            if not select.select([self.fd],[],[],max(0,end-time.monotonic()))[0]:break
            try:d=os.read(self.fd,256)
            except BlockingIOError:continue
            if not d:raise OSError('串口读到 EOF，设备已断开')
            received+=len(d)
            self.stats["rx_bytes"]+=len(d)
            self.buf.extend(d)
            while len(self.buf)>=N:
                f=self.buf.find(MAGIC)
                if f<0:
                    keep=1 if self.buf[-1]==MAGIC[0] else 0
                    self.stats['discard_bytes']+=len(self.buf)-keep
                    del self.buf[:len(self.buf)-keep];break
                self.stats['discard_bytes']+=f
                del self.buf[:f]
                if len(self.buf)<N:break
                try:kind,seq,tok,x,y,z=dec(self.buf[:N])
                except Fault:
                    self.stats["bad_frame"]+=1;del self.buf[:1];continue
                del self.buf[:N]
                if kind==(op|128) and seq==self.seq:
                    now=time.monotonic()
                    if now>end:break
                    self.quiet_until=now+.004
                    ms=round((now-started)*1000,2)
                    self.stats['rx_frames']+=1
                    self.stats['last_rtt_ms']=ms
                    self.stats['max_rtt_ms']=max(ms,self.stats['max_rtt_ms'])
                    return tok,x,y,z
                self.stats["stale_seq"]+=1
        self.quiet_until=time.monotonic()+.010
        self.stats["reply_missing"]+=1
        self.stats["invalid_timeout" if received else "silent_timeout"]+=1
        raise NoReply(op,received)
    def exchange(self,op,*args):
        tok,x,y,z=self.frame(op,*args)
        phase=x&255;error=x>>8
        if op==STATUS:
            self.key=bool(phase&0x80)
            phase&=0x7f
        if phase>=len(PHASE):raise Fault('未知设备状态')
        if error:raise Fault(ERR.get(error,f'设备错误 {error}'))
        return phase,tok,y,z
    def version(self):
        sig,x,v,caps=self.frame(INFO)
        if sig!=0xb307 or v!=VERSION or caps!=127 or x>=len(PHASE):
            raise FirmwareMismatch('需要 F407 v2.3.3 / SW1 停机，收到不匹配的 INFO，禁止控制')
        return f'{v>>8}.{v&255}'
    def diagnostics(self):
        flags,errors,drops,rejected=self.frame(DIAG)
        return dict(sw1_down=bool(flags&0x8000),overrun=flags&0x7fff,
                    line_error=errors,rx_drop=drops,rejected=rejected)
    def gyro(self):
        valid,x,y,z=self.frame(GYRO)
        if valid&0x8000:return [round(signed(n)*500/32768,3) for n in (x,y,z)],valid&0x7fff
        return None,None
    def board_ms(self):
        _,x,lo,hi=self.frame(BOARD_TIME)
        if x>>8:raise Fault('板端时钟回包错误')
        return (hi<<16)|lo
