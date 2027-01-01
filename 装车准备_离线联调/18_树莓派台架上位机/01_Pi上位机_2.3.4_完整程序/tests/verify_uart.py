import ctypes as C
from pathlib import Path
import os
import pty
import select
import subprocess
import sys
import tempfile
import threading
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import wire as w
from service import Hub,validated
FW=ROOT.parent/'B3_F407_台架固件_v2.3/source'

BRIDGE=r'''
#include "control.h"
static Controller c; static Parser p;
void advance(unsigned ms,int key){tick(&c,ms,key);}
int left(void){return c.out.left;}
int right(void){return c.out.right;}
int pc6(void){return c.out.pc6;}
int pc7(void){return c.out.pc7;}
int serial(unsigned byte,unsigned ms,int key,uint8_t *out){
    Frame f;if(feed(&p,byte,ms,&f)!=1)return 0;
    unsigned prior=c.phase;
    unsigned e=command(&c,f,ms,key);
    Frame r={(uint8_t)(128u|f.op),f.seq,c.token,(uint16_t)((e<<8)|c.phase),123,456};
    if(!e && f.op==STATUS && key)r.a|=0x80;
    if(!e && f.op==REFS){r.b=c.last_us[0];r.c=c.last_us[1];}
    if(!e && f.op==STOP)r.token=prior;
    if(!e && f.op==INFO){r.token=BENCH_SIGNATURE;r.b=BENCH_VERSION;r.c=BENCH_CAPS;}
    if(!e && f.op==GYRO){r.token=0x8005;r.a=(uint16_t)-100;r.b=1000;r.c=(uint16_t)-1000;}
    if(!e && f.op==BOARD_TIME){r.b=(uint16_t)ms;r.c=(uint16_t)(ms>>16);}
    encode(out,r);return WIRE_LEN;
}
'''
def thread(fw,master,key,halt,err):
    t0=time.monotonic();tx=(C.c_ubyte*w.N)()
    try:
        while not halt.is_set():
            n=round((time.monotonic()-t0)*1000)
            fw.advance(n,key.is_set())
            if select.select([master],[],[],.002)[0]:
                for b in os.read(master,100):
                    if fw.serial(b,n,key.is_set(),tx):os.write(master,bytes(tx))
    except BaseException as e:err.append(e)

def test():
    with tempfile.TemporaryDirectory() as d:
        d=Path(d);c=d/'b.c';so=d/'bench.so';c.write_text(BRIDGE)
        subprocess.run(['cc','-shared','-fPIC','-Wall','-Wextra','-Werror','-I',str(FW),
                        str(c),str(FW/'control.c'),'-o',str(so)],check=True)
        fw=C.CDLL(str(so));master,sl=pty.openpty();path=os.ttyname(sl)
        errors=[];key=threading.Event();halt=threading.Event()
        t=threading.Thread(target=thread,args=(fw,master,key,halt,errors))
        try:
            with w.line(path,sim=True) as link:
                t.start()
                assert link.version()=='2.3'
                assert link.gyro()==([-1.526,15.259,-15.259],5)
                assert link.exchange(w.STATUS)[2:]==(123,456)
                assert link.board_ms()>=0
                def arm():
                    phase,token,*_=link.exchange(w.PREP,0,w.VERSION)
                    assert phase==w.ARMED and token and not link.key
                    return token
                token=arm()
                link.exchange(w.DUAL,token,10,(-10)&65535,0)
                time.sleep(.04)
                assert fw.left()==10 and fw.right()==-10
                link.exchange(w.KEEP,token,1,0,0)
                time.sleep(.17)
                assert link.exchange(w.STATUS)[0]==w.ABORTED and fw.left()==0 and fw.right()==0
                for op,val,select_other in ((w.PC6_ANGLE,1518,fw.pc7),(w.PC7_ANGLE,1485,fw.pc6)):
                    link.exchange(op,arm(),1500,1500,0)
                    time.sleep(.03)
                    assert link.exchange(w.STOP)[:2]==(w.IDLE,w.RUNNING)
                    token=arm()
                    link.exchange(op,token,1500,val,0)
                    for n in range(1,9):
                        time.sleep(.05)
                        link.exchange(w.KEEP,token,n)
                    out=fw.pc6 if op==w.PC6_ANGLE else fw.pc7
                    assert out()==val and select_other()==0
                    key.set();time.sleep(.035)
                    assert out()==0 and link.exchange(w.STATUS)[0]==w.SW_STOP and link.key
                    key.clear();time.sleep(.02)
                    assert link.exchange(w.STATUS)[0]==w.ABORTED and not link.key
                assert link.exchange(w.REFS)[2:]==(1518,1485)
                assert link.exchange(w.STOP)[0]==w.IDLE
                # End-to-end: the real Pi hub and serial framing talk to the
                # compiled control.c across the PTY, without any MockBoard.
                hub=Hub(link,validated(ROOT/'config_demo.json'),True)
                hub.poll()
                assert hub.online() and hub.refs==[1518,1485]
                ticket=hub.permit()['ticket']
                hub.action(dict(ticket=ticket,kind='drive',direction='forward',pwm=10))
                for _ in range(32):
                    time.sleep(.05)
                    hub.poll()
                    assert not hub.keep(dict(ticket=ticket))['done']
                    assert (fw.left(),fw.right())==(10,10)
                hub.stop()
                assert hub.last['valid'] and hub.last['duration_ms']>1500
                assert (fw.left(),fw.right())==(0,0)
                ticket=hub.permit()['ticket']
                hub.action(dict(ticket=ticket,kind='servo',role='gate',ref_us=1518,deg=185))
                for _ in range(9):
                    time.sleep(.05)
                    hub.keep(dict(ticket=ticket))
                    hub.poll()
                assert fw.pc6()==1528 and fw.pc7()==0
                key.set();time.sleep(.03);hub.poll()
                assert fw.pc6()==0 and not hub.last['valid'] and not hub.active
                key.clear();time.sleep(.02);hub.poll()
                assert not hub.active and fw.pc6()==0
        finally:
            halt.set()
            if t.ident:t.join()
            os.close(master);os.close(sl)
        assert not errors,errors
    print('PTY PASS: firmware v2.3, counter/gyro scaling, live dual watchdog cut, SW1 (PD3) cut at both servo channels, STOP, Hub + C held drive and gate')
if __name__=='__main__':test()
