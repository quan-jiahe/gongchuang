"""Physical UART untouched: reads/writes only a Linux pseudoterminal."""
from contextlib import contextmanager
import os
import pty
import select
import sys
import threading
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import wire as w
from service import Hub,validated

class Peer:
    def __init__(self,mode):
        self.mode=mode;self.stop=threading.Event();self.buf=bytearray()
        self.count={};self.block=False;self.wrong=False;self.n=0
        self.master,self.slave=pty.openpty()
    def serve(self):
        while not self.stop.is_set():
            if not select.select([self.master],[],[],.02)[0]:continue
            raw=os.read(self.master,256)
            self.buf.extend(raw)
            while len(self.buf)>=w.N:
                frame=bytes(self.buf[:w.N]);del self.buf[:w.N]
                op,seq,tok,a,b,c=w.dec(frame)
                self.count[op]=self.count.get(op,0)+1
                if self.block:continue
                if self.mode=='isolated' and op==w.STATUS and self.count[op]%10==0:continue
                if op in (w.BOARD_TIME,w.GYRO) and self.count[op]%3==1 and self.mode=='drop':continue
                self.n+=1
                if op==w.INFO:params=(0xb307,0,0x0301 if self.wrong else 0x0203,127)
                elif op==w.REFS:params=(0,0,0,0)
                elif op==w.DIAG:params=(0x8002,3,4,5)
                elif op==w.GYRO:params=(0x8002,100,200,300)
                elif op==w.BOARD_TIME:
                    dt=int(time.monotonic()*1000)&0xffffffff
                    params=(0,0,dt&65535,dt>>16)
                else:params=(0,0,self.n&65535,(self.n*2)&65535)
                body=w.enc(op|0x80,seq,*params)
                if self.mode=='drop':
                    body=b'junk'+w.enc(op|0x80,(seq-1)&65535,*params)+body
                    for cut in (body[:11],body[11:27],body[27:]):
                        os.write(self.master,cut);time.sleep(.001)
                else:os.write(self.master,body)
    @contextmanager
    def line(self):
        t=threading.Thread(target=self.serve)
        try:
            with w.line(os.ttyname(self.slave),sim=True) as link:
                t.start();yield link
        finally:
            self.stop.set();t.join(1);os.close(self.master);os.close(self.slave)
def observe(h,sec):
    st=[];until=time.monotonic()+sec
    while time.monotonic()<until:
        s=h.state();st.append((s['up'],s.get('link_state','legacy'),s['fw']));time.sleep(.006)
    return st

def main():
    cfg=validated(ROOT/'config.example.json')
    peer=Peer('isolated')
    with peer.line() as link:
        hub=Hub(link,cfg)
        for i in range(100):
            hub.poll()
            assert hub.online()
            time.sleep(.012)
        stats=hub.state()['serial_stats']
        assert stats['retry_ok']==stats['silent_timeout']==11,stats
        assert stats['status_ok']==100 and not stats['recovery']
        assert peer.count[w.INFO]==1 and peer.count[w.STATUS]==111
        assert not set(peer.count).difference((w.INFO,w.STATUS,w.REFS,w.DIAG,w.GYRO,w.BOARD_TIME))
        print('PTY: 111 STATUS requests, 11 isolated drops, 100 successful polls, no re-handshake or actuator commands.')
    peer=Peer('drop')
    with peer.line() as link:
        h=Hub(link,cfg)
        worker=h.spawn()
        try:
            records=observe(h,2.45)
            tr=[x for i,x in enumerate(records) if not i or x!=records[i-1]]
            print('observed transitions',tr,flush=True)
            good=[x for x in records if x[0]]
            assert good and all(x[0] for x in records[records.index(good[0]):]),tr
            assert peer.count[w.INFO]==1 and peer.count[w.STATUS]>=15,peer.count
            assert h.state()['serial_stats']['aux_fail']>=2
            assert h.state()['mcu']==dict(sw1_down=True,overrun=2,line_error=3,rx_drop=4,rejected=5)
            peer.block=True
            cut=observe(h,.72)
            assert any(not up and label in ('timeout','recovering') and fw=='2.3' for up,label,fw in cut),cut
            peer.block=False
            fix=observe(h,1.35)
            assert any(x[0] for x in fix),fix
            peer.block=True;observe(h,.43)
            peer.wrong=True;peer.block=False
            bad=observe(h,.75)
            assert any(not up and label=='mismatch' for up,label,_ in bad),bad
            print('PASS: stable STATUS through split/coalesced/stale seq and dropped auxiliary frames; disconnection detected, recovery requires INFO+STATUS, incompatible image refused')
        finally:h.cut.set();worker.join(.7)
if __name__=='__main__':main()
