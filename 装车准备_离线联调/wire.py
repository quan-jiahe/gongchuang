"""Read original 11-byte reports and package *observations only* for a passive F407.
Wire V2 does not emit byte AA, hence it cannot be parsed as the legacy AA…55 motor protocol.
"""
from binascii import crc_hqx
from pathlib import Path
import struct, sys
_local=Path(__file__).resolve().parent
# The portable observation kit contains a restricted reader. The workspace
# uses the canonical vision modules instead of a second source snapshot.
_ref=_local/'reference'
sys.path.insert(0,str(_ref if (_ref/'rescue_uart.py').is_file() else _local.parent/'板端与视觉'))
from rescue_uart import Mode, Team, Target, Report, Command, encode_report

def report(raw, mode=None):
    if len(raw)!=11 or raw[0]!=170 or raw[-1]!=85 or sum(raw[1:9])%256!=raw[9]:
        raise ValueError("v1_integrity")
    m,k,x,y,n,d=struct.unpack("<BBhhBB",raw[1:9])
    if mode is not None and m!=mode: raise ValueError("mode_mismatch")
    if m not in (1,2,3) or k not in ((0,1) if m==1 else (0,1,2,3) if m==2 else (0,4,5)):
        raise ValueError("mode_or_class")
    if not -320<=x<=320 or not 0<=y<=480 or (k and not y) or d>1 or n>40:
        raise ValueError("invalid_fields")
    if not k and (x or y): raise ValueError("neutral_not_zero")
    return Mode(m),Report(Target(k),x,y,n,bool(d))

class LegacyReader:
    """Passive log import; missing IDs/age mean these frames can never unlock delivery."""
    def __init__(self):
        self.buf=bytearray();self.bad=0
    def feed(self,data):
        self.buf.extend(data)
        while self.buf:
            i=self.buf.find(170)
            if i<0:self.buf.clear();break
            del self.buf[:i]
            if len(self.buf)<11:break
            raw=bytes(self.buf[:11])
            try: decoded=report(raw)
            except ValueError:
                self.bad+=1;del self.buf[:1];continue
            del self.buf[:11]
            yield decoded

# Binary content represented as ASCII hex. Never send raw payload. Flags 0 = observe, 1 = hold.
BODY=struct.Struct("<BHHB11sBBBB")
TELE=struct.Struct("<BHHHBIB")
def packet(prefix,payload):
    check=crc_hqx(payload,0xffff)
    return prefix+(payload+check.to_bytes(2,"big")).hex().upper().encode("ascii")+b"\n"

def unpack(data,prefix,form):
    if not data.startswith(prefix) or not data.endswith(b"\n") or len(data)!=2*(form.size+2)+2:
        raise ValueError("v2_length")
    try:b=bytes.fromhex(data[1:-1].decode("ascii"))
    except (ValueError,UnicodeError):raise ValueError("v2_hex") from None
    if len(b)!=form.size+2 or crc_hqx(b[:-2],0xffff)!=int.from_bytes(b[-2:],"big"):
        raise ValueError("v2_crc")
    if b[0]!=2:raise ValueError("v2_version")
    return form.unpack(b[:-2])

def observe(frame,hold=True):
    raw=bytes.fromhex(frame["hex"])
    _,r=report(raw,frame['mode'])
    load=frame.get('load') or ''
    if set(load)-set('GBO') or len(load)!=r.in_box:hold=True
    age=frame['ms']-frame['capture_ms']
    if age<0 or age>=200:hold=True
    return packet(b'!',BODY.pack(2,frame['seq']&65535,max(0,min(65535,age)),
             int(Team(frame['team'])),raw,load.count('G'),load.count('B'),load.count('O'),int(hold)))

def parse(data):
    _,seq,age,team,raw,g,b,o,hold=unpack(data,b'!',BODY)
    mode,r=report(raw)
    if hold>1 or (not hold and r.in_box!=g+b+o):raise ValueError('bad_status')
    return seq,age,Team(team),mode,r,'G'*g+'B'*b+'O'*o,bool(hold)

def telemetry(data):
    _,seq,left,right,status,ms,keys=unpack(data,b'@',TELE)
    return dict(seq=seq,left=left,right=right,status=status,board_ms=ms,keys=keys)
