"""No ROS, serial device or actuator access."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/b3_robot/b3_robot'))
from motion import run, TARGETS


class Sim:
    IDLE,SW_STOP,ARMED,RUNNING,DONE,ABORTED = range(6)
    STATUS,STOP,PREP,DUAL,KEEP = range(16,21)
    DUAL=0x2a
    VERSION = 515
    signed=staticmethod(lambda x:x)
    def frame(self,op):
        assert op==0x1b
        self.wait(.006)
        return 0x8001,0,0,8192

    key = False
    phase = IDLE
    t = yaw = rate = speed = 0.
    def __init__(self, fault=''):
        self.fault = fault
        self.moves = []
        self.beats = 0

    def version(self):
        pass

    def wait(self, dt):
        while dt > 0:
            step = min(dt,.002)
            if self.phase==self.RUNNING:
                assert self.t-self.beat < .15
            self.rate += (self.speed-self.rate)*step/.05
            self.yaw += self.rate*step
            self.t += step
            dt -= step

    def exchange(self, op, token=0, a=0, b=0, c=0):
        self.wait(.006)
        if op==self.STOP:
            token=self.phase
            self.phase=self.SW_STOP if self.key else self.IDLE
            self.speed=0
        elif op==self.STATUS and self.moves and self.fault=='key':
            self.phase=self.SW_STOP
            self.key=True
        elif op==self.PREP:
            assert self.phase==self.IDLE and a==self.VERSION
            self.phase=self.ARMED
            token=11
        elif op==self.DUAL:
            assert self.phase==self.ARMED and token==11 and c==0
            l,r=[x if x<32768 else x-65536 for x in (a,b)]
            assert abs(l)==abs(r)==20
            self.moves.append((l,r))
            self.speed=2.4*(r-l)+(9 if r*l>0 else 0)
            if self.fault=='reverse':self.speed*=-1
            if self.fault=='stuck':self.speed=0
            if self.fault=='slow':self.speed=10
            self.phase=self.RUNNING
            self.beat=self.t
            self.seq=0
        elif op==self.KEEP:
            assert token==11 and self.phase==self.RUNNING and a==self.seq+1
            assert 20<=b<=70 and 20<=c<=70
            if self.moves[0]==(20,20):
                self.moves.append((b,c))
                self.speed=2.4*(c-b)+9
            self.seq=a
            self.beats+=1
            self.beat=self.t
        return self.phase,token,0,0

    def gyro(self):
        self.wait(.007)
        if self.moves and self.fault=='link':
            raise OSError('link')
        y=0.
        if self.fault=='bump' and self.moves:
            y=15 if self.t<5.35 else -15 if self.t>7.84 else 0
        return [0,y,self.rate+.12], 35 if self.moves and self.fault=='age' else 1


def test(target, fault=''):
    s=Sim(fault)
    try:
        yaw=run(s,s,target,lambda *_: None,lambda: fault=='cancel' and bool(s.moves),
                [],lambda:s.t,s.wait,mode=fault)
    except (ValueError,OSError) as exc:
        if not fault:raise
        assert fault not in ("imu","bump") and len(s.moves)==1
        print(fault, str(exc))
    else:
        if fault=='imu':
            assert not s.moves
            return
        if fault=='bump':
            print("bump peak",max(max(m) for m in s.moves),s.moves[-1]);assert max(max(m) for m in s.moves)==70
            assert min(s.moves[-1])==20
            return
        assert not fault and abs(yaw-target)<5 and s.beats
        if not target:assert any(l>r for l,r in s.moves)
        print(f'target={target} yaw={yaw:.2f} PWM={sorted(set(s.moves))}')
    assert s.phase in (s.IDLE,s.SW_STOP) and s.speed==0


class SerialTiming(Sim):
    # 10.8 ms for paced STATUS and GYRO, 6.8 ms for unpaced ACCEL.
    # Three full queries each cycle previously yielded about 35 Hz.
    def __init__(self,delay):
        super().__init__('imu')
        self.delay=delay
        self.nacc=self.ngyro=0
    def exchange(self,*args):
        self.wait(self.delay-.006)
        return super().exchange(*args)
    def frame(self,op):
        self.nacc+=1
        self.wait(.0008)
        return super().frame(op)
    def gyro(self):
        self.ngyro+=1
        self.wait(self.delay-.007)
        return super().gyro()


for delay in (.0108,.0135):
    sim=SerialTiming(delay)
    try:
        run(sim,sim,0,lambda *_:None,lambda:False,[],lambda:sim.t,sim.wait,mode='imu')
    except ValueError as e:
        assert delay==.0135 and 'IMU_RATE_LOW' in str(e),e
    else:
        assert delay==.0108 and sim.ngyro>=201 and 35<=sim.nacc<=60
    assert not sim.moves
test(0,"imu")
test(0,"bump")
for target in set(TARGETS.values()):test(target)
for fault in ('key','link','cancel','age','reverse','stuck','slow'):test(90,fault)
print('B3_MOTION_SIM_OK')
