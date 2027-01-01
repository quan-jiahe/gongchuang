"""Only the ROS executor calls this adapter. Hub serializes with the web server."""
import math
import time
from .poses import FLAT, OPEN, DOWN, FRONT

POSES={'gate_flat':('gate',FLAT),'gate_open':('gate',OPEN),
       'look_down':('gimbal',DOWN),'look_forward':('gimbal',FRONT)}

def wheels(left,right):
    if not all(math.isfinite(v) and (v==0 or 4<=abs(v)<=20 and int(v)==v)
               for v in (left,right)):
        raise ValueError('PWM 必须为 0 或 ±4…20 的整数')
    if not left and not right:return None
    if not left or not right:
        v=left or right
        return dict(kind='wheel',side='left' if left else 'right',
                    direction='positive' if v>0 else 'negative',pwm=int(abs(v)))
    if abs(left)!=abs(right):raise ValueError('当前固件接口仅支持两轮等幅或单轮')
    direction=('forward' if left>0 else 'back') if left==right else ('left' if left<0 else 'right')
    return dict(kind='drive',direction=direction,pwm=int(abs(left)))

class Control:
    def __init__(self,hub,clock=time.monotonic):
        self.hub=hub
        self.clock=clock
        self.reset()

    def reset(self):
        self.ticket=None
        self.move=None
        self.until=0.
        self.armed=False
        self.last_stamp=0

    def stop(self):
        self.reset()
        return self.hub.stop()['text']

    def check(self):
        d=self.hub.state()
        if not d['control'] or not d['up'] or d['sw1_down'] or d['link_state']!='ready':
            raise ValueError('控制未开放、掉线或 SW1 停机')
        return d

    def arm(self):
        d=self.check()
        if self.ticket or d['phase'] not in (0,4,5):raise ValueError('请先停止动作')
        self.armed=True
        self.epoch=self.hub.epoch
        self.phase=d['phase']
        self.last_stamp=time.time_ns()
        self.until=self.clock()+5.
        return '已就绪，5 秒内启动一次动作'

    def start(self,data):
        if not self.armed or self.clock()>=self.until:raise ValueError('请先调用 /b3/arm')
        self.armed=False
        with self.hub.lock:
            if self.check()['phase']!=self.phase or self.epoch!=self.hub.epoch:
                raise ValueError('授权后状态变化，请重新确认')
            ticket=self.hub.permit()['ticket']
            try:result=self.hub.action(dict(data,ticket=ticket))
            except Exception:
                self.stop()
                raise
        self.ticket=ticket
        self.move=data
        return result['text']

    def pose(self,name):
        role,angle=POSES[name]
        ref=self.check()['servo_refs'].get(role)
        if not ref:raise ValueError('等待 F407 参考脉宽')
        return self.start(dict(kind='servo',role=role,deg=angle,ref_us=ref['us']))

    def drive(self,left,right,stamp,now):
        data=wheels(left,right)
        if not data:
            self.stop()
            return
        if not 0<=now-stamp<120000000 or stamp<=self.last_stamp:
            raise ValueError('过期或重复的车轮命令')
        self.last_stamp=stamp
        deadline=self.clock()+.12-(now-stamp)/1e9
        if self.ticket:
            if self.clock()>=self.until:raise ValueError('指令已过期，请重新授权')
            if data!=self.move:raise ValueError('变更方向或速度前请停车并重新授权')
        else:self.start(data)
        self.until=deadline

    def tick(self):
        if self.armed:
            if (self.clock()>=self.until or self.check()['phase']!=self.phase
                    or self.epoch!=self.hub.epoch):self.reset()
        if self.ticket:
            if self.move['kind']!='servo' and self.clock()>=self.until:
                self.stop()
                return
            self.check()
            if self.hub.keep({'ticket':self.ticket})['done']:self.reset()
