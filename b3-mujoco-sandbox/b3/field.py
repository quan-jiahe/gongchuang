"""2027 B3 吉林省选拔赛，PDF 文件页码 4–7、14–16。SI units."""
from dataclasses import dataclass
from math import pi
import numpy as np

TEAMS=('red','blue')
STARTS=((-1.35,1.35),(1.35,1.35),(-1.35,-1.35),(1.35,-1.35))
POINTS={'green':5,'black':10,'orange':15,'danger':0}
COLORS={'green':'0.05 0.78 0.16','black':'0.022 0.024 0.028','orange':'1 0.29 0.03',
        'danger':'0.23 0.8 1','red':'0.84 0.02 0.055','blue':'0.01 0.2 0.93'}
# 图1右下角标注第一个间隔未给定尺寸；图中像素约 50 mm。
def strips():
    for sx in [-1,1]:
        for sy in [-1,1]:
            for j in range(3):
                q=1.12-.11*j
                yield (sx*1.35, sy*q, .300, .060)
                yield (sx*q, sy*1.35, .060, .300)

@dataclass(frozen=True)
class Target:
    kind: str
    x: float
    y: float
    yaw: float=0.
    @property
    def size(self):
        return (.08 if self.kind=='orange' else .04,.04,.04)

def layout():
    # 图1中心局部放大：每格40 mm；以平台中心为原点，+Y 红区。
    a=[Target('green',x*.001,y*.001) for y in (20,-20) for x in (-60,-20,20,60)]
    a += [Target('orange',x*.001,y*.001) for y in (60,-60) for x in (-80,80)]
    a += [Target('danger',x*.001,y*.001) for x,y in [(20,60),(-100,20),(100,-20),(-20,-60)]]
    a += [Target('black',x*.001,y*.001,ang) for x,y,ang in
          [(-20,60,pi/2),(100,20,0),(-100,-20,pi),(20,-60,-pi/2)]]
    return a

def start(index):
    if index not in range(1,5): raise ValueError('start must be 1..4')
    x,y=STARTS[index-1]
    # Axis aligned: 300 mm square cannot contain the diagonal footprint.
    return (x,y,0. if x<0 else pi)

def goal(team,kind):
    side=1 if team=='red' else -1
    return ((1 if kind=='orange' else -1)*.155*side,1.32*side)

def corners(kind):
    if kind=='black':
        # 正三棱锥按正四面体实现。尖端沿 +X。底面外心为XY原点。
        r=.04/np.sqrt(3.)
        return np.array([[r,0,0],[-r/2,.02,0],[-r/2,-.02,0],[0,0,.04*np.sqrt(2/3)]])
    x=.04 if kind=='orange' else .02
    return np.array([(a*x,b*.02,c*.02) for a in (-1,1) for b in (-1,1) for c in (-1,1)])

