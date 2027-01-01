"""Demo 01: stationary bias and hand-turned relative yaw. No actuator API."""
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

STAGES = [
    ('zero',5,'静止校零，勿动车体'),
    ('still',10,'继续静止，测独立漂移'),
    ('right',8,'向右转 90°，转完停住'),
    ('home1',8,'向左回到原始朝向，停住'),
    ('left',8,'向左转 90°，转完停住'),
    ('home2',8,'向右回到原始朝向，停住'),
]


def axis_report(rows):
    """Reintegrate sensor axes, independent of the previously chosen yaw axis."""
    stages=[name for name,_,_ in STAGES]
    angles={s:[0.,0.,0.] for s in stages[1:]}
    bias=[]
    offset=None
    previous=None
    seen=[]
    for row in rows:
        t=float(row['time_s'])
        stage=row['stage']
        values=[float(row['g'+axis+'_dps']) for axis in 'xyz']
        if not all(math.isfinite(x) for x in [t,*values]):
            raise ValueError('invalid data')
        if not seen or stage!=seen[-1]:
            seen.append(stage)
            if seen!=stages[:len(seen)]:raise ValueError('unexpected stage order')
        if stage=='zero':
            bias.append(values)
        elif stage=='still':
            if len(bias)<150:raise ValueError('missing zero calibration')
            if offset is None:
                offset=list(map(statistics.mean,zip(*bias)))
        if previous:
            start,name,old=previous
            dt=t-start
            if not 0<dt<=.1:raise ValueError('time gap')
            if name in angles:
                for j in range(3):
                    angles[name][j]+=dt*((values[j]+old[j])*.5-offset[j])
        previous=t,stage,values
    if seen!=stages or t<46.8:raise ValueError('incomplete heading.csv')
    drift=angles.pop('still')
    candidates=[]
    for i,axis in enumerate('XYZ'):
        v=[a[i]*s for a,s in zip(angles.values(),(-1,1,1,-1))]
        if (min(v)>=30 or max(v)<=-30) and all(
                abs(a[i])>2*max(abs(x) for j,x in enumerate(a) if j!=i)
                for a in angles.values()):
            candidates.append(('+' if v[0]>0 else '-')+axis)
    return {'still':drift,**angles},candidates[0] if len(candidates)==1 else None


class Heading:
    def __init__(self,axis='+Z'):
        if axis not in ('+X','-X','+Y','-Y','+Z','-Z'):raise ValueError('invalid yaw axis')
        self.axis=axis
        self.index='XYZ'.index(axis[1])
        self.sign=1 if axis[0]=='+' else -1
        self.start = self.last = None
        self.zero = []
        self.bias = None
        self.yaw = self.rate = self.max_gap = 0.
        self.stage = 0
        self.n = 0
        self.endpoints = {}

    def update(self,t,xyz):
        if not all(math.isfinite(v) and abs(v)<499.9 for v in xyz):
            raise ValueError('角速度无效或接近量程上限')
        if self.start is None:
            self.start = self.last = t
        else:
            dt = t-self.last
            if not 0 < dt <= .1:
                raise ValueError(f'采样间隔异常 {dt:.4f}s，取消积分')
            self.max_gap = max(self.max_gap,dt)
        self.n += 1
        elapsed = t-self.start
        if self.bias is None:
            self.zero.append(xyz)
            if elapsed >= 5:
                axes = list(zip(*self.zero))
                self.bias = [statistics.mean(a) for a in axes]
                self.sigma = [statistics.pstdev(a) for a in axes]
                if (len(self.zero)<150 or max(map(abs,self.bias))>3 or
                        max(self.sigma)>.5 or max(max(a)-min(a) for a in axes)>4):
                    raise ValueError('静止校零未通过，请检查采样率并保持车体静止')
                self.rate = self.sign*(xyz[self.index]-self.bias[self.index])
        else:
            new_rate = self.sign*(xyz[self.index]-self.bias[self.index])
            self.yaw += (self.rate+new_rate)*.5*(t-self.last)
            self.rate = new_rate
        self.last=t
        if elapsed >= sum(s[1] for s in STAGES[:self.stage+1]):
            self.endpoints[STAGES[self.stage][0]]=self.yaw
            self.stage+=1
        return self.stage==len(STAGES)

    def result(self):
        e=self.endpoints
        right=e['right']-e['still']
        left=e['left']-e['home1']
        hz=(self.n-1)/(self.last-self.start)
        issues=[]
        if hz<40:issues.append('采样率低于 40 Hz')
        if abs(e['still'])>2:issues.append('10 秒静止漂移超过 2°')
        if not right<0<left:issues.append('转向符号异常，核对航向轴与操作顺序')
        if max(abs(right+90),abs(left-90))>5:issues.append('直角测试误差超过 5°')
        if max(abs(e['home1']),abs(e['home2']))>5:issues.append('回正误差超过 5°')
        return dict(axis=self.axis,bias_dps=self.bias,noise_std_dps=self.sigma,issues=issues,
                    hz=hz,max_gap_ms=self.max_gap*1000,
                    static_drift_10s_deg=e['still'],right_deg=right,left_deg=left,
                    return_deg=[e['home1'],e['home2']],sign_ok=right<0<left,
                    angle_error_deg=[right+90,left-90])


def acquire(link,wire,emit,stream,clock=time.monotonic,sleep=time.sleep,axis='+Z',record=False):
    link.version()
    h=Heading(axis)
    writer=csv.writer(stream)
    writer.writerow(['time_s','stage','age_ms','gx_dps','gy_dps','gz_dps','yaw_rate_dps','yaw_deg'])
    next_tick=next_status=next_print=clock()
    previous=-1
    last_board=None
    while True:
        sleep(max(0,next_tick-clock()))
        now=clock()
        next_tick=max(next_tick+.02,now+.005)
        if now>=next_status:
            phase,*_=link.exchange(wire.STATUS)
            if link.key or phase not in (wire.IDLE,wire.DONE,wire.ABORTED):
                raise ValueError('SW1 按下或底盘未停稳')
            board=link.board_ms()
            if last_board is not None and ((board-last_board)&0xffffffff)>500:
                raise ValueError('F407 时钟跳变')
            last_board=board
            next_status=now+.25
        xyz,age=link.gyro()
        if xyz is None or age is None or age>30:
            raise ValueError('陀螺仪未就绪或数据超时')
        t=clock()-age*.001
        # A repeated sensor sample can be read twice after a status poll.
        if h.last is not None and t-h.last<.003:
            if t<h.last-.01:raise ValueError('采样时间倒退')
            continue
        done=h.update(t,xyz)
        if done:break
        stage,_,label=STAGES[h.stage]
        if previous!=h.stage:
            previous=h.stage
            if h.stage==1:print('静止零偏 XYZ °/s', [round(x,4) for x in h.bias])
            print(label,flush=True)
            next_print=now
        if record:
            link.tick(clock(),now,None,None,stage,None,None,None,{},
                      values=dict(yaw_deg=h.yaw,rate_dps=h.rate))
        writer.writerow([t-h.start,stage,age,*xyz,h.rate if h.bias else '',h.yaw if h.bias else ''])
        if h.bias:emit(math.radians(h.yaw),math.radians(h.rate))
        if now>=next_print:
            remaining=sum(s[1] for s in STAGES[:h.stage+1])-(t-h.start)
            print(f'{stage:6} {remaining:4.1f}s  XYZ={xyz[0]:+.2f},{xyz[1]:+.2f},{xyz[2]:+.2f} °/s  yaw={h.yaw:+7.2f}°',flush=True)
            next_print=now+.5
    return h.result()


def main():
    import rclpy
    from std_msgs.msg import Float64
    sys.path.insert(0,os.environ['B3_APP'])
    import wire
    rclpy.init()
    node=rclpy.create_node('b3_heading_demo')
    yaw=node.create_publisher(Float64,'/b3/yaw_rad',1)
    rate=node.create_publisher(Float64,'/b3/yaw_rate_rad_s',1)
    def emit(a,w):
        yaw.publish(Float64(data=a))
        rate.publish(Float64(data=w))
    root=Path('/ws')
    try:
        axis=os.environ.get('B3_YAW_AXIS','+Z')
        print(f'Demo 01 · 航向轴 {axis}，ROS 航向左正右负。先静止 15 秒。')
        with wire.line('/dev/ttyAMA0') as link, (root/'heading.csv').open('w',newline='') as stream:
            if __package__:
                from .recording import RecordedBoard, RunLog
            else:
                from recording import RecordedBoard, RunLog
            log=RunLog('heading',dict(axis=axis))
            try:
                result=acquire(RecordedBoard(link,log),wire,emit,stream,axis=axis,record=True)
            finally:
                log.close('session_closed')
        result['completed_unix']=time.time()
        (root/'heading.json').write_text(json.dumps(result,indent=2),encoding='utf8')
        print('B3_HEADING_DONE',json.dumps(result,ensure_ascii=False,indent=2))
        print('本轮需复核' if result['issues'] else '本轮达到初测目标')
    except (wire.Fault,OSError,ValueError) as exc:
        raise SystemExit(f'测量中止，未更新结果 {exc}')
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


if __name__=='__main__':
    if sys.argv[1:]==['--axes']:
        with open('heading.csv',newline='') as f:
            angles,candidate=axis_report(csv.DictReader(f))
        for stage,row in angles.items():
            print(stage,'XYZ degrees',*[round(x,2) for x in row])
        print('ROS yaw candidate:',candidate or 'inconclusive')
    else:main()
