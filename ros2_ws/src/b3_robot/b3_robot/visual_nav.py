"""Read-only Demo 03/04. No motor client, no UART or servo access."""
import json
import math
import time
from .poses import DOWN, FRONT


def project(matrix, u, v):
    a,b,c,d,e,f,g,h,i = matrix
    w = g*u+h*v+i
    if abs(w)<1e-8:
        raise ValueError('horizon')
    return (a*u+b*v+c)/w, (d*u+e*v+f)/w


def inside(hull,u,v):
    cross = [(x2-x)*(v-y)-(y2-y)*(u-x)
             for (x,y),(x2,y2) in zip(hull,hull[1:]+hull[:1])]
    return len(hull)>=3 and (min(cross)>=0 or max(cross)<=0)


def locate(frame, cal, pose):
    width,height = frame['width'],frame['height']
    if [width,height]!=cal['size'] or pose not in (FRONT,DOWN):
        raise ValueError('camera')
    model=cal[str(pose)]
    found,obstacles=[],[]
    for box in frame['boxes']:
        label,score=box['kind'],float(box['confidence'])
        x,y,r,b=map(float,box['xyxy'])
        if not (0<=x<r<=width and 0<=y<b<=height and 0<=score<=1):
            raise ValueError('invalid_box')
        hazard=label in ('danger','black','orange')
        if not hazard and (label!='green' or score<.55):
            continue
        u=(x+r)/2
        if b>=height-1 or x<=0 or r>=width or not inside(model['hull'],u,b):
            if hazard and b>=height-1 and x<width*.65 and r>width*.35:
                raise ValueError('near_obstacle')
            continue
        forward,left=project(model['matrix'],u,b)
        if not (0<forward<5 and abs(left)<3):
            raise ValueError('range')
        (obstacles if hazard else found).append((forward,left))
    return found,obstacles


class Guide:
    def __init__(self, calibration):
        self.cal=calibration
        self.last=-1.
        self.missing=0
        self.side=0
        self.clear_until=0.
        self.search=1
        self.prev=None
        self.pose=None
        self.count=0

    def stop(self,reason):
        self.prev=None
        self.side=0
        self.clear_until=0.
        self.count=0
        return dict(action='STOP',reason=reason)

    def step(self,frame,now,pose):
        try:
            stamp=float(frame['stamp'])
            if not self.last<stamp<=now or now-stamp>.25:
                return self.stop('stale')
            if pose!=self.pose or stamp-self.last>.3:
                self.stop('reset')
            self.pose,self.last=pose,stamp
            found,obs=locate(frame,self.cal,pose)
        except (TypeError,ValueError,KeyError,OverflowError) as exc:
            return self.stop(str(exc))
        if not found:
            self.missing+=1
            if self.missing<=2 and self.prev:
                return dict(action='COAST' if not obs and self.prev[0]>.5 else 'VERIFY')
            self.stop('lost')
            if pose==DOWN:
                return dict(action='LOOK_UP')
            sign=self.search if self.missing%36<18 else -self.search
            return dict(action='SCAN_LEFT' if sign>0 else 'SCAN_RIGHT')
        self.missing=0
        p=min(found,key=lambda q: math.dist(self.prev,q) if self.prev else q[0]+abs(q[1]))
        if self.prev is not None and math.dist(self.prev,p)>.20:
            self.count=0
        self.search=1 if p[1]>0 else -1
        self.prev=p
        self.count+=1
        f,l=p
        angle=math.degrees(math.atan2(l,f))
        # Project obstacles onto the corridor between the gate and the target.
        length=math.hypot(f,l)
        blockers=[(x,y) for x,y in obs if 0<(x*f+y*l)/length<min(length,.86)
                  and abs(x*l-y*f)/length<.22]
        if blockers:
            x,y=min(blockers)
            if not self.side:
                self.side=-1 if y*f>=x*l else 1
            self.clear_until=now+.65
            if self.side*y>-.25:
                return dict(action='AVOID_LEFT' if self.side>0 else 'AVOID_RIGHT')
        if now<self.clear_until:
            return dict(action='PASS')
        self.side=0
        if self.count<3:
            action='VERIFY'
        elif f<.10:
            return self.stop('too_close')
        elif abs(angle)>5 and abs(l)>.018:
            action='LEFT' if angle>0 else 'RIGHT'
        elif pose==FRONT and f<=.45:
            action='LOOK_DOWN'
        elif pose==DOWN and f<=.18:
            action='HOLD'
        else:
            action='APPROACH'
        return dict(action=action,forward_m=round(f,4),left_m=round(l,4),bearing_deg=round(angle,2))


def main():
    import sys
    import rclpy
    from std_msgs.msg import String
    with open(sys.argv[1],encoding='utf8') as file:
        cal=json.load(file)
    if cal.get('source')!='measured':
        raise SystemExit('需要实测标定')
    pose=int(sys.argv[2])
    guide=Guide(cal)
    rclpy.init(args=[])
    node=rclpy.create_node('b3_visual_shadow')
    pub=node.create_publisher(String,'/b3/visual_advice',1)
    def emit(data):
        pub.publish(String(data=json.dumps(data,allow_nan=False)))
    def read(msg):
        try:
            frame=json.loads(msg.data)
        except ValueError:
            frame={}
        emit(guide.step(frame,time.monotonic(),pose))
    def watchdog():
        if time.monotonic()-guide.last>.25:
            emit(guide.stop('timeout'))
    node.create_subscription(String,'/b3/detections',read,1)
    node.create_timer(.05,watchdog)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__=='__main__':
    main()
