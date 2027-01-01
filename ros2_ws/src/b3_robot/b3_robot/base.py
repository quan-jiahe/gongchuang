"""ROS 2 owns the sole serial session. The diagnostic UI uses the same Hub."""
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from contextlib import ExitStack

import rclpy
import rclpy.duration
from rclpy.node import Node
from geometry_msgs.msg import Vector3Stamped
from sensor_msgs.msg import Imu
from std_msgs.msg import String, Bool, Int32MultiArray
from std_srvs.srv import Trigger
from .control import Control, POSES
from .recording import RecordedBoard, RunLog

sys.path.insert(0,os.environ['B3_APP'])
from dashboard import Hub, MockBoard, validated, make_server, Camera
import wire

def read_edges(board):
    rows=[]
    for op in (0x18,0x19):
        time.sleep(.002)
        marker,both,a,b=board.frame(op)
        if marker & 0xfffc != 0xab00:
            return None
        rows.append([a,b,both,marker&3])
    time.sleep(.002)
    marker,flags,left,right=board.frame(0x1a)
    if marker!=0xab10:return None
    rows[0].extend([left,flags&15])
    rows[1].extend([right,(flags>>4)&15])
    return rows

class SharedHub(Hub):
    epoch=0

    def stop(self):
        with self.lock:
            self.epoch+=1
            return super().stop()

    def permit(self):
        with self.lock:
            permit=super().permit()
            self.epoch+=1
            return permit

class Base(Node):
    def __init__(self,hub,mode):
        super().__init__('b3_base')
        self.control=Control(hub)
        self.hub=hub
        self.mode=mode
        self.status=self.create_publisher(String,'/b3/status',1)
        self.online=self.create_publisher(Bool,'/b3/online',1)
        self.enc=self.create_publisher(Int32MultiArray,'/b3/encoders',1)
        self.imu=self.create_publisher(Imu,'/b3/imu/data_raw',1)
        self.last_gyro=None
        self.has_edges=True
        if hub.enabled:
            self.create_subscription(Vector3Stamped,'/b3/drive_pwm',self.drive,1)
            for name in ['arm','stop',*POSES]:
                self.create_service(Trigger,'/b3/'+name,self.handler(name))
        self.create_timer(.04,self.tick)
        self.create_timer(.1,self.publish_state)
        self.get_logger().info('mode='+mode+'  http://127.0.0.1:8765')

    def handler(self,name):
        def call(request,response):
            try:
                with self.hub.lock:
                    if name=='stop':result=self.control.stop()
                    elif name=='arm':result=self.control.arm()
                    else:result=self.control.pose(name)
                response.success=True
                response.message=result
            except Exception as error:
                response.success=False
                response.message=str(error)
            return response
        return call

    def fail(self,error):
        owned=self.control.ticket
        self.control.reset()
        if owned:
            try:self.hub.stop()
            except Exception as exc:self.get_logger().error('STOP: '+str(exc))
        self.get_logger().warn(str(error),throttle_duration_sec=1.0)

    def drive(self,msg):
        try:
            t=msg.header.stamp
            if msg.vector.z!=0:raise ValueError('z 必须为零')
            self.control.drive(msg.vector.x,msg.vector.y,t.sec*1000000000+t.nanosec,time.time_ns())
        except Exception as exc:self.fail(exc)

    def tick(self):
        try:self.control.tick()
        except Exception as exc:self.fail(exc)

    def publish_state(self):
        d=self.hub.state()
        if isinstance(self.hub.board,RecordedBoard):
            tap=self.hub.board
            now=time.monotonic()
            with self.hub.lock:
                action=self.hub.active or {}
                left,right=action.get('configured_ph',(None,None))
                tap.tick(now,now,None,d.get('active'),self.mode.upper(),None,None,None,{},
                         values=dict(left_pwm=left,right_pwm=right,gyro_age_ms=d.get('gyro_age')),
                         link=d.get('link_state'),servo_refs=d.get('servo_refs'))
        self.online.publish(Bool(data=bool(d['up'])))
        summary={k:d[k] for k in ('up','fw','phase_label','age','msg','link_state','sw1_down',
                                   'rate','total','rpm','servo_refs','active','gyro_age')}
        summary.update(mode=self.mode,armed=self.control.armed)
        if self.mode=='readonly' and d['up'] and self.has_edges:
            with self.hub.lock:
                try:
                    summary['edges']=read_edges(self.hub.board)
                    self.has_edges=summary['edges'] is not None
                except (OSError,wire.Fault) as exc:
                    self.get_logger().warning(str(exc),throttle_duration_sec=2.)
        self.status.publish(String(data=json.dumps(summary,ensure_ascii=False,allow_nan=False)))
        if not d['up']:return
        if None not in d['raw']:self.enc.publish(Int32MultiArray(data=d['raw']))
        if d['gyro'] is not None and self.hub.gyro_at!=self.last_gyro:
            self.last_gyro=self.hub.gyro_at
            m=Imu()
            m.header.frame_id='imu_link'
            m.header.stamp=(self.get_clock().now()-rclpy.duration.Duration(
                nanoseconds=int(d['gyro_age']*1000000))).to_msg()
            m.orientation_covariance[0]=-1.
            m.linear_acceleration_covariance[0]=-1.
            m.angular_velocity.x,m.angular_velocity.y,m.angular_velocity.z=map(math.radians,d['gyro'])
            self.imu.publish(m)

def main():
    mode=os.getenv('B3_MODE','demo')
    if mode not in ('demo','readonly','control'):raise ValueError('B3_MODE')
    demo=mode=='demo'
    path=Path(os.environ['B3_APP'])/'config_demo.json' if demo else Path(os.environ['B3_CAL'])
    config=validated(path)
    rclpy.init()
    with ExitStack() as stack:
        board=MockBoard() if demo else stack.enter_context(wire.line('/dev/ttyAMA0'))
        if not demo:
            log=RunLog(mode,dict(calibration=config))
            stack.callback(log.close,'session_closed')
            board=RecordedBoard(board,log)
        hub=SharedHub(board,config,mode!='readonly',demo)
        server=stack.enter_context(make_server(8765,hub,Camera(demo=demo)))
        node=Base(hub,mode)
        th=hub.spawn()
        web=threading.Thread(target=server.serve_forever,daemon=True)
        web.start()
        try:rclpy.spin(node)
        except KeyboardInterrupt:pass
        finally:
            with hub.lock:
                try:
                    if hub.enabled:hub.stop()
                finally:
                    hub.enabled=False
                    hub.cut.set()
            server.shutdown()
            th.join(1)
            node.destroy_node()
            if rclpy.ok():rclpy.shutdown()
