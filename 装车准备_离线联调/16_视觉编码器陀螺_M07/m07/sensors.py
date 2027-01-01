"""Input adapters, timestamp checks and body-relative increments. No world pose."""
from dataclasses import fields
from math import isfinite
from .contracts import Box,Kind,Vision,Exposure,Sample,Gyro,Encoders,RelativeStep
from .configuration import number,require

def vision_valid(v):
    require(type(v)is Vision and type(v.width)is int and type(v.height)is int and min(v.width,v.height)>0,"画面规格异常")
    require(v.fork_visible is None or type(v.fork_visible)is bool,"遮挡观测非法")
    require(type(v.boxes)is tuple,"多框格式")
    for b in v.boxes:
        require(type(b)is Box and type(b.kind)is Kind and all(number(x) for x in (b.x1,b.y1,b.x2,b.y2,b.confidence)),"目标框非法")
        require(0<=b.confidence<=1 and 0<=b.x1<b.x2<=v.width and 0<=b.y1<b.y2<=v.height,"框超出图像")
    return v

def from_frame(raw:Exposure,detector,visibility=None)->Vision:
    """Use an injected detect(bgr) interface compatible with existing Pi detectors.
    The visibility assessor, if available, receives only pixels. Never opens a device.
    """
    import numpy as np
    require(type(raw.bgr)is bytes and len(raw.bgr)==raw.width*raw.height*3,"BGR长度不匹配")
    pixels=np.frombuffer(raw.bgr,dtype=np.uint8).reshape(raw.height,raw.width,3)
    seen=None if visibility is None else visibility(pixels)
    det=tuple(Box(Kind(b.block.value),float(b.confidence),float(b.x1),float(b.y1),float(b.x2),float(b.y2))
              for b in detector.detect(pixels))
    return vision_valid(Vision(raw.t_ns,raw.width,raw.height,det,seen))

def record(data):
    """Whitelisted camera multi-box, encoder and gyro JSON. No simulator metadata."""
    def keys(row,typ):
        require(type(row)is dict and set(row)=={f.name for f in fields(typ)},"记录字段不匹配："+typ.__name__)
        return row
    row=keys(data,Sample).copy()
    for name,typ in (("encoders",Encoders),("gyro",Gyro)):
        if row[name] is not None:row[name]=typ(**keys(row[name],typ))
    if row["vision"] is not None:
        x=keys(row["vision"],Vision).copy()
        x["boxes"]=tuple(Box(**{**keys(b,Box),"kind":Kind(b["kind"])})for b in x["boxes"])
        row["vision"]=vision_valid(Vision(**x))
    return Sample(**row)

class TimedSensors:
    def __init__(self,cfg):
        self.c=cfg; self.prev=None
    def advance(self,f):
        require(type(f)is Sample and type(f.start)is bool and type(f.stop)is bool,"按键状态错误")
        v,e,g=f.vision,f.encoders,f.gyro
        require(type(e)is Encoders and type(g)is Gyro and type(v)is Vision,"传感器断线")
        vision_valid(v)
        require((v.width,v.height)==(self.c["camera"]["width"],self.c["camera"]["height"]),"分辨率不匹配")
        require(type(e.left_count)is int and type(e.right_count)is int and number(g.z_rad_s),"计数或角速度无效")
        times=(v.t_ns,e.t_ns,g.t_ns)
        require(all(type(t)is int and 0<=t<=f.now_ns for t in times)and type(f.now_ns)is int,"时间戳无效")
        tc=self.c["clock"]
        require(f.now_ns-min(times)<=tc["max_age_ms"]*1e6,"观测过期")
        require(max(times)-min(times)<=tc["max_skew_ms"]*1e6,"不同步")
        imu=self.c["gyro"]
        require(abs(g.z_rad_s)<=imu["max_abs_rad_s"],"陀螺超量程")
        prev=self.prev
        if prev is None:self.prev=f;return None
        dt=[a-b for a,b in zip((*times,f.now_ns),(prev.vision.t_ns,prev.encoders.t_ns,prev.gyro.t_ns,prev.now_ns))]
        require(min(dt)>0 and max(dt)<=tc["max_gap_ms"]*1e6,"时间回退、重复或丢帧")
        enc=self.c["encoders"]
        dl=e.left_count-prev.encoders.left_count;dr=e.right_count-prev.encoders.right_count
        require(max(abs(dl),abs(dr))<=enc["max_counts_per_s"]*dt[1]*1e-9,"编码器跳变")
        yaw=((g.z_rad_s+prev.gyro.z_rad_s)*.5-imu["z_bias_rad_s"])*dt[2]*1e-9*imu["z_sign"]
        self.prev=f
        return RelativeStep(dl*enc["left_mm_per_count"]*enc["left_sign"],dr*enc["right_mm_per_count"]*enc["right_sign"],yaw)
