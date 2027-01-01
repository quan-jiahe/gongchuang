"""Diagnostic state machine. Never generates drive, arm or gate motion."""
from dataclasses import dataclass
from math import hypot
from .contracts import Output,Axis,Quality,ServoObservation,RelativeStep
from .configuration import check,require
from .sensors import TimedSensors
from .perception_boundary import evaluate

@dataclass(frozen=True,slots=True)
class Verdict:
    stage:str
    reason:str
    stable:int=0
    travel:RelativeStep|None=None
    output:Output=Output()

class Review:
    def __init__(self,cfg):
        self.cfg=cfg; self.ready=check(cfg)
        self.stream=TimedSensors(cfg)
        self.active=False; self.fault=None; self.prev_button=False; self.clear()

    def clear(self):
        self.n=0;self.foot=None

    def halt(self,why):
        self.fault=why;self.active=False;self.clear()
        return Verdict("STOPPED",why)

    def tick(self,sample,pitch=ServoObservation(Axis.CAMERA),gate=ServoObservation(Axis.GATE)):
        if self.fault:return Verdict("STOPPED",self.fault)
        if sample.stop:return self.halt("按键停止")
        if not self.ready:return Verdict("CALIBRATION_REQUIRED","等待标定")
        try:
            delta=self.stream.advance(sample)
            edge=sample.start and not self.prev_button
            self.prev_button=sample.start
            if edge and delta is not None:self.active=True
            if not self.active:return Verdict("IDLE","等待同步后重新按下启动",travel=delta)
            for status,axis in ((pitch,Axis.CAMERA),(gate,Axis.GATE)):
                require(type(status)is ServoObservation and status.axis==axis,"舵机通道混淆")
                if status.quality==Quality.MEASURED:
                    if status.valid_after_ns is None or sample.vision.t_ns<status.valid_after_ns:
                        self.clear();return Verdict("RESAMPLE","云台或前门动作后重采画面",travel=delta)
                    c=self.cfg[axis.value]
                    require(status.observed_ns==sample.now_ns and c["feedback_available"] and status.measured_deg is not None and status.preset in c["presets_deg"] and
                            abs(status.measured_deg-c["presets_deg"][status.preset])<=c["tolerance_deg"],"舵机反馈不符")
            state,point=evaluate(sample.vision,pitch,gate,self.cfg["camera"])
            if state!="CANDIDATE":
                self.clear()
                return Verdict(state,"没有可靠的单件入叉证据",travel=delta)
            self.n=self.n+1 if self.foot and hypot(point[0]-self.foot[0],point[1]-self.foot[1])<=self.cfg["camera"]["max_drift_px"] else 1
            self.foot=point
            if self.n<self.cfg["camera"]["stable_frames"]:return Verdict("OBSERVE","等待连续画面",self.n,delta)
            return Verdict("REVIEW_ONLY","仅标记复核点，不合门、不计送达",self.n,delta)
        except (ValueError,TypeError,KeyError,IndexError,AttributeError,OverflowError) as exc:
            return self.halt(str(exc))
