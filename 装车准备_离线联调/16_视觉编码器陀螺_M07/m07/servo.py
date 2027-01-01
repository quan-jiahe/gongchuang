"""Two isolated logical servo channels. No serial interface, no pulse output."""
from math import ceil
from .configuration import missing,validate_axis,number,require
from .contracts import Axis,ServoIntent,ServoObservation,Quality

class ServoChannel:
    def __init__(self,axis,cfg):
        self.axis=axis
        self.cfg=cfg[axis.value]
        self.pending=None
        self.sent_ns=None
        self.ready=not list(missing(self.cfg))
        if self.ready:validate_axis(axis,self.cfg)

    def preview(self,preset):
        """Map a named preset for offline inspection. Does not mark it as sent."""
        if not self.ready:return None
        a,b=self.cfg["safe_limits_deg"];u,v=self.cfg["pulse_us_at_limits"]
        angle=self.cfg["presets_deg"][preset]
        require(a<=angle<=b,"超出舵机软限位")
        return ServoIntent(self.axis,preset,angle,u+(angle-a)*(v-u)/(b-a))

    def note_history(self,action,t_ns):
        # Called for recorded actions only. Assumes nothing about physical completion.
        require(self.ready and action.axis==self.axis and action==self.preview(action.preset),"舵机通道或校准不符")
        require(type(t_ns)is int and t_ns>=0 and (self.sent_ns is None or t_ns>self.sent_ns),"舵机历史时间")
        self.pending=action;self.sent_ns=t_ns

    def observe(self,t_ns,feedback=None):
        """Optional *measured* (timestamp_ns, angle_deg) from a future real sensor."""
        limit=(self.sent_ns+ceil(self.cfg["settle_ms"]*1e6)) if self.sent_ns is not None else None
        out=lambda q=Quality.UNKNOWN,v=None,p=None:ServoObservation(self.axis,q,v,p,t_ns,limit)
        if not self.ready or not self.pending or t_ns<self.sent_ns:return out()
        if t_ns<limit:return out(Quality.MOVING)
        if not self.cfg["feedback_available"]:
            return out(Quality.TIMED,None,self.pending.preset)
        if feedback is None:return out()
        t,angle=feedback
        if type(t)is not int or t!=t_ns or not number(angle) or abs(angle-self.pending.angle_deg)>self.cfg["tolerance_deg"]:return out()
        return out(Quality.MEASURED,angle,self.pending.preset)
