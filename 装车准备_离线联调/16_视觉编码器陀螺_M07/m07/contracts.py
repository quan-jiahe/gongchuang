"""Only measurements cross this boundary. Units: ns, pixels, encoder counts, rad/s, degrees."""
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

class Kind(str,Enum):
    GREEN="green"
    ORANGE="orange"
    BLACK="black"
    DANGER="danger"
class Axis(str,Enum):
    CAMERA="gimbal_pitch"
    GATE="front_gate"
class Quality(str,Enum):
    UNKNOWN="unknown"
    MOVING="moving"
    TIMED="time_estimate"
    MEASURED="measured"

@dataclass(frozen=True,slots=True)
class Box:
    kind:Kind
    confidence:float
    x1:float
    y1:float
    x2:float
    y2:float
    @property
    def foot(self): return ((self.x1+self.x2)/2,self.y2)

@dataclass(frozen=True,slots=True)
class Exposure:
    t_ns:int
    width:int
    height:int
    bgr:bytes

@dataclass(frozen=True,slots=True)
class Vision:
    t_ns:int
    width:int
    height:int
    boxes:tuple[Box,...]
    # Pixel-based occlusion/visibility classifier only. No signal -> unknown.
    fork_visible:bool|None=None

@dataclass(frozen=True,slots=True)
class Encoders:
    t_ns:int
    left_count:int
    right_count:int

@dataclass(frozen=True,slots=True)
class Gyro:
    t_ns:int
    z_rad_s:float

@dataclass(frozen=True,slots=True)
class Sample:
    now_ns:int
    vision:Vision|None
    encoders:Encoders|None
    gyro:Gyro|None
    start:bool=False
    stop:bool=False

@dataclass(frozen=True,slots=True)
class RelativeStep:
    left_mm:float
    right_mm:float
    yaw_delta_rad:float

@dataclass(frozen=True,slots=True)
class DriveIntent:
    left:float=0.
    right:float=0.

@dataclass(frozen=True,slots=True)
class ServoIntent:
    axis:Axis
    preset:str
    angle_deg:float
    pulse_us:float

@dataclass(frozen=True,slots=True)
class ServoObservation:
    axis:Axis
    quality:Quality=Quality.UNKNOWN
    measured_deg:float|None=None
    preset:str|None=None
    observed_ns:int|None=None
    valid_after_ns:int|None=None

@dataclass(frozen=True,slots=True)
class Output:
    drive:DriveIntent=DriveIntent()
    gimbal_pitch:ServoIntent|None=None
    front_gate:ServoIntent|None=None
    # No 'enabled' setting and deliberately no actuator backend.

class Camera(Protocol):
    def capture(self)->Exposure: ...
class CounterPair(Protocol):
    def read(self)->Encoders: ...
class AngularRate(Protocol):
    def read(self)->Gyro: ...
class Detector(Protocol):
    def detect(self,image)->list: ...
class DrivePort(Protocol):
    def propose(self,command:DriveIntent)->None: ...
class ServoPort(Protocol):
    def propose(self,command:ServoIntent)->None: ...
