"""Null denotes not measured, never a magic fallback. No calibration writes."""
import json
from math import isfinite
from pathlib import Path
from .contracts import Axis
TEMPLATE=Path(__file__).resolve().parent.parent/"calibration.json"

def number(v):
    return type(v) in (float,int) and isfinite(v)
def missing(data,prefix=""):
    for key,value in data.items():
        path=f"{prefix}{key}"
        if value is None: yield path
        elif isinstance(value,dict): yield from missing(value,path+".")
def require(ok,why):
    if not ok: raise ValueError(why)
def validate_axis(axis,c):
    require(c["direction"] in (-1,1) and type(c["direction"]) is int,"舵机方向")
    require(type(c["feedback_available"]) is bool,"未知反馈能力")
    a,b=c["safe_limits_deg"];p,q=c["pulse_us_at_limits"]
    require(all(number(x) for x in (a,b,p,q)) and a<b and min(p,q)>0 and (q-p)*c["direction"]>0,"舵机标定不单调")
    names={"observe","intake"} if axis==Axis.CAMERA else {"open","closed"}
    values=c["presets_deg"]
    require(set(values)==names and all(number(v) and a<=v<=b for v in values.values()),"预设越界")
    require(all(number(c[k]) and c[k]>0 for k in ("tolerance_deg","settle_ms")),"舵机标定缺失")
    require(abs(max(values.values())-min(values.values()))>2*c["tolerance_deg"],"预设不可区分")
def check(c):
    if list(missing(c)):return False
    w=c["camera"]["width"];h=c["camera"]["height"]
    require(type(w) is int and type(h) is int and min(w,h)>0,"分辨率")
    for sec,keys in (("clock",("max_age_ms","max_skew_ms","max_gap_ms")),
                    ("encoders",("left_mm_per_count","right_mm_per_count","max_counts_per_s")),
                    ("gyro",("max_abs_rad_s",)),("camera",("min_confidence","max_drift_px"))):
        for k in keys:require(number(c[sec][k]) and c[sec][k]>0,k)
    for x in (c["encoders"]["left_sign"],c["encoders"]["right_sign"],c["gyro"]["z_sign"]):
        require(type(x)is int and x in (-1,1),"传感器方向")
    require(number(c["gyro"]["z_bias_rad_s"]),"陀螺零偏")
    for axis in Axis: validate_axis(axis,c[axis.value])
    v=c["camera"]
    require(v["min_confidence"]<=1 and type(v["stable_frames"])is int and v["stable_frames"]>=2,"视觉标定")
    for name in ("observe","intake"):
        item=v["profiles"][name]
        matrix=item["pixel_to_local_ground_h"]
        require(len(matrix)==9 and all(number(x) for x in matrix),"投影矩阵非法")
        a,b,d,e,f,g,i,j,k=matrix
        require(abs(a*(f*k-g*j)-b*(e*k-g*i)+d*(e*j-f*i))>1e-12,"投影矩阵退化")
        for key in (["valid_roi_px","pocket_roi_px","sweep_roi_px"] if name=="intake" else ["valid_roi_px"]):
            l,t,r,b=item[key];require(0<=l<r<=w and 0<=t<b<=h,"像素范围")
            if key!="valid_roi_px":
                x,y,z,u=item["valid_roi_px"];require(x<=l and y<=t and z>=r and u>=b,"超出标定范围")
    return True
def load(path=TEMPLATE):
    c=json.loads(Path(path).read_text(encoding="utf-8-sig"))
    check(c)
    return c
