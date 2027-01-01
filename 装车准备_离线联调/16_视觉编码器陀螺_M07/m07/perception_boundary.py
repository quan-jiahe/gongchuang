"""Camera-local perception only. A missing detection is not a successful pickup."""
from .contracts import Kind,Axis,Quality
from math import isfinite

def contains(roi,u,v):
    left,top,right,bottom=roi
    return left<=u<=right and top<=v<=bottom
def intersects(b,roi):
    x,y,r,s=roi
    return b.x2>=x and b.y2>=y and b.x1<=r and b.y1<=s

def local_ground(profile,u,v):
    """Projection on a calibrated planar floor only. Not valid for suspended/occluded points."""
    if not profile or not contains(profile["valid_roi_px"],u,v):return None
    a,b,c,d,e,f,g,h,k=profile["pixel_to_local_ground_h"]
    den=g*u+h*v+k
    if not isfinite(den) or abs(den)<1e-9:return None
    x,y=(a*u+b*v+c)/den,(d*u+e*v+f)/den
    if isfinite(x) and isfinite(y):return x,y
    return None

def evaluate(v,gimbal,front,opt):
    if gimbal.axis!=Axis.CAMERA or gimbal.quality!=Quality.MEASURED or gimbal.preset!="intake":
        return "VIEW_UNKNOWN",None
    if front.axis!=Axis.GATE or front.quality!=Quality.MEASURED or front.preset!="open":
        return "GATE_UNKNOWN",None
    if v.fork_visible is not True:return "OCCLUDED",None
    p=opt["profiles"]["intake"]
    if any(b.kind==Kind.DANGER for b in v.boxes):return "HAZARD",None
    targets=[b for b in v.boxes if b.kind==Kind.GREEN and b.confidence>=opt["min_confidence"]]
    if not targets:return "SEARCH",None
    pocket=[b for b in targets if contains(p["pocket_roi_px"],*b.foot)]
    if len(pocket)>1:return "AMBIGUOUS",None
    if not pocket:return "TRACK",None
    selected=pocket[0]
    if any(b is not selected and (intersects(b,p["sweep_roi_px"]) or intersects(b,p["pocket_roi_px"])) for b in v.boxes):
        return "NEIGHBOUR",None
    if any(vv<=0 for vv in (selected.x1,selected.y1,v.width-selected.x2,v.height-selected.y2)):
        return "OCCLUDED",None
    if local_ground(p,*selected.foot) is None:return "VIEW_UNKNOWN",None
    return "CANDIDATE",selected.foot
