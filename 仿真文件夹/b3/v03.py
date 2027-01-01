"""B3/E01 full-wrap V07R20 / narrow-track W05. World mm CAD -> MuJoCo m, visual meshes only.
See the local audit pack for checks; inertia, damping and grip are estimates.
"""
from functools import lru_cache
from hashlib import sha256
import math
import os
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[1] / 'assets' / 'vehicle'
SOURCE = BASE / 'E01_W05_V07R20_world_mm.npz'
DIGEST = 'dbb4fca6f5230ba5196084ae98337038dd7e6365f3d21891dcdb14351ba2fa06'
ACTIVE = os.environ.get('B3_MODEL', '').lower() != 'legacy'
OPEN = math.pi / 4

def gate_cmd(a):
    # Keep existing physical action sign: +1 closes, -1 lifts.
    return 0.5 * OPEN * (1.0 - float(np.clip(a, -1, 1)))

def xyz(p):
    return (np.asarray(p) - CENTER) * np.array([-.001,-.001,.001])

def _binary(t):
    # Keep every input triangle; no convex filling of CAD openings for display.
    # MuJoCo's binary STL reader caps each part at 200,000 triangles.
    # Use native indexed MSH for the high detail PCB and Pi (no decimation).
    if len(t)>200000:
        points,idx = np.unique(np.ascontiguousarray(t.reshape(-1,3),dtype='<f4').view('V12'),
                               return_inverse=True)
        return (np.asarray((len(points),0,0,len(t)),dtype='<i4').tobytes() +
                points.tobytes() + idx.astype('<i4').tobytes())
    buf = np.zeros(t.shape[0], dtype=[('n','<f4',3),('v','<f4',(3,3)),('a','<u2')])
    buf['v'] = t
    n = np.cross(t[:,1] - t[:,0], t[:,2] - t[:,0])
    buf['n'] = n / np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-25)
    return bytes(80) + len(buf).to_bytes(4,'little') + buf.tobytes()

@lru_cache(None)
def _meshes():
    if sha256(SOURCE.read_bytes()).hexdigest() != DIGEST:
        raise ValueError('W05 资产哈希不匹配，拒绝拼接不同版本的模型')
    out = []
    with np.load(SOURCE,allow_pickle=False) as mm:
        if len(mm.files) != 48:
            raise ValueError('W05 + V07R20 asset count mismatch')
        for k in mm.files:
            g = GROUP.get(k, 'car')
            t = xyz(mm[k]) - ORIGIN[g]
            out.append((k,g,_binary(t),'.msh' if len(t)>200000 else '.stl'))
    return tuple(out)

# Keep the V03 base and wheel reference to avoid a 0.25 mm shift. No CAD re-zero, floor gap or wheel correction.
CENTER = np.array([126.55,65.,-21.])
WHEELS = {
    'rearL': ((222.35,-19.5,21.),42.,24.), 'rearR': ((222.65,149.5,21.),42.,24.),
    'frontL': ((130.,-25.1,8.),29.,22.), 'frontR': ((130.,155.1,8.),29.,22.),
}
ORIGIN = {k:xyz(v[0]) for k,v in WHEELS.items()}
ORIGIN.update(car=np.zeros(3), tilt=xyz((48.90,171.40,28.29)))
GROUP = {'Scoop':'tilt', 'R01':'frontL', 'R22':'frontR'}
for _side in ('L','R'):
    GROUP.update({k+_side:'front'+_side for k in ('F_Core','F_Rollers','F_Pins','F_Brass_Adapter')})
    GROUP.update({k+_side:'rear'+_side for k in ('HUB','TIRE','LOCK')})
# Axis-relative min-X edge of the rounded tip in the local chassis frame.
def front(tilt):
    return ORIGIN['tilt'][0]+.06910*math.cos(tilt)+.02949*math.sin(tilt)

def available(path,legacy):
    if not ACTIVE:return legacy.directory(path) is not None
    return path!='off' and SOURCE.is_file()

def meshes(path):
    if path not in (None,'off','') and Path(path).resolve() not in (BASE,SOURCE):
        raise ValueError('Explicit legacy CAD requires B3_MODEL=legacy so visuals and physics stay paired.')
    return _meshes() if path != 'off' or os.environ.get('B3_V03_VIEW') == '1' else ()

def _paint(k,rival):
    if k=='Scoop':return '.97 .41 .07' if not rival else '.99 .80 .08'
    if k=='E01_Tray':return '.17 .46 .64' if not rival else '.77 .20 .085'
    if k.startswith(('TIRE','F_Rollers')):return '.08 .105 .12'
    if k.startswith(('F_Core','HUB','BR')):return '.235 .30 .37'
    if k.startswith('F_Brass'):return '.87 .62 .23'
    if k.startswith(('P0','E01_Posts')):return '.066 .235 .315' if not rival else '.44 .13 .083'
    if k in ('BAT','MG90','R24','v3_reference_camera'):return '.12 .155 .2'
    if k.startswith('WIRE'):return '.8 .17 .12'
    if k in ('PI5','PCB','v3_reference_driver'):return '.05 .47 .29' if k=='PI5' else '.065 .21 .205'
    return '.57 .64 .69'

# Reference clearance boxes only (unchanged E01); NOT solid cable geometry.
# Limits of the renderable solids: CAD Y=-40..174.2. With 'bend' cable
# routing reserve: Y=-40..188 -> vehicle Y=-123..105 in mm.
RESERVES = {
   'driver_escape':(158.6,85.,51.,26.4,7.,8.), 'driver_top':(130.5,42.,53.,28.,66.,10.0),
   'ribbon':(180.,60.,90.,50.,50.,10.), 'drivelead':(181.,85.,51.,40.,7.,36.),
   'batteryline':(84.5,47.,19.,7.5,30.,21.), 'plug':(108.5,26.8,19.,18.,10.5,21.),
   'pcwire':(229.5,165.8,78.0,11.5,18.,8.), 'screen':(203.,165.8,78.,22.,18.,8.),
   'phost':(114.,111.,81.,44.,12.,14.), 'camline':(112.,50.,94.,46.,8.,6.),
   'bend':(205.,179.,70.,41.,9.,17.)
}

def build(tag,geo,box,asset,body,prefix,actuators,parts,assets):
    for key,p in RESERVES.items():
        size=np.array(p[3:])/2.
        tag(body,'site',name=prefix+'reserve_'+key,type='box',pos=xyz(np.array(p[:3])+size),
            size=size*.001,group=5,rgba='1 .65 .1 0')
    # Keep the pre-existing action/body names, solver, motor constants and assumed
    # mass budget. Unknown mass/COM must be replaced after the vehicle is built.
    tag(body,'inertial',pos=(-.036,0,.073),mass=1.03,diaginertia=(.0051,.0076,.0095))
    groups={'car':body}
    if not prefix:
        # Reference front face from V3 CAD. Optical pitch/FOV are not measured.
        tag(body,'camera',name='camera',pos=xyz((76.4,65,110)),xyaxes=(0,-1,0,.342,0,.94),fovy=55)
        tag(body,'camera',name='detail',pos=(.38,-.44,.35),xyaxes=(.757,.654,0,-.275,.319,.908),fovy=38)
        tag(body,'camera',name='follow',pos=(-.49,0,.40),xyaxes=(0,-1,0,.46,0,.89),fovy=57)
    # Exclude only own-car contacts incl. siblings: field/items=1, us=2, opponent=4.
    collision = dict(hidden=bool(parts),contype=4 if prefix else 2,conaffinity=3 if prefix else 5)
    col = _paint('P01',prefix)
    def shell(name,lo,hi,color=col):
        lo,hi=np.array(lo),np.array(hi)
        box(body,prefix+name,xyz((hi+lo)/2),(hi-lo)*.001,color,**collision)
    # Keep the two true asymmetric forks and the open 115 mm pocket.
    shell('pan',(58,-20,0),(89,150,15))
    # Wheel wells: do not fill the outboard volume occupied by the new wheel sets.
    shell('panMid',(89,0,0),(170,130,15))
    shell('tail',(170,0,0),(272.5,130,52.5))
    _forks(asset,body,prefix,tag,geo,collision,col)
    # Existing R24 bounding box filled the space ahead of its shoulder.
    # Use separate conservative envelopes for case, flange, wire outlet,
    # variable-depth output boss and spline. No change to the visible R24.
    sc='.18 .22 .27'
    shell('servo',(38.9,119.8,18.29),(79.1,158.,38.291),sc)
    shell('servoFlange',(31.9,150.,18.79),(86.1,152.5,37.791),sc)
    shell('servoPlug',(32.9,125.8,25.29),(38.9,129.8,31.291),sc)
    shell('servoRear',(48.9,158.,18.29),(75.4,160.,38.291),sc)
    shell('servoCap',(48.9,160.,19.14),(73.1,161.01,37.65),sc)
    for j,(a,b,r) in enumerate(((158.,160.,10.),(160.,161.91,6.65),(161.91,162.91,5.35),(162.91,166.3,2.95))):
        geo(body,prefix+'servoBoss'+str(j),'cylinder',xyz((48.9,(a+b)/2,28.2903)),(.001*r,.0005*(b-a)),sc,euler=(math.pi/2,0,0),**collision)
    shell('bracket',(28,142,15),(89.3,150,42.84))
    shell('frame',(89,24,15),(170,106,27.5))
    shell('upper',(80,0,41.68),(267.5,130,88),_paint('E01_Tray',prefix))
    for flank,a,b in [('L',-40,0),('R',130,170)]:
        shell('upperFront'+flank,(80,a,51.1),(170,b,88),_paint('E01_Tray',prefix))
        shell('upperRear'+flank,(170,a,66.5),(267.5,b,88),_paint('E01_Tray',prefix))
    shell('battery',(97,45,7.68),(204,80,31.68),'.17 .22 .29')
    shell('camMount',(80.5,-3,75),(118.5,97,122.5))
    shell('camBody',(76.4,52.5,97.5),(92,77.5,122.5),'.12 .15 .21')
    shell('camTop',(89.5,39.5,95),(106.5,81,125))
    for side in ('L','R'):
        y0,y1=(0,37) if side=='L' else (93,130)
        shell('motor'+side,(200.6,y0,7.5),(244.4,y1,36),'.52 .60 .64')
        # W05 solid bottom layer; remaining fill is inside the mount proxy.
        a,b=(9.3,35.2) if side=='L' else (94.8,120.7)
        shell('seatBase'+side,(216.9,a,5.7),(228.1,b,7.5),'.52 .60 .64')
    for key,(_,radius,width) in WHEELS.items():
        r,w=radius*.001,width*.001
        wheel=tag(body,'body',name=prefix+key,pos=ORIGIN[key])
        groups[key]=wheel
        rear=key.startswith('rear'); name=prefix+key+'Spin'
        tag(wheel,'joint',name=name,type='hinge',axis=(0,1,0),damping=.00025 if rear else .00004,armature=.00004)
        tag(wheel,'inertial',pos=(0,0,0),mass=.055,diaginertia=(.00004,.000065,.00004))
        geo(wheel,prefix+key+'Tyre','cylinder',(0,0,0),(r,w/2),'.08 .10 .13',
            euler=(math.pi/2,0,0),priority=2,condim=4,friction=(1.08 if rear else .14,.0006,.0001),**collision)
        if not parts:
            geo(wheel,None,'cylinder',(0,0,0),(r*.65,w/2+.0003),'.49 .55 .60',vis=True,euler=(math.pi/2,0,0))
        if rear:tag(actuators,'velocity',name=prefix+key,joint=name,kv=.034,ctrlrange=(-17,17),forcerange=(-.21,.21))
    gate=tag(body,'body',name=prefix+'gate',pos=ORIGIN['tilt'])
    groups['tilt']=gate
    tag(gate,'joint',name=prefix+'tilt',type='hinge',axis=(0,-1,0),range=(0,OPEN),damping=.016,armature=.0005)
    tag(gate,'inertial',pos=(0.035187297383325204, 0.09220837210957504, -0.018431633612779823),mass=0.03145591738173493,fullinertia=(0.00016991657719680984, 1.6002176343964842e-05, 0.00018285252145414902, -1.0245531547972068e-05, 1.5694801719665384e-06, 4.500373676737958e-06))
    _gate(asset,gate,prefix,tag,geo,box,collision)
    tag(actuators,'position',name=prefix+'gateServo',joint=prefix+'tilt',kp=4.8,kv=.115,
        ctrlrange=(0,OPEN),forcerange=(-.23,.23))
    for k,dest,data,ext in parts:
        if not prefix:
            assets[k+ext]=data
            tag(asset,'mesh',name=k,file=k+ext,inertia='shell',maxhullvert=48)
        geo(groups[dest],prefix+k,'mesh',None,None,_paint(k,prefix),mesh=k,vis=True)
def _poly(asset,parent,prefix,tag,geo,collision,key,xyz_body,color):
    # Convex patches only: MuJoCo forms independent hulls. A single V hull
    # would fill the storage pocket and make open/closing tests meaningless.
    if not prefix:
        pts=np.unique(np.asarray(xyz_body).reshape(-1,3),axis=0)
        tag(asset,'mesh',name='col_'+key,vertex=pts.flatten())
    geo(parent,prefix+key,'mesh',None,None,color,mesh='col_'+key,**collision)

def _forks(asset,parent,prefix,tag,geo,collision,color):
    # Actual CAD trim lines on P02/P03. The recessed tab inside P01 is already
    # in the pan collider; holes/bores are filled on collision shapes only.
    def cut(y,k):
        return -18.1+(y-62.5)*k*math.tan(math.radians(20))+2.1/math.cos(math.radians(20))+2.65
    def prism(key,outline,z0,z1):
        pts=[xyz((x,y,z)) for x,y in outline for z in (z0,z1)]
        _poly(asset,parent,prefix,tag,geo,collision,key,pts,color)
    # Exact intersection of x=-(y+10)*5.25 and x=cut(y,-1).
    yi=-10-cut(-10,-1)/(5.25-math.tan(math.radians(20)))
    prism('fork1',[(cut(5,-1),5),(cut(yi,-1),yi),(52.5,-20),(57.8,-20),(57.8,5)],0.,15.)
    yj=120+(10-cut(120,1))/math.tan(math.radians(20))
    prism('fork-1',[(10,120),(10,yj),(cut(150,1),150),(57.8,150),(57.8,120)],5.,15.)
    prism('forkStep',[(20,120),(20,150),(57.8,150),(57.8,120)],0.,5.)

def _gate(ass,mount,prefix,tag,geo,box,collision):
    # V07R20: faces 20 degrees relative to transverse axis; tangent fillets,
    # low shortened right guide, diagonal bridge and ramped high horn ear.
    color='.98 .43 .08'
    def rot(p):
        return xyz(p)-ORIGIN['tilt']
    def patch(key,points):
        _poly(ass,mount,prefix,tag,geo,collision,'V_'+key,[rot(p) for p in points],color)
    def pole(key,x,y,r=2.1):
        geo(mount,prefix+'V_low_'+key,'cylinder',rot((x,y,8.3)),(.001*r,.0095),color,**collision)
    def line(name,A,B):
        x,y=A;u,v=B
        box(mount,prefix+'V_low_'+name,rot(((x+u)/2.,(y+v)/2.,8.3)),
            (.001*math.hypot(u-x,v-y),.0042,.019),color,euler=(0.,0.,math.atan2(y-v,x-u)),**collision)
    angle=math.radians(20);nose=(-18.1,62.5)
    pole('nose',*nose)
    for label,side,ye,R,xt in [('L',-1,-26.05,8.,58.5),('R',1,161.,9.,35.5)]:
        y0=ye-side*R*(1-math.sin(angle))
        x0=nose[0]+abs(y0-nose[1])*math.tan(angle)
        cx=x0+R*math.cos(angle);cy=ye-side*R
        line(label+'main',nose,(x0,y0))
        line(label+'end',(cx,ye),(xt,ye));pole(label+'tip',xt,ye)
        # 14 x 5 degree convex wedges, max sagitta < 0.011 mm at r=11.1.
        for i in range(14):
            pts=[]
            for j in (i,i+1):
                a=angle+math.radians(5*j)
                for r in (R-2.1,R+2.1):
                    for z in (-1.2,17.8):pts.append((cx-r*math.cos(a),cy+side*r*math.sin(a),z))
            patch(label+'arc'+str(i),pts)
    # Rounded diagonal transition and shoulder. Clip by the sloping top plane.
    def hull(A,B,r):
        a=math.atan2(B[1]-A[1],B[0]-A[0])
        return [(x+r*math.cos(a+t),y+r*math.sin(a+t)) for (x,y),phase in ((A,0.),(B,math.pi))
                for t in np.linspace(math.pi/2+phase,math.pi*1.5+phase,33)]
    def slices(path,x0,x1,breaks=()):
        for (x,y),(u,v) in zip(path,path[1:]+path[:1]):
            if x0<=x<=x1:yield x,y
            for s in (x0,*breaks,x1):
                if min(x,u)<s<max(x,u):yield s,y+(s-x)*(v-y)/(u-x)
    rail=hull((23.9,161.),(33.8,171.4),2.65)
    patch('bridge',[(x,y,z) for x,y in slices(rail,21.,37.,(14.+3.2*15.5/4.2,)) for z in (-1.2,min(21.,17.8+(x-14.)*4.2/15.5))])
    # Horn screw holes are not collision openings. A separate rear patch
    # prevents the underside ramp being spuriously filled by a convex hull.
    pad=hull((30.5,171.4),(58.2,171.4),2.8)
    for label,lo,hi,breaks in [('earA',27.7,28.,()),('earB',28.,52.,(32.+.8/.85,37.9,40.4)),('earC',52.,61.,(57.4,60.))]:
        pts=[]
        for x,y in slices(pad,lo,hi,breaks):
            low=max(-1.2,min(15.,-2.+.85*(x-32.)))
            high=17.8 if x<=28. else min(17.8+(x-28.)*14/9.9,31.8+(x-37.9)*1.29/2.5,33.09,33.09-(x-57.4)*1.29/2.6,31.8-(x-60.)*.56)
            pts.extend([(x,y,low),(x,y,high)])
        patch(label,pts)