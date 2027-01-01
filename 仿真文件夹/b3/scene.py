"""MJCF generation. No position editing during normal drive; contact drives the payload."""
import xml.etree.ElementTree as ET
from math import pi
import numpy as np
import mujoco as mj
from . import cad, v03
from .field import STARTS, COLORS, strips, layout, corners

def fmt(a):
    if isinstance(a,str):return a
    if np.isscalar(a):return str(a)
    return ' '.join(f'{x:.9g}' for x in a)
def tag(p,kind,**kw):return ET.SubElement(p,kind,{k:fmt(v) for k,v in kw.items() if v is not None})
def geo(p,name,shape,pos,size,color,vis=False,hidden=False,**kw):
    if vis: kw.update(contype=0,conaffinity=0,group=2,mass=0)
    if hidden:kw.update(group=3)
    return tag(p,'geom',name=name,type=shape,pos=pos,size=size,rgba=color+(' 0' if hidden else ' 1'),**kw)
def box(p,name,pos,dims,color,**kw):return geo(p,name,'box',pos,np.array(dims)/2,color,**kw)

def scene(cad_path='off',lip=.010,wall=.055,opponent=True):
    if not .002<=lip<=.030 or not .015<=wall<.1:raise ValueError('Check lip and wall heights in metres')
    parts=v03.meshes(cad_path) if v03.ACTIVE else cad.load(cad.directory(cad_path)); assets={}
    root=ET.Element('mujoco',model='B3 Rescue')
    tag(root,'compiler',angle='radian',autolimits='true',inertiafromgeom='auto')
    tag(root,'option',timestep=.002,integrator='implicitfast',cone='elliptic',iterations=30,
        tolerance=1e-7,gravity=(0,0,-9.81))
    tag(root,'statistic',center=(0,0,.02),extent=3.8)
    visual=tag(root,'visual')
    tag(visual,'global',offwidth=1440,offheight=1080,azimuth=90,elevation=-58)
    tag(visual,'quality',shadowsize=2048,offsamples=4)
    tag(visual,'headlight',ambient=(.38,.38,.38),diffuse=(.50,.50,.50),specular=(.10,.10,.10))
    tag(visual,'map',znear=.001,zfar=6)
    default=tag(root,'default')
    tag(default,'geom',solref=(.008,1),solimp=(.93,.98,.001),friction=(.62,.002,.00025),condim=3)
    asset=tag(root,'asset')
    tag(asset,'texture',type='skybox',builtin='gradient',rgb1=(.16,.23,.32),rgb2=(.06,.09,.12),width=128,height=512)
    world=tag(root,'worldbody')
    tag(world,'light',pos=(.7,-.6,3),dir=(-.18,.18,-1),diffuse=(.65,.65,.65),castshadow='true')
    tag(world,'camera',name='top',pos=(0,0,4.05),xyaxes=(1,0,0,0,1,0),fovy=44)
    tag(world,'camera',name='orbit',pos=(2.8,-3.6,3.85),xyaxes=(.789,.614,0,-.406,.522,.751),fovy=45)
    box(world,'floor',(0,0,-.025),(3,3,.05),'.83 .85 .84',friction=(.48,.001,.0001))
    for s in (-1,1):
        for side,pos,dims in [('x',(s*1.5075,0,wall/2),(.015,3.03,wall)),('y',(0,s*1.5075,wall/2),(3,.015,wall))]:
            box(world,f'perimeter{side}{s}',pos,dims,'.23 .29 .35')
    for i,(x,y) in enumerate(STARTS,1):
        box(world,'start'+str(i),(x,y,.00008),(.3,.3,.0001),'.85 .035 .73',vis=True)
        for j in ('bc','abdeg','abcdg','bcfg')[i-1]:
            px,py,w,h={'a':(0,.06,.075,.011),'b':(.035,.03,.011,.06),'c':(.035,-.03,.011,.06),
                      'd':(0,-.06,.075,.011),'e':(-.035,-.03,.011,.06),'f':(-.035,.03,.011,.06),
                      'g':(0,0,.075,.011)}[j]
            box(world,None,(x+px,y+py,.0002),(w,h,.0001),'.12 .10 .18',vis=True)
    for i,(x,y,w,h) in enumerate(strips()):
        box(world,f'bump{i}',(x,y,.005),(w,h,.01),'.71 .68 .56',friction=(.75,.002,.0003))
    purple='.39 .065 .58'
    for team,s in [('red',1),('blue',-1)]:
        box(world,team,(0,1.32*s,.00012),(.60,.30,.0002),COLORS[team],vis=True)
        box(world,team+'Divider',(0,1.32*s,.014),(.020,.30,.028),'.08 .08 .09')
        box(world,team+'Back',(0,1.485*s,.015),(.66,.03,.030),purple)
        for j in [-1,1]:box(world,team+str(j),(.315*j,1.32*s,.015),(.03,.30,.030),purple)
        v=[(x,s*y,z) for x in [-.33,.33] for y,z in [(1.14,0),(1.17,0),(1.17,lip)]]
        tag(asset,'mesh',name=team+'Lip',vertex=np.ravel(v))
        geo(world,team+'Ramp','mesh',None,None,purple,mesh=team+'Lip',friction=(.48,.001,.0001))
    for axis in [0,1]:
        for j in range(-14,15):
            if axis==1 and abs(j)>=11:continue
            box(world,None,((j*.10,0,.0001) if axis==0 else (0,j*.10,.0001)),
                ((.052,.002,.00008) if axis==0 else (.002,.052,.00008)),'.48 .52 .55',vis=True)
    # Live opponent on independent rigid-body wheels and controller.
    actuators=tag(root,'actuator')
    for car in range(1+int(opponent)):
        prefix='rival_' if car else ''
        body=tag(world,'body',name=prefix+'car',pos=(-1.35 if not car else 1.35,1.35 if not car else -1.35,.001))
        tag(body,'freejoint',name=prefix+'root')
        if v03.ACTIVE:
            v03.build(tag,geo,box,asset,body,prefix,actuators,parts,assets)
            continue
        tag(body,'inertial',pos=(-.025,0,.073),mass=1.03,diaginertia=(.0051,.0076,.0095))
        groups={'body':body}
        if not car:
            tag(body,'camera',name='camera',pos=(.104,0,.135),xyaxes=(0,-1,0,.342,0,.94),fovy=55)
            tag(body,'camera',name='detail',pos=(.38,-.44,.35),xyaxes=(.757,.654,0,-.275,.319,.908),fovy=38)
            tag(body,'camera',name='follow',pos=(-.49,0,.40),xyaxes=(0,-1,0,.46,0,.89),fovy=57)
        detailed=bool(parts) and not car
        # Collision envelope from the actual SW assembly. Robot body + open split bumper.
        col='.82 .30 .18' if car else '.095 .31 .47'
        box(body,prefix+'pan',(-.042,0,.023),(.192,.16,.006),col,hidden=detailed)
        box(body,prefix+'frame',(-.044,0,.062),(.181,.14,.072),col,hidden=detailed)
        box(body,prefix+'upper',(-.040,0,.102),(.1875,.240,.005),col,hidden=detailed)
        box(body,prefix+'battery',(-.077,0,.142),(.056,.056,.076),'.17 .22 .29',hidden=detailed)
        for side in (-1,1):
            xend=.1337 if side==1 else .114
            box(body,prefix+'fork'+str(side),((xend+.052)/2,side*.066,.026),(xend-.052,.023,.009),
                col,hidden=detailed)
        if not detailed:
            for s in (-1,1):
                box(body,None,(-.031,s*.08,.108),(.09,.058,.003),'.075 .44 .30',vis=True)
                for i in range(4):box(body,None,(-.058+.017*i,s*.08,.113),(.011,.031,.006),'.15 .17 .2',vis=True)
            box(body,None,(.060,0,.127),(.021,.052,.047),'.17 .21 .29',vis=True)
            geo(body,None,'cylinder',(.077,0,.138),(.013,.012),'.09 .11 .14',vis=True,euler=(0,pi/2,0))
        # +Y axis positive rotation produces +X driving. Passive front omni approximation:
        # roll about a free axle; low-friction tyres let the base pivot without skid-lock.
        for key,(x,y,z,r,w) in cad.WHEELS.items():
            wheel=tag(body,'body',name=prefix+key,pos=(x,y,z))
            groups[key]=wheel
            rear=key.startswith('rear');name=prefix+key+'Spin'
            tag(wheel,'joint',name=name,type='hinge',axis=(0,1,0),damping=.00025 if rear else .00004,armature=.00004)
            tag(wheel,'inertial',pos=(0,0,0),mass=.055,diaginertia=(.00004,.000065,.00004))
            geo(wheel,prefix+key+'Tyre','cylinder',(0,0,0),(r,w/2),'.08 .10 .13',euler=(pi/2,0,0),
                hidden=detailed,priority=2,condim=4,friction=(1.08 if rear else .14,.0006,.0001))
            if not detailed:
                geo(wheel,None,'cylinder',(0,0,0),(r*.65,w/2+.001),'.62 .70 .73',vis=True,euler=(pi/2,0,0))
                box(wheel,None,(0,np.sign(y)*(w/2+.002),0),(r*1.17,.002,.005),col,vis=True)
            if rear:tag(actuators,'velocity',name=prefix+key,joint=name,kv=.034,ctrlrange=(-17,17),forcerange=(-.21,.21))
        gate=tag(body,'body',name=prefix+'gate',pos=cad.PIVOT)
        groups['gate']=gate
        tag(gate,'joint',name=prefix+'tilt',type='hinge',axis=(0,1,0),range=(-.78,.41),damping=.016,armature=.0005)
        tag(gate,'inertial',pos=(.053,.053,.007),mass=.045,diaginertia=(.00015,.00008,.00018))
        box(gate,prefix+'bar',(.072,.0725,.012),(.005,.150,.010),'.95 .5 .1',hidden=detailed)
        box(gate,prefix+'link',(.036,0,.006),(.073,.005,.010),'.95 .5 .1',hidden=detailed,euler=(0,-.155,0))
        tag(actuators,'position',name=prefix+'gateServo',joint=prefix+'tilt',kp=4.8,kv=.115,
            ctrlrange=(-.75,.4),forcerange=(-.23,.23))
        if detailed:
            for key,dest,color,data in parts:
                filename=key+'.stl';assets[filename]=data
                tag(asset,'mesh',name=key,file=filename,inertia='shell',maxhullvert=48)
                geo(groups[dest],key,'mesh',None,None,color,mesh=key,vis=True)
    tag(asset,'mesh',name='tetra',vertex=corners('black').ravel())
    for i,t in enumerate(layout()):
        body=tag(world,'body',name='item'+str(i),gravcomp=1,pos=(t.x,t.y,.0002 if t.kind=='black' else .0202),euler=(0,0,t.yaw))
        tag(body,'freejoint',name=f'free{i}')
        attrs=dict(mass={'green':.030,'black':.014,'orange':.053,'danger':.030}[t.kind],
                   friction=(.43,.0004,.00005),priority=1)
        if t.kind=='black':geo(body,'shape'+str(i),'mesh',None,None,COLORS[t.kind],mesh='tetra',**attrs)
        else:box(body,'shape'+str(i),(0,0,0),t.size,COLORS[t.kind],**attrs)
    return mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'),assets=assets),len(parts)

