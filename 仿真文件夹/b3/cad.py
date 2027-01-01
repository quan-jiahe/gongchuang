"""Read local SolidWorks tessellations, never write or transmit geometry."""
from pathlib import Path
import csv, os, re, struct
import numpy as np

WHEELS={
 'rearL':(-.08865,.10630,.0425,.0425,.0415),
 'rearR':(-.08895,-.10630,.0425,.0425,.0415),
 'frontL':(.00370,.10325,.035,.035,.0354),
 'frontR':(.00370,-.10325,.035,.035,.0354),
}
PIVOT=(.064,-.0956,.0387)
def directory(path=None):
    if path=='off':return None
    raw = path or os.environ.get('B3_CAD')
    if not raw:
        return None
    p = Path(raw).expanduser()
    if (p/'assembly.tsv').is_file():return p
    if path or os.environ.get('B3_CAD'):raise FileNotFoundError(p/'assembly.tsv')
    return None

def group(name,cy):
    if 'lunzi-' in name:return 'rear'+('L' if cy < -291.418 else 'R')
    if '70mm.stp-' in name:return 'front'+('L' if cy < -291.418 else 'R')
    if name.startswith('抓取框-'):return 'gate'
    return 'body'

def color(name):
    for key,c in [('lunzi','0.075 0.088 0.10'),('70mm','0.14 0.17 0.22'),('抓取框','0.95 0.53 0.12'),
                  ('shangceng','0.27 0.48 0.69'),('零件2','0.09 0.29 0.46'),('电池','0.19 0.23 0.29'),
                  ('JGB','0.74 0.72 0.66'),('MG','0.20 0.23 0.32'),('stm32','0.08 0.46 0.31'),
                  ('XL4015','0.06 0.38 0.30'),('maix','0.18 0.25 0.35')]:
        if key in name:return c
    return '0.49 0.59 0.65'

def load(path):
    if path is None:return []
    out=[]
    with (path/'assembly.tsv').open(encoding='utf-8-sig') as stream:
        for r in csv.DictReader(stream,delimiter='\t'):
            key=r['id']
            if not re.fullmatch('part[0-9]{3,5}',key):raise ValueError('Invalid mesh ID')
            src=path/(key+'.stl')
            if src.stat().st_size>80_000_000:raise ValueError('Unusually large STL')
            buf=bytearray(src.read_bytes())
            n=struct.unpack_from('<I',buf,80)[0]
            if len(buf)!=84+50*n or int(r['triangles'])!=n:raise ValueError('STL count: '+key)
            rec=np.frombuffer(buf,offset=84,dtype=[('normal','<f4',(3,)),('v','<f4',(3,3)),('flag','<u2')])
            v=rec['v']
            if not np.isfinite(v).all():raise ValueError('STL vertices: '+key)
            name=r['name']
            dest=group(name,(float(r['minY'])+float(r['maxY']))/2)
            # Drawing mm -> vehicle metres: +X forward, +Y left, +Z up.
            # Adjust ~1.95 mm difference between front/rear tyre bottoms.
            v[:]=(v-[570.197,-291.418,1722.874])*[-.001,-.001,.001]
            x,z=v[:,:,0].copy(),v[:,:,2].copy()
            a=.02108
            v[:,:,0]=np.cos(a)*x-np.sin(a)*(z-.035)
            v[:,:,2]=np.sin(a)*(x-.0037)+np.cos(a)*(z-.035)+.035
            if np.abs(v).max()>.33:raise ValueError('Assembly datum does not match B3: '+key)
            if dest in WHEELS:
                v[:]-=(v.min((0,1))+v.max((0,1)))/2
            elif dest=='gate':v[:]-=PIVOT
            normals=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
            rec['normal'][:]=normals/np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-16)
            out.append((key,dest,color(name),bytes(buf)))
    groups={t[1] for t in out}
    if len(out)<10 or not (set(WHEELS)|{'gate','body'})<=groups:
        raise ValueError('Incomplete CAD export: expected four wheel meshes, body and pushing gate')
    return out

