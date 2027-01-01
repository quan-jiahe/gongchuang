"""Deterministic, labelled *synthetic* observations. Not a vehicle calibration."""
from wire import *
from strategy import Match,zone_for
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent

def frame(n,team=1,spawn=1,mode=1,target=1,x=0,y=212,load='',ids=None,danger=False,proof=None):
    raw=encode_report(Mode(mode),Report(Target(target),x,y,len(load),danger))
    return dict(ms=n*50,capture_ms=n*50,seq=n%65536,team=team,spawn=spawn,start=n==0,
        mode=mode,hex=raw.hex(),load=load,ids=ids,confident=True,proof=proof,fixture=True,
        estop=False,safe=True,edge=False,enemy_zone=False,opponent=False,contact=False,
        moving=True,left_start=n>=2)

def evidence(team,n,trip,load,ids):
    # Units arbitrary in this test plane. Not the field or a measured ROI.
    return dict(team=team,trip=trip,seq=n%65536,side=zone_for(load),source='fixture',
        interior=[0,0,290,300],crossed=True,stable=True,released=True,
        occluded=False,bounce=False,on_fence=False,
        items=[dict(id=uid,kind=k,box=[12+85*i,30,60+85*i,90]) for i,(uid,k) in enumerate(zip(ids,load))])

def scenario(team=1,spawn=1,trips=('G','GGB','O')):
    rows=[]
    for trip,load in enumerate(trips,1):
        ids=[f'{trip}-{i}' for i in range(len(load))]
        target={'G':1,'B':2,'O':3}[load[0]]
        mode=1 if trip==1 else 2
        for j,(x,y) in enumerate([(94,170),(70,200),(58,232),(4,268),(0,362)]):
            rows.append(frame(len(rows),team,spawn,mode,target,x,y,load if j==4 else '',ids if j==4 else None))
        for x,y in [(-70,192),(10,230),(2,336)]:
            rows.append(frame(len(rows),team,spawn,3,zone_for(load),x,y,load,ids))
        for j in range(6):
            rows.append(frame(len(rows),team,spawn,3,0,0,0,proof=evidence(team,len(rows),trip,load,ids)))
    return rows

def runner(rows,installation=None):
    first=rows[0]
    if installation is None:
        if not all(f.get('fixture') is True for f in rows):raise ValueError('非模拟记录不可使用样例像素')
        m=Match(first['team'],first['spawn'],deadband=32,stop=390,lip=330,fixture=True)
    else:
        c=installation['measured']
        m=Match(first['team'],first['spawn'],deadband=c['pixel_deadband'],stop=c['stop_y_px'],
                lip=c['lip_y_px'],exit_limit=c['start_exit_limit_ms'])
    return [m.accept(f) for f in rows]

def cases():
    for team in (1,2):
        for spawn in range(1,5):yield f'team{team}_start{spawn}',scenario(team,spawn)
    for what in ('danger','unknown','bounce','half','wrong','drop','stale','lost','edge','two_green','bad_crc','second_key'):
        r=scenario(trips=('G',))
        if what=='danger':r[3]=frame(3,target=0,y=0,danger=True)
        elif what=='unknown':
            for f in r[8:]:f['proof']=None
        elif what=='bounce':r[12]['proof']['bounce']=True
        elif what=='half':r[10]['proof']['items'][0]['box'][0]=-1
        elif what=='wrong':r[5]=frame(5,mode=3,target=5,load='G')
        elif what=='drop':r.pop(3)
        elif what=='stale':r[6]['capture_ms']-=200
        elif what=='lost':r[3]=frame(3,target=0,x=0,y=0)
        elif what=='edge':
            for f in r[3:]:f['edge']=True
        elif what=='two_green':r[4]=frame(4,load='GG')
        elif what=='bad_crc':r[2]['hex']=r[2]['hex'][:18]+'ff55'
        elif what=='second_key':r[2]['start']=True
        yield what,r

def dumps(rows):
    return ''.join(json.dumps(f,ensure_ascii=False,separators=(',',':'))+'\n' for f in rows)

def save():
    for label,r in cases():
        (ROOT/'inputs'/(label+'.jsonl')).write_text(dumps(r),encoding='utf8')
if __name__=='__main__':save()
