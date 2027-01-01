"""Closed-loop, image-space bench. No simulator, real motion, camera or serial port.
Policy changes the next image, not just the report. Detection boxes are synthetic,
zone selection, HSV processing, legacy encode and state transitions use real code.
"""
import cv2
import numpy as np
from strategy import Match
from fixtures import evidence
from wire import *
from record_pi import pack
from rescue_perception import Detection,Block

def zone(team,offset,bottom):
    canvas=np.full((480,640,3),(0,0,175),dtype=np.uint8)
    c=0 if team==1 else 113
    x=320+offset
    canvas[bottom-80:bottom,x-60:x+60]=(c,230,200)
    canvas[bottom-80:bottom,x+74:x+194]=(c,230,200)
    canvas[bottom-80:bottom,x+60:x+74]=(0,0,15)
    canvas[bottom:bottom+12,x-60:x+194]=(145,230,220)
    return cv2.cvtColor(canvas,cv2.COLOR_HSV2BGR)

def exercise(team,spawn,fault=None):
    m=Match(team,spawn,deadband=24,stop=388,lip=328,fixture=True)
    x=(-110,-48,62,106)[spawn-1];y=200
    off=-64 if team==1 else 54;bottom=214
    out=[];log=[];gate=False
    for n in range(100):
        code=m.mode()
        frame=zone(team,off,bottom)
        ds=[] if gate else [Detection(Block.GREEN,.95,300+x,y-40,340+x,y)]
        if fault=='danger' and n==5:ds.append(Detection(Block.DANGER,.9,245,350,285,390))
        row=pack(frame,ds,n,n*50,n*50,team,spawn,code,True,{})
        row.update(fixture=True,estop=False,start=n==0,moving=True,edge=False,opponent=False,
                   enemy_zone=False,contact=False,safe=True,left_start=n>2,
                   ids=['green-1'] if row['load'] else [])
        if gate and fault!='hidden':
            proof=evidence(team,n,1,'G',['green-1'])
            if fault=='half':proof['items'][0]['box'][0]=-4
            row['proof']=proof
        act=m.accept(row)
        # Same path as board receiver. Every diagnostic packet is marked HOLD.
        seq,age,side,req,r,bag,hold=parse(observe(row))
        if not hold or seq!=n or age!=0 or side!=team or req!=code:raise ValueError('bridge failure')
        log.append(row);out.append(act)
        if act.phase=='LOCK' or not act.first:break
        if act.intent in ('ALIGN_L','ALIGN_R'):
            dx=18 if act.intent=='ALIGN_L' else -18
            if code==3:off+=dx
            else:x+=dx
        if act.intent=='APPROACH':y+=18
        if act.intent=='GROUND_PUSH':bottom+=14
        if act.phase=='VERIFY':gate=True
    return log,out

if __name__=='__main__':
    for a in (1,2):
        for b in range(1,5):
            f,o=exercise(a,b);print(a,b,len(f),o[-1]);assert o[-1].estimate==5
