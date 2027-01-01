"""Offline regression on original VNC screenshots. No inference or camera."""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]))
from gate_preview import GatePreview,measure

# Camera offsets in VNC, desired visual states and approximate visible
# detector rectangles manually transcribed in 640x480 coordinates.
CASES = [
    ((2,77),'FAR','OUTSIDE',[(251,136,332,228),(172,91,249,158),(288,78,345,137)]),
    ((5,70),'LIMIT','OUTER EDGE',[(249,245,390,357),(218,97,296,169),(299,76,355,139)]),
    ((16,73),'SINGLE','FULL',[(233,338,426,477),(217,97,296,168),(299,75,355,140)]),
    ((5,62),'DOWN','GREEN VISIBLE',[(218,97,296,169),(299,76,355,140)]),
    ((282,331),'ENTERING','TOP EARLY',[(266,165,370,285),(290,78,345,141)]),
    ((315,325),'MULTIPLE','LONG GREEN',[(245,220,362,319),(289,79,346,140)]),
    ((224,199),'BLOCKED','ORANGE',[(289,78,345,140),(534,138,637,213)]),
    ((139,208),'DOWN','GREEN VISIBLE',[(292,79,347,140),(546,122,640,213)]),
]


def main():
    history=GatePreview()
    for i,((x,y),state,reason,rects) in enumerate(CASES,1):
        screenshot=cv2.imdecode(np.frombuffer((ROOT/'screens'/f'{i}.png').read_bytes(),np.uint8),1)
        frame=screenshot[y:y+480,x:x+640]
        boxes=[dict(kind='green',xyxy=r) for r in rects]
        if i!=8:
            boxes.append(dict(kind='black',xyxy=(404,118,455,170)))
        if i>=3:
            orange={7:(243,164,371,300),8:(338,96,474,172)}.get(i,(164,62,270,132))
            boxes.append(dict(kind='orange',xyxy=orange))
        for scale in (.85,.90,1,1.10,1.15):
            sample=cv2.convertScaleAbs(frame,alpha=scale)
            for detections in ([],boxes):
                obs=measure(sample,detections)
                assert obs['pocket']==state,(i,scale,obs)
                assert obs['reason']==reason or (i==5 and obs['reason']=='DARK FACE'),(i,scale,obs)
        first=GatePreview().update(frame,boxes,1.,1.035)
        assert not first['ready']
        assert first['locked']==(i==6),(i,first)
        # Exercise persistence separately from each standalone classification.
        # Image order here is a test, not a time-stamped video.
        if i>=5:
            current=history.update(frame,boxes,i,i+.035)
            assert current['locked']==(i>=6) and not current['ready'],current
        print(i,first)


if __name__=='__main__':
    main()
