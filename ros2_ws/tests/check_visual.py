"""Closed-loop virtual camera. Only boxes enter Guide, never ground truth."""
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/b3_robot'))
from b3_robot.visual_nav import Guide, project

CAL={'size':[640,480],'source':'synthetic'}
for pose,k,base in [(90,100,100),(0,45,50)]:
    CAL[str(pose)]=dict(matrix=[0,0,k,-k/300,0,320*k/300,0,1,-base],
                         hull=[[0,base+10],[640,base+10],[640,479],[0,479]])
    assert math.dist(project(CAL[str(pose)]['matrix'],260,base+k), (1,.2))<1e-6

SCENES=['direct','hidden','multiple','obstacle','late','search','combined']
def simulate(scene):
    guide=Guide(CAL)
    x=y=a=0.
    pose=90
    objects=[('green',1.65,.26)]
    if scene in ('multiple','combined'):
        objects.append(('green',2.3,-.75))
    if scene in ('obstacle','combined'):
        objects.append(('danger',.86,.14))
    rows=[]
    for i in range(230):
        now=i*.1
        boxes=[]
        for kind,ox,oy in objects:
            f=(ox-x)*math.cos(a)+(oy-y)*math.sin(a)
            l=-(ox-x)*math.sin(a)+(oy-y)*math.cos(a)
            if kind=='danger':
                assert math.hypot(f,l)>.19,(scene,'collision',i)
            if f<=.05:continue
            u=320-300*l/f
            b=100+100/f if pose==90 else 50+45/f
            if not (10<u<630 and b<479):continue
            if (scene in ('hidden','combined') and 9<=i<14 and kind=='green'
                    or scene=='search' and i<7):continue
            boxes.append(dict(kind=kind,confidence=.9,xyxy=[u-10,b-20,u+10,b]))
        frame=dict(width=640,height=480,stamp=now,boxes=boxes[::-1] if i%2 else boxes)
        if scene in ('late','combined') and 20<=i<24:frame['stamp']-=.6
        action=guide.step(frame,now,pose)['action']
        rows.append([round(x,3),round(y,3),round(a,3),pose,action,boxes])
        if action=='HOLD':
            assert pose==0 and .09<math.dist((x,y),objects[0][1:])<.20
            break
        if action=='LOOK_DOWN':pose=0
        elif action=='LOOK_UP':pose=90
        elif action.endswith('LEFT'):a+=.08
        elif action.endswith('RIGHT'):a-=.08
        elif action in ('APPROACH','PASS','COAST'):
            step=.016 if pose==0 or action=='COAST' else .036
            x+=step*math.cos(a)
            y+=step*math.sin(a)
    else:raise AssertionError((scene,rows[-1][:5],list(dict.fromkeys(r[4] for r in rows))))
    actions={r[4] for r in rows}
    if scene in ('late','combined'):assert 'STOP' in actions
    if scene=='hidden':assert 'COAST' in actions
    if scene in ('hidden','combined','search'):assert any(a.startswith('SCAN') for a in actions)
    if scene in ('obstacle','combined'):assert 'PASS' in actions
    print(scene,len(rows),'frames',round(math.dist((x,y),objects[0][1:]),3),'m',action)
    return dict(objects=objects,rows=rows)


if __name__=='__main__':
    result={scene:simulate(scene) for scene in SCENES}
    print('B3_VISUAL_SIM_OK')
    if '--html' in sys.argv:
        template=Path(__file__).with_name('replay.html').read_text(encoding='utf8')
        Path('visual-demo.html').write_text(template.replace('/*DATA*/',json.dumps(result)),encoding='utf8')
