"""Read-only image-space hints. No metric clearance or actuator commands."""
from range_order import KINDS, tied

GREEN_MIN = .25
SIDE, DEPTH = 2.8, .8
DANGER_X, DANGER_Y = 4., 1.5
CORRIDOR = 1.8
HOLD_S = .45


def classify(cv, image, boxes, order, hints=()):
    """Use raw pixels consistently, including unranked/occluded neighbours."""
    if order['status'] in ('stale', 'unsupported'):
        return []
    ranks = {v['box_index']: v['rank'] for v in order['items']}
    bands = {v['box_index']: (v['band'] or '')[:1].upper() for v in order['items']}
    skipped = {v['box_index']: v['reason'] for v in order['skipped']}
    obstacles = [*boxes, *hints]
    out = []
    for i, g in enumerate(boxes):
        if g['kind'] != 'green':
            continue
        x,t,r,b = g['xyxy']
        w,h,c = r-x,b-t,(x+r)/2
        if min(w,h) <= 0:
            continue
        q = dict(index=i, rank=ranks.get(i), band=bands.get(i,''), state='UNKNOWN', reason=skipped.get(i),
                 center=(c,b), size=(w,h))
        out.append(q)
        if skipped.get(i) == 'danger_conflict':
            q.update(state='DANGER')
            continue
        if i not in ranks or x < 5 or r > 635:
            q['reason'] = skipped.get(i,'edge')
            continue
        crop = image[round(t):round(b),round(x):round(r)]
        mask = cv.inRange(cv.cvtColor(crop,cv.COLOR_BGR2HSV),(36,45,30),(92,255,255))
        q['green'] = cv.countNonZero(mask)/mask.size
        bad_target = q['green'] < GREEN_MIN or not .55 <= w/h <= 1.55
        uncertain = False
        sides = {}
        rear = blocked = danger = False
        for j,o in enumerate(obstacles):
            if j == i or o['kind'] not in KINDS:
                continue
            l,a,u,d = o['xyxy']
            dx = ((l+u)/2-c)/w
            dy = (d-b)/h
            # Include wide objects whose nearest edge reaches into the path.
            edge = max(l-c,c-u,0)/w
            inline = edge < .5
            front = d>b and not tied(d-b,h,d-a)
            if o['kind']=='danger' and ((edge<DANGER_X and abs(dy)<DANGER_Y)
                                        or (front and edge<CORRIDOR)):
                danger = True
                continue
            if front and edge<CORRIDOR:
                blocked = True
            if inline and -1.25<=dy<=0:
                rear = True
                continue
            if edge>=SIDE or abs(dy)>DEPTH:
                continue
            if j>=len(boxes) or j in skipped or inline:
                uncertain = True
                continue
            side = 'R' if dx>0 else 'L'
            gap = l-r if dx>0 else x-u
            if side not in sides or gap<sides[side][0]:
                sides[side] = (gap,j)
        if danger:
            q.update(state='DANGER',reason='danger_near')
        elif bad_target:
            q.update(reason='color_or_shape')
        elif blocked or len(sides)>1:
            q.update(state='PILE',reason='path' if blocked else 'both_sides')
        elif rear:
            q.update(state='REAR',reason='behind')
        elif uncertain:
            q.update(reason='occlusion')
        elif sides:
            side,(gap,j) = next(iter(sides.items()))
            l,a,u,d = boxes[j]['xyxy']
            if gap<2 or min(b,d)<=max(t,a):
                q.update(state='PILE',reason='no_visible_gap')
            else:
                # Bias toward the neighbour but keep the marker inside the gap.
                aim = (r+.65*gap if side=='R' else x-.65*gap,
                       (max(t,a)+min(b,d))/2)
                q.update(state='PEEL',side=side,aim=tuple(map(round,aim)),neighbor=j)
        else:
            q.update(state='ISO')
    return out


class Preview:
    """Briefly veto recommendations after a nearby risk disappears."""
    def __init__(self):
        self.history = []
        self.last = None

    def update(self,cv,image,boxes,order,hints=()):
        now = order['stamp']
        if self.last is None or now<=self.last or now-self.last>HOLD_S:
            self.history.clear()
        self.last = now
        self.history = [v for v in self.history if now-v[0]<=HOLD_S]
        rows = classify(cv,image,boxes,order,hints)
        fresh = []
        for q in rows:
            c,b = q['center']
            w,h = q['size']
            if q['state']!='ISO':
                fresh.append((now,c,b,q.get('side')))
            if q['state'] in ('ISO','PEEL') and any(
                    abs(c-x)<.7*w and abs(b-y)<.75*h and
                    (not side or side!=q.get('side')) for _,x,y,side in self.history):
                q.update(state='UNKNOWN',reason='recent_risk')
                q.pop('aim',None)
                q.pop('side',None)
        self.history.extend(fresh)
        candidates = [q for q in rows if q['state'] in ('ISO','PEEL')]
        best = min(candidates,key=lambda q:(q['state']!='ISO',q['rank'],
                                            abs(q['center'][0]-320)),default=None)
        return rows,best


COLORS = dict(ISO=(60,255,80), PEEL=(0,230,255), REAR=(0,140,255),
              PILE=(190,190,190), UNKNOWN=(240,140,230), DANGER=(20,30,255))


def label(q):
    if q['state']=='UNKNOWN':
        return {'recent_risk':'HOLD','edge':'CLIP','overlap':'OCCLUDED',
                'occlusion':'OCCLUDED','color_or_shape':'CHECK HSV/BOX'}.get(q['reason'],'UNKNOWN')
    return q['state'] + ('-'+q['side'] if q['state']=='PEEL' else '')


def paint_plan(cv,image,boxes,rows,best,ms):
    def text(s,x,y,color):
        for ink,n in [((12,12,12),3),(color,1)]:
            cv.putText(image,s,(x,y),0,.44,ink,n,cv.LINE_AA)
    for q in rows:
        x,t,r,b = map(round,boxes[q['index']]['xyxy'])
        color = COLORS[q['state']]
        cv.rectangle(image,(x,t),(r,b),color,2 if q is best else 1)
        if q['state']=='DANGER':
            w,h = q['size']
            c = q['center'][0]
            if min(w,h)>0:
                cv.rectangle(image,(round(c-DANGER_X*w),round(b-DANGER_Y*h)),
                             (round(c+DANGER_X*w),round(b+DANGER_Y*h)),(55,55,175),1)
            cv.line(image,(x,t),(r,b),color,2)
            cv.line(image,(x,b),(r,t),color,2)
        s = ('*' if q is best else '')+str(q['rank'] or '?')+q['band']+':'+label(q)
        text(s,max(0,min(640-cv.getTextSize(s,0,.44,1)[0][0]-2,x)),min(475,b+15),color)
    if best and 'aim' in best:
        for color,n in [((0,0,0),4),((0,0,255),2)]:
            cv.drawMarker(image,best['aim'],color,cv.MARKER_CROSS,17,n)
    title = label(best) if best else 'WAIT'
    text(f'PICK {title}   {ms:.1f} ms   VIEW ONLY',10,42,
         COLORS[best['state']] if best else (255,255,255))



