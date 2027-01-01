"""Read-only, operator-labelled 640x480 bursts and pre/post-trigger sequences."""
import argparse
from collections import deque
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import time
import zipfile

from green_samples import open_camera, timestamp

TITLE = 'B3 | Gate and fork samples'
PRE, POST = 1.5, 2.0
BURST = 12
MAX_FPS = 64  # hard memory bound, not a sampling target
NS = 1_000_000_000


def window_key(cv,title):
    """Qt may destroy the window during waitKey, before the visibility query."""
    key=chr(cv.waitKey(1)&255).lower()
    if key in ('q','\x1b'):
        return key,True
    try:
        visible=cv.getWindowProperty(title,cv.WND_PROP_VISIBLE)
    except cv.error as exc:
        if getattr(exc,'code',None)==-27 or '(-27:Null pointer)' in str(exc):
            return key,True
        raise
    return key,visible<=0


def step(tag, prompt, h1=210, gap=None):
    return dict(tag=tag, prompt=prompt, h1_target=h1, planned_gap_mm=gap)


PLAN = [
    step('OPEN_EMPTY','门全开，清空门内、门口及两叉周围'),
    step('APPROACH','单绿由远到近，经过门口时按空格'),
    step('LIMIT','单绿刚好能落门的最远位置'),
    step('INSIDE','单绿稳妥入框位置，居中'),
    step('FULL','单绿完全入框，保留下沿截断的画面'),
    step('LEFT_EDGE','单绿偏左，靠近左前叉内侧'),
    step('RIGHT_EDGE','单绿偏右，靠近右前叉内侧'),
    *[step(f'PAIR_{mm}mm',f'靠车绿块保持第 4 组位置，后方第二绿块边到边 {mm} mm',gap=mm)
      for mm in (0,10,20,30,40)],
    step('PAIR_SIDE','两绿左右紧贴并排'),
    step('GREEN_ORANGE','靠车绿块，后方紧贴橙色长方体'),
    step('GREEN_BLACK','靠车绿块，后方紧贴黑色三棱锥'),
    step('GREEN_BLUE','绿块旁放浅蓝危险块，仅静态摆放'),
    *[step(f'FORK_{side}_{phase}',f'{name}前叉，{desc}')
      for side,name in [('L','左'),('R','右')]
      for phase,desc in [('BEFORE','两绿前后贴紧，靠车块对准叉尖，还未接触'),
                         ('CONTACT','模拟拨开过程，靠车块到叉边时按空格'),
                         ('AFTER','拨开后保持两块位置，确认是否分离')]],
    step('OPEN_RETURN','再次回到开门空框，检查复位偏差'),
    step('DOWN_EMPTY','门放平，门内、门外都空',120),
    step('DOWN_OUTSIDE','门放平，绿块在门外紧靠门杆',120),
    step('DOWN_SINGLE','门放平，框内一绿，框外空',120),
    step('DOWN_PAIR','门放平，一绿在内，另一绿在外',120),
    step('EMPTY_SWEEP','选拍空框门杆轨迹，门杆经过中间位置时按空格，角度随时间变化',None),
]


def dumps(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)


def camera_info(cv,cam):
    # Backend-reported values, not inferred physical measurements.
    info={}
    for prop in ('FRAME_WIDTH','FRAME_HEIGHT','FOURCC','FPS','BUFFERSIZE','EXPOSURE',
                 'AUTO_EXPOSURE','GAIN','AUTO_WB','WB_TEMPERATURE','FOCUS','AUTOFOCUS'):
        code=getattr(cv,'CAP_PROP_'+prop,None)
        value=float(cam.get(code)) if code is not None else math.nan
        info[prop]=value if math.isfinite(value) else None
    return info


class Window:
    """Keep immutable camera frames. The trigger is the frame shown at keypress."""
    def __init__(self,pre=PRE,post=POST):
        self.pre=round(pre*NS)
        self.post=round(post*NS)
        self.buffer=deque()
        self.active=None
        self.truncated=False

    def push(self,frame):
        stamp=frame['read_ns']
        if self.active is None:
            self.buffer.append(frame)
            # Keep one earlier sample to prove the requested span was covered.
            while len(self.buffer)>1 and self.buffer[1]['read_ns']<=stamp-self.pre:
                self.buffer.popleft()
            if len(self.buffer)>MAX_FPS*4+2:
                self.buffer.popleft()
            return False
        if self.mode=='burst':
            self.active.append(frame)
            return len(self.active)>=BURST
        self.active.append(frame)
        if stamp>=self.trigger+self.post:
            return True
        if len(self.active)>=MAX_FPS*8+4:
            self.truncated=True
            return True
        return False

    def span(self):
        return (self.buffer[-1]['read_ns']-self.buffer[0]['read_ns'])/NS if self.buffer else 0

    def begin(self,mode):
        if self.active is not None or not self.buffer:
            return False
        if mode=='event' and self.span()*NS<self.pre:
            return False
        self.mode=mode
        self.trigger=self.buffer[-1]['read_ns']
        self.active=list(self.buffer) if mode=='event' else [self.buffer[-1]]
        self.buffer.clear()
        return True


def read_frame(cam,det,seq):
    ok,image=cam.read()
    stamp=time.monotonic_ns()
    if not ok or image.shape!=(480,640,3) or image.dtype.name!='uint8':
        raise RuntimeError('相机必须输出 640x480 BGR8')
    # Neither detector internals nor display annotations can touch this copy.
    raw=image.copy()
    wall=timestamp()
    t=time.monotonic_ns()
    detections=list(det.detect(image))
    end=time.monotonic_ns()
    boxes=[dict(kind=b.block.value,confidence=float(b.confidence),
                xyxy=list(map(float,(b.x1,b.y1,b.x2,b.y2)))) for b in detections]
    record=dict(seq=seq,read_ns=stamp,time=wall,inference_ms=(end-t)/1e6,
                boxes=boxes,image=raw)
    return record,image,detections


def save_take(cv,folder,number,index,window,truth,camera,complete):
    scenario=PLAN[index] if index is not None else step('OBSERVE','未标注过程',None)
    name=f'{number:03d}_{scenario["tag"]}'
    path=folder/name
    path.mkdir()
    rows=[]
    for j,frame in enumerate(window.active):
        ok,encoded=cv.imencode('.png',frame['image'],[cv.IMWRITE_PNG_COMPRESSION,1])
        if not ok:
            raise RuntimeError('PNG 编码失败')
        data=encoded.tobytes()
        file=f'{j:04d}.png'
        (path/file).write_bytes(data)
        row={k:v for k,v in frame.items() if k!='image'}
        rows.append(dict(row,file=file,dt_ms=(row['read_ns']-window.trigger)/1e6,
                         sha256=hashlib.sha256(data).hexdigest()))
    take=dict(name=name,step=index+1 if index is not None else None,scenario=scenario,mode=window.mode,
              complete=complete and not window.truncated,trigger_ns=window.trigger,
              manual_at_trigger=truth,camera_reported=camera,frames=rows)
    gaps=[(b['read_ns']-a['read_ns'])/1e6 for a,b in zip(rows,rows[1:])]
    timing=dict(first_ms=rows[0]['dt_ms'],last_ms=rows[-1]['dt_ms'],
                max_gap_ms=round(max(gaps,default=0),2),
                read_fps=round(1000*len(gaps)/sum(gaps),2) if sum(gaps) else None)
    take.update(timing)
    (path/'take.json').write_text(dumps(take),encoding='utf8')
    return dict(name=name,step=take['step'],frames=len(rows),complete=take['complete'],**timing)


def checkpoint(folder,session):
    tmp=folder/'session.json.tmp'
    tmp.write_text(dumps(session),encoding='utf8')
    tmp.replace(folder/'session.json')


def package(folder,destination,session):
    checkpoint(folder,session)
    target=destination/(folder.name+'.zip')
    staging=target.with_suffix('.zip.part')
    with zipfile.ZipFile(staging,'x',compression=zipfile.ZIP_STORED) as archive:
        archive.write(folder/'session.json','session.json')
        for take in session['takes']:
            for f in sorted((folder/take['name']).iterdir()):
                archive.write(f,f.relative_to(folder).as_posix())
    staging.rename(target)
    return target


def verify(path):
    import cv2
    import numpy as np
    count=0
    with zipfile.ZipFile(path) as z:
        session=json.loads(z.read('session.json'))
        for summary in session['takes']:
            key=summary['name']+'/'
            take=json.loads(z.read(key+'take.json'))
            rows=take['frames']
            if len(rows)!=summary['frames'] or sum(r['dt_ms']==0 for r in rows)!=1:
                raise ValueError(key+'帧数或触发点错误')
            if take['complete']:
                if take['mode']=='event' and (rows[0]['dt_ms']>-1000*session['pre_s']+.001 or
                                             rows[-1]['dt_ms']<1000*session['post_s']-.001):
                    raise ValueError(key+'前后时长不足')
                if take['mode']=='burst' and len(rows)!=session['burst_frames']:
                    raise ValueError(key+'连拍数量不足')
            else:
                print('未拍完',key)
            prev=-1
            for r in rows:
                raw=z.read(key+r['file'])
                if hashlib.sha256(raw).hexdigest()!=r['sha256']:
                    raise ValueError(key+r['file'])
                image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_UNCHANGED)
                if image is None or image.shape!=(480,640,3) or image.dtype!=np.uint8:
                    raise ValueError('尺寸或格式错误')
                if r['read_ns']<=prev or r['dt_ms']!=(r['read_ns']-take['trigger_ns'])/1e6:
                    raise ValueError('时间线错误')
                prev=r['read_ns']
                count+=1
    print('B3_GATE_SAMPLES_OK',len(session['takes']),'组',count,'帧')
    return count


def instruction(index,h2):
    s=PLAN[index]
    return f"{index+1:02d}/{len(PLAN)}  H2={h2}  H1={s['h1_target'] or '变动'}  {s['tag']}  {s['prompt']}"


def collect(cam,det,adapter,folder,session,index):
    cv=adapter.cv2
    cv.namedWindow(TITLE,cv.WINDOW_AUTOSIZE)
    print('先按提示摆放。回车连拍，空格保存前后过程，S 跳过，B 上一项，Q 打包。')
    print('Y/N/U 标记能否只框一绿（拨后组标记是否分离），M 确认间距已核实。未核实留空。',flush=True)
    h2=session['h2_target']
    seq=0
    last='-'
    previous=None
    while index<len(PLAN):
        prompt=instruction(index,h2)
        print(prompt,flush=True)
        current=PLAN[index]
        if hasattr(cv,'setWindowTitle'):
            try:
                cv.setWindowTitle(TITLE,prompt)
            except cv.error:
                pass  # Some HighGUI backends only support the terminal prompt.
        gap=current['planned_gap_mm']
        after=current['tag'].endswith('_AFTER')
        outcome='separated' if after else 'single_enclosure'
        truth={outcome:None,'gap_mm':None}
        window=Window(session['pre_s'],session['post_s'])
        warm=time.monotonic()+.5
        while True:
            seq+=1
            record,image,detections=read_frame(cam,det,seq)
            stamp=record['read_ns']
            done=window.push(record)
            fps=NS/max(1,stamp-previous) if previous else 0.
            previous=stamp
            adapter.paint(image,detections,fps,(time.monotonic_ns()-stamp)/1e6)
            ready=time.monotonic()>=warm
            if done:
                status='SAVING  wait for SAVED'
            elif window.active:
                status=f'CAPTURE {window.mode}  {len(window.active)}'
            elif not ready:
                status='WARMUP'
            else:
                status='ENTER burst   SPACE '+('ready' if window.span()>=session['pre_s'] else 'buffering')
            canvas=cv.copyMakeBorder(image,0,102,0,0,cv.BORDER_CONSTANT,value=(24,24,24))
            lines=[f"{index+1}/{len(PLAN)}   H2 {h2}   H1 {current['h1_target'] or 'VAR'}   {current['tag']}",
                   status+'    last '+last,
                   ('Separated' if after else 'Single')+' [Y/N/U] '+str(truth[outcome])+
                   ('    Gap mm [M] '+str(truth['gap_mm']) if gap is not None else ''),
                   f"S skip   B back   SAVED {len(session['takes'])}   "+
                   ('Q zip & quit' if session['takes'] or window.active else 'Q exit (NO ZIP)')]
            for j,line in enumerate(lines):
                cv.putText(canvas,line,(9,501+24*j),0,.54,(60,240,255) if j<2 else (222,222,222),1,cv.LINE_AA)
            cv.imshow(TITLE,canvas)
            key,quit_now=window_key(cv,TITLE)
            if window.active:
                if not done and not quit_now:
                    continue
                summary=save_take(cv,folder,len(session['takes'])+1,index,window,truth,camera,done)
                session['takes'].append(summary)
                checkpoint(folder,session)
                last=summary['name']
                print('SAVED',summary,flush=True)
                if summary['max_gap_ms']>150:
                    print('本组有较长帧间隔，可按 B 返回补拍。',flush=True)
                if quit_now:
                    return
                index+=1
                break
            if quit_now:
                return
            if key in ('b','s'):
                index=max(0,index-1) if key=='b' else index+1
                break
            if key in ('y','n','u'):
                truth[outcome]={'y':True,'n':False,'u':None}[key]
            if key=='m' and gap is not None:
                truth['gap_mm']=gap if truth['gap_mm'] is None else None
            if ready and key in (' ','\r','\n'):
                if window.begin('event' if key==' ' else 'burst'):
                    camera=camera_info(cv,cam)
                else:
                    print('请等 SPACE ready 再触发。',flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(prog='bash b3 gate-samples',description='仅相机，角度与场景由操作者确认')
    parser.add_argument('--list',action='store_true')
    parser.add_argument('--map',action='store_true',help='空框标点与单绿参考预览')
    parser.add_argument('--manual',action='store_true',help='改用旧版手动三点标记')
    parser.add_argument('--reuse',action='store_true',help='复用最近一组完整空框与单绿参考')
    parser.add_argument('--check',type=Path)
    parser.add_argument('--start',type=int,default=1)
    parser.add_argument('--h2',type=int,default=0)
    parser.add_argument('--pre',type=float,default=PRE)
    parser.add_argument('--post',type=float,default=POST)
    args=parser.parse_args(argv)
    if args.check:
        verify(args.check)
        return
    if args.map and args.h2!=0:
        parser.error('空框模式仅用于手动 H2 0°')
    if args.reuse and not args.map:
        parser.error('请使用 bash b3 gate-map --reuse')
    if not (1<=args.start<=len(PLAN) and 0<=args.h2<=90 and
            .1<=args.pre<=4 and .1<=args.post<=4):
        parser.error('请检查组号、H2 角度和前后时长（各 0.1 到 4 秒）')
    if args.list:
        for i in range(len(PLAN)):
            print(instruction(i,args.h2))
        return

    session=dict(version=1,started=timestamp(),h2_target=args.h2,pre_s=args.pre,
                 post_s=args.post,burst_frames=BURST,size=[640,480],plan=PLAN,takes=[],
                 notes='角度为手动目标。场景为采集提示。人工标签仅对应触发帧。时间为主机相机读取完成时刻。')
    home=Path.home()
    folder=home/'b3_ros2_ws'/'gate_samples'/datetime.now().strftime('B3-gate-%Y%m%d-%H%M%S-%f')
    try:
        with open_camera() as (cam,det,adapter):
            folder.mkdir(parents=True)
            session.update(opencv=adapter.cv2.__version__,
                           model_sha256=hashlib.sha256((adapter.MODEL/'model.bin').read_bytes()).hexdigest())
            print('原始记录',folder,flush=True)
            try:
                if args.map:
                    from gate_map import teach
                    teach(cam,det,folder,session,args.reuse,args.manual)
                else:
                    collect(cam,det,adapter,folder,session,args.start-1)
            finally:
                if session['takes']:
                    desktop=home/'Desktop'
                    print('正在打包',len(session['takes']),'组',sum(t['frames'] for t in session['takes']),'帧',flush=True)
                    target=package(folder,desktop if desktop.is_dir() else folder.parent,session)
                    print('采集包',target,flush=True)
                else:
                    print('未保存任何组，没有生成 ZIP。请在取图窗口按回车，等 SAVED 后再按 Q。',flush=True)
    except KeyboardInterrupt:
        print('已中断。原图目录',folder,flush=True)


if __name__=='__main__':
    main()
