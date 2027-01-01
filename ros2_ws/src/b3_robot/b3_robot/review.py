"""Read-only recording check and off-car review utilities. No actuator commands."""
import argparse
from bisect import bisect_right
import json
import os
from pathlib import Path
import sys
import time

from .race import mask_from
from .recording import BASE, RecordedBoard, RunLog, active, encode


def probe(board,seconds=10,base=None):
    log=RunLog('check',dict(seconds=seconds),base=base)
    if log.issue:
        raise RuntimeError(log.issue)
    tap=RecordedBoard(board,log)
    reason='interrupted'
    try:
        print('只读检查，保持断开驱动和舵机动力。不会启动机构。',flush=True)
        print('F407 协议',tap.version())
        stop=time.monotonic()+seconds
        samples=0
        while time.monotonic()<stop:
            start=time.monotonic()
            tap.exchange(0x10)
            gyro,age=tap.gyro()
            tap.frame(0x1b)
            mask=mask_from(tap)
            if samples%20==0:
                tap.frame(0x16)
                print('IMU',gyro,'g',tap.accel_xyz,'编码器',tap.left,tap.right,
                      '画面',log.latest_camera.get('saved',0),flush=True)
            now=time.monotonic()
            tap.tick(now,start,None,None,'READ_ONLY',None,None,mask,{})
            if gyro is None or age is None or age>30 or tap.accel_at is None or now-tap.accel_at>.1:
                raise RuntimeError('IMU 读数无效或过期，请核对 F407 六轴采样')
            samples+=1
            time.sleep(max(0,start+.05-time.monotonic()))
        reason='checked'
    except BaseException as e:
        log.emit('exception',error=repr(e))
        raise
    finally:
        log.close(reason)
    return log


def read_rows(path,errors):
    if not path.exists():
        return
    with path.open('rb') as f:
        for line in f:
            try:
                yield json.loads(line)
            except (ValueError,UnicodeError):
                errors.append(path.name)


def select_run(name):
    choices=sorted((p for p in BASE.glob('*') if p.is_dir() and not p.is_symlink()
                    and (p/'run.json').is_file()),key=lambda p:(p/'run.json').stat().st_mtime_ns)
    if name=='latest' and choices:
        return choices[-1]
    for path in choices:
        if name==path.name:
            return path
    raise ValueError('找不到记录，请先运行 bash b3 logs')


def collect(path):
    manifest=json.loads((path/'run.json').read_text(encoding='utf8'))
    start=manifest['start']
    errors=[]
    ticks=[]
    events=[]
    frames=[]
    missing=0
    for row in read_rows(path/'timeline.jsonl',errors):
        kind=row['event']
        if kind=='tick':
            d=row['data']
            match=d.get('match') or {}
            ticks.append(dict(t=d['stamp']-start,state=d['state'],id=d['frame_id'],
                team=d['team'],yaw=d['yaw_deg'],rate=d['rate_dps'],pwm=[d['left_pwm'],d['right_pwm']],
                cmd=d['command'],age=d['frame_age_ms'],imu=[d[k] for k in ('ax_g','ay_g','az_g')],
                enc=[d['enc_left_raw'],d['enc_right_raw']],risk=match.get('risk'),
                score=match.get('points_est'),trips=match.get('trips'),kind=match.get('kind'),
                servos=[d['gate_done_deg'],d['gimbal_done_deg']],rtt=d['rtt_ms'],sw1=d['sw1']))
            if manifest['mode']=='pick':
                ticks[-1].update(pick=match,risk=match.get('result') or match.get('decision'))
        elif kind in ('state','button','stop_requested','stop_confirmed','exception','serial_error','end'):
            status=row.get('status',{})
            note=row.get('error') or row.get('reason') or row.get('button') or status.get('state',kind)
            events.append([row['stamp']-start,note,status.get('risk') or ''])
    for idx in path.glob('frames-*.jsonl'):
        for row in read_rows(idx,errors):
            p=row['packet']
            name=row['file']
            if Path(name).name!=name or not (path/'frames'/name).is_file():
                missing+=1
                continue
            obs=p.get('race',{})
            if manifest['mode']=='pick':
                pose={'FAR':[120,50],'NEAR':[210,0],'RELOOK':[210,0],
                      'WEDGE':[120,0],'CHECK':[120,0]}.get(p['mode'])
                obs=dict(pose=pose,pocket=p.get('pocket'))
            risk=obs.get('safety',{})
            boxes=[[b['kind'],round(b['confidence'],2),b['xyxy']] for b in p['boxes']]
            flags=[[o.get('source'),o['xyxy']] for o in risk.get('objects',[]) if not o.get('panel')]
            frames.append(dict(t=p['stamp']-start,id=p['frame_id'],file=name,boxes=boxes,flags=flags,
                               pose=obs.get('pose'),pocket=obs.get('pocket'),sent=row['sent']))
            if p.get('guidance'):
                frames[-1]['guide']=p['guidance']
    frames.sort(key=lambda f:f['t'])
    ids={f['id'] for f in frames}
    used={d['id'] for d in ticks if d['id']}
    summary={}
    cam={}
    for file,info in [('end.json',summary),('camera.json',cam)]:
        try:
            info.update(json.loads((path/file).read_text(encoding='utf8')))
        except (OSError,ValueError):
            pass
    return dict(name=path.name,ticks=ticks,frames=frames,events=events,cam=cam,
                mode=manifest['mode'],end=summary.get('reason','无结束标记'),
                dropped=summary.get('dropped'),missing=missing,unused_links=len(used-ids),
                invalid=len(errors),duration=max([0]+[x['t'] for x in frames[-1:]+ticks[-1:]]+
                                                 [e[0] for e in events[-1:]]))


def inspect_probe(log):
    if log.issue or log.dropped:
        raise RuntimeError('控制记录写入异常')
    # Give the independent camera thread time to finish its last batch.
    time.sleep(.65)
    report=collect(log.path)
    frames=report['frames']
    if not report['ticks'] or not frames:
        raise RuntimeError('没有同步记录。请先在另一个终端运行 bash b3 vision 并保持窗口打开')
    times=[0]+[f['t'] for f in frames]+[report['ticks'][-1]['t']]
    gap=max(b-a for a,b in zip(times,times[1:]))
    print('控制采样',len(report['ticks']),'画面',len(frames),'最长画面间隔 %.3f 秒'%gap)
    if (gap>1 or report['cam'].get('issue') or report['cam'].get('dropped') or
            report['missing'] or report['invalid'] or not report['cam'].get('saved')):
        raise RuntimeError('帧间隔过长或写入不全，请检查画面、CPU 和可用空间')
    print('B3_RECORD_OK',log.path,flush=True)


def render(path,report):
    template=Path(__file__).with_name('review.html').read_text(encoding='utf8')
    payload=encode(report).replace('<','\\u003c')
    dest=path/'replay.html'
    dest.write_text(template.replace('__B3_LOG__',payload),encoding='utf8')
    print('B3_REPLAY',len(report['ticks']),'samples',len(report['frames']),'frames',
          '缺关联帧',report['unused_links'],'损坏行',report['invalid'],dest.resolve())
    return dest


def video(path,report):
    import cv2
    import numpy as np
    frames=report['frames']
    if not frames:
        raise ValueError('此记录没有画面')
    ft=[f['t'] for f in frames]
    ticks=report['ticks']
    tt=[x['t'] for x in ticks]
    tmp=path/'building.mp4'
    target=path/'replay.mp4'
    writer=cv2.VideoWriter(str(tmp),cv2.VideoWriter_fourcc(*'mp4v'),20,(640,528))
    if not writer.isOpened():
        raise RuntimeError('本机 OpenCV 不支持 mp4v，可用 bash b3 replay')
    try:
        last=-1
        img=None
        for i in range(int(report['duration']*20)+1):
            t=i/20
            fi=bisect_right(ft,t)-1
            ti=bisect_right(tt,t)-1
            if fi!=last:
                last=fi
                img=cv2.imdecode(np.fromfile(path/'frames'/frames[fi]['file'],np.uint8),1)
            page=np.zeros((528,640,3),np.uint8)
            if fi>=0 and t-ft[fi]<=.35 and img is not None:
                page[:480]=img
            else:
                cv2.putText(page,'NO FRESH FRAME',(195,240),0,.8,(80,160,255),2)
            info=f'{t:.2f}s'
            if ti>=0 and t-tt[ti]<.35:
                d=ticks[ti]
                info+=f"  {d['state']}   PWM {d['pwm']}   {d['cmd']}"
                line=f"yaw {d['yaw']}  {d['risk'] or '-'}  trips {d['trips']}"
                cv2.putText(page,line[:85],(10,520),0,.45,(150,223,164),1,cv2.LINE_AA)
            cv2.putText(page,info[:85],(10,499),0,.46,(245,245,245),1,cv2.LINE_AA)
            writer.write(page)
    finally:
        writer.release()
    if not tmp.is_file() or tmp.stat().st_size<512:
        raise RuntimeError('视频导出失败，保留原图')
    tmp.replace(target)
    print('B3_MP4',target.resolve())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('cmd',choices=('logs','record-test','replay','video'))
    parser.add_argument('name',nargs='?',default='latest')
    parser.add_argument('--no-open',action='store_true')
    a=parser.parse_args()
    if a.cmd=='record-test':
        sys.path.insert(0,os.environ['B3_APP'])
        import wire
        with wire.line('/dev/ttyAMA0') as board:
            log=probe(board)
        inspect_probe(log)
        return
    if a.cmd=='logs':
        for p in sorted(BASE.glob('*/run.json'),reverse=True):
            folder=p.parent
            print(folder.name,'运行中' if active(BASE)==folder else
                  '已结束' if (folder/'end.json').is_file() else '无结束标记',
                  '有画面' if any(folder.glob('frames-*.jsonl')) else '无画面')
        return
    path=select_run(a.name)
    report=collect(path)
    if a.cmd=='video':
        video(path,report)
    else:
        file=render(path,report)
        if not a.no_open and (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
            import webbrowser
            webbrowser.open(file.resolve().as_uri())


if __name__=='__main__':
    try:
        main()
    except (ValueError,OSError,KeyError,RuntimeError) as e:
        raise SystemExit(str(e)) from e
