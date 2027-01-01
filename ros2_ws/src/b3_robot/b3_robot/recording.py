"""Append-only vehicle trace. Disk and JPEG work never run in the control loop."""
import csv
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import sys
import threading
import time
import uuid


RESERVE = 512 * 1024**2
BASE = Path('records')
COLUMNS = ('s state team yaw_deg rate_dps left_pwm right_pwm command image_stamp pocket '
           'match danger_sources stamp frame_id frame_age_ms phase sw1 button_mask '
           'enc_left_raw enc_right_raw gx_dps gy_dps gz_dps gyro_age_ms ax_g ay_g az_g '
           'accel_stamp accel_age_ms gate_ref_us gimbal_ref_us gate_done_deg gimbal_done_deg '
           'rtt_ms tx rx bad missing tick_ms').split()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def atomic(path, obj):
    tmp=path.with_suffix(path.suffix+'.part')
    with tmp.open('w',encoding='utf8') as out:
        out.write(encode(obj)+'\n')
        out.flush()
        os.fsync(out.fileno())
    # A Windows reader can briefly deny replacement of the camera status file.
    for attempt in range(4):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if os.name!='nt' or path.name!='camera.json' or attempt==3:
                raise
            time.sleep(.01)


def sync(*streams):
    for stream in streams:
        stream.flush()
        os.fsync(stream.fileno())


def enough(path):
    free=shutil.disk_usage(path).free
    if free<RESERVE:
        raise OSError('可用空间不足 512 MiB，停止写记录，保留已有文件')
    return free


def active(base):
    try:
        name=(base/'.active').read_text(encoding='ascii').strip()
        if not name or not name[0].isdigit() or not name.replace('-','').isalnum():
            return None
        path=base/name
        heartbeat=float((path/'.alive').read_text(encoding='ascii'))
        if not path.is_symlink() and 0<=time.monotonic()-heartbeat<4:
            return path
    except (OSError,ValueError):
        pass
    return None


def snapshot(path):
    # Keep measured settings and the actual reference images for this run.
    dest=path/'config'
    dest.mkdir()
    hashes={}
    for name in ('race.json','green.json','floor.json','green50_2d.json','finish.json','black.json','orange.json'):
        src=Path(name)
        if not src.is_file():
            continue
        raw=src.read_bytes()
        (dest/name).write_bytes(raw)
        hashes[name]=hashlib.sha256(raw).hexdigest()
        if name=='race.json':
            try:
                poses=json.loads(raw.decode('utf-8-sig'))['poses']
                for key in ('120_90','120_0','210_90','210_0','120_10','210_10'):
                    f=poses.get(key,{}).get('template')
                    if not f:
                        continue
                    ref=Path(f)
                    if ref.is_file() and ref.suffix.lower() in ('.png','.jpg','.jpeg','.bmp'):
                        img=ref.read_bytes()
                        label=key+ref.suffix
                        (dest/label).write_bytes(img)
                        hashes[label]=hashlib.sha256(img).hexdigest()
            except (ValueError,KeyError,TypeError,AttributeError,OSError):
                pass
    for src in sorted(Path(__file__).parent.glob('*.py'))+[Path('vision.py'),Path('race_kit.py')]:
        if src.is_file():
            hashes['code/'+src.name]=hashlib.sha256(src.read_bytes()).hexdigest()
    return hashes


class RunLog:
    """One run, from power-up checks through the final STOP response."""
    def __init__(self,mode,metadata=None,*,base=None,alias=None,clock=time.monotonic):
        self.base=Path(base) if base else BASE
        self.clock=clock
        self.start=clock()
        self.path=None
        self.issue=None
        self.dropped=self.ticks=0
        self.end='aborted'
        self.pending=queue.Queue(16384)
        self.done=threading.Event()
        self.thread=None
        self.latest_camera={}
        try:
            self.base.mkdir(parents=True,exist_ok=True,mode=0o700)
            if active(self.base):
                raise OSError('已有记录会话，拒绝混写')
            free=enough(self.base)
            name=time.strftime('%Y%m%d-%H%M%S')+'-'+mode+'-'+uuid.uuid4().hex[:8]
            self.path=self.base/name
            self.path.mkdir(mode=0o700)
            (self.path/'frames').mkdir()
            atomic(self.path/'run.json',dict(format=1,mode=mode,start=self.start,
                wall_ns=time.time_ns(),free=free,settings=metadata or {},hashes=snapshot(self.path)))
            self._heartbeat()
            tmp=self.path/'.claim'
            tmp.write_text(name,encoding='ascii')
            tmp.replace(self.base/'.active')
            print('记录目录',self.path,flush=True)
            self.thread=threading.Thread(target=self._consume,args=(alias,),daemon=True)
            self.thread.start()
        except (OSError,ValueError,TypeError,RuntimeError) as e:
            self._fail(e)

    def _fail(self,exc):
        self.issue=str(exc)
        print('B3_RECORD_ERROR',exc,file=sys.stderr,flush=True)

    def _heartbeat(self):
        temp=self.path/'.beat'
        temp.write_text(str(time.monotonic()),encoding='ascii')
        temp.replace(self.path/'.alive')

    def emit(self,event,**fields):
        if self.issue or self.done.is_set():
            return
        try:
            self.pending.put_nowait(dict(event=event,stamp=self.clock(),**fields))
        except queue.Full:
            self.dropped+=1

    def status(self):
        return dict(run=self.path.name if self.path else None,log_error=self.issue,
                    log_dropped=self.dropped,camera=self.latest_camera)

    def _consume(self,alias):
        path=self.path
        try:
            with (path/'timeline.jsonl').open('x',encoding='utf8') as out, \
                 (path/'telemetry.csv').open('x',encoding='utf8',newline='') as data:
                writer=csv.writer(data)
                writer.writerow(COLUMNS)
                if alias:
                    try:
                        os.link(path/'telemetry.csv',alias)
                    except OSError:
                        pass  # Some removable filesystems have no hard links.
                check=time.monotonic()
                while not self.done.is_set() or not self.pending.empty():
                    try:
                        item=self.pending.get(timeout=.1)
                    except queue.Empty:
                        item=None
                    if item:
                        if item['event']=='tick':
                            self.ticks+=1
                            row=item['data']
                            writer.writerow([encode(row[k]) if isinstance(row.get(k),(list,dict))
                                             else row.get(k) for k in COLUMNS])
                        out.write(encode(item)+'\n')
                    if time.monotonic()>=check:
                        check=time.monotonic()+.5
                        sync(out,data)
                        self._heartbeat()
                        try:
                            self.latest_camera=json.loads((path/'camera.json').read_text(encoding='utf8'))
                        except (ValueError,OSError):
                            pass
                        out.write(encode(dict(event='health',stamp=self.clock(),free=enough(path),
                                              dropped=self.dropped,camera=self.latest_camera))+'\n')
                sync(out,data)
            atomic(path/'end.json',dict(reason=self.end,ticks=self.ticks,dropped=self.dropped,
                                        stamp=self.clock()))
        except Exception as e:
            self._fail(e)

    def close(self,reason):
        self.end=reason
        self.emit('end',reason=reason,dropped=self.dropped)
        self.done.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(5)
            if self.thread.is_alive():
                self._fail('写入超时，检查存储卡')
        if self.path:
            try:
                flag=self.base/'.active'
                if flag.read_text(encoding='ascii')==self.path.name:
                    flag.unlink()
            except OSError:
                pass
            print('记录结束',self.path,reason,'周期',self.ticks,'丢记录',self.dropped,
                  self.issue or '',flush=True)


class RecordedBoard:
    """Observe existing serial transactions without opening a second UART."""
    def __init__(self,board,log):
        self.board,self.log=board,log
        self.phase=self.left=self.right=self.fw=None
        self.gyro_xyz=self.accel_xyz=(None,None,None)
        self.gyro_age=self.accel_at=None
        self.refs=(None,None)
        self.next_accel=0.

    @property
    def key(self):
        return self.board.key

    def _read(self,method,*args):
        t=self.log.clock()
        try:
            result=getattr(self.board,method)(*args)
        except Exception as exc:
            self.log.emit('serial_error',method=method,args=args,request_s=t,
                          error=repr(exc),stats=dict(getattr(self.board,'stats',{})))
            raise
        self.log.emit('serial',method=method,args=args,request_s=t,
                      seq=getattr(self.board,'seq',None),reply=result,sw1=getattr(self.board,'key',None))
        return result

    def __getattr__(self,name):
        return getattr(self.board,name)

    def version(self):
        self.fw=self._read('version')
        return self.fw

    def frame(self,*args):
        values=self._read('frame',*args)
        if args[0]==0x1b:
            marker,*raw=values
            if marker & 0x8000:
                self.accel_xyz=tuple((v-65536 if v>=32768 else v)/8192 for v in raw)
                self.accel_at=self.log.clock()-(marker & 0x7fff)/1000
            else:
                self.accel_xyz=(None,None,None)
                self.accel_at=None
        return values

    def gyro(self):
        xyz,self.gyro_age=self._read('gyro')
        self.gyro_xyz=xyz or (None,None,None)
        return xyz,self.gyro_age

    def exchange(self,*args):
        values=self._read('exchange',*args)
        if args[0]==0x10:
            self.phase,_,self.left,self.right=values
        elif args[0]==0x17:
            self.refs=values[2:]
        return values

    def extra(self,driver,started):
        # One optional read on the UART owner only, just after a renewed action
        # or in idle. No second serial thread, no retries or heartbeats here.
        now=self.log.clock()
        if self.log.issue or now<self.next_accel or now-started>.045:
            return
        stale_accel = self.accel_at is None or now-self.accel_at>.15
        if not stale_accel and driver and driver._action and now-driver._beat_at>.015:
            return
        self.next_accel=now+.10
        try:
            self.frame(0x1b)
        except (RuntimeError,OSError):
            self.next_accel=now+.15

    def tick(self,now,started,driver,cmd,state,team,frame,mask,report,**detail):
        frame=frame or {}
        stats=dict(getattr(self.board,'stats',{}))
        left,right=driver.pwm if driver else (None,None)
        done=driver._completed if driver else {}
        at=frame.get('stamp')
        packet=dict(s=now-self.log.start,stamp=now,state=state,team=team,
            yaw_deg=driver._yaw if driver else None,rate_dps=driver._rate if driver else None,
            left_pwm=left,right_pwm=right,command=str(cmd),image_stamp=at,pocket=frame.get('pocket'),
            match=report,danger_sources=(frame.get('safety') or {}).get('sources',[]),
            frame_id=frame.get('frame_id'),frame_age_ms=(now-at)*1000 if at is not None else None,
            phase=self.phase,sw1=getattr(self.board,"key",None),button_mask=mask,
            enc_left_raw=self.left,enc_right_raw=self.right,
            gx_dps=self.gyro_xyz[0],gy_dps=self.gyro_xyz[1],gz_dps=self.gyro_xyz[2],
            gyro_age_ms=self.gyro_age,ax_g=self.accel_xyz[0],ay_g=self.accel_xyz[1],
            az_g=self.accel_xyz[2],accel_stamp=self.accel_at,
            accel_age_ms=(now-self.accel_at)*1000 if self.accel_at is not None else None,
            gate_ref_us=self.refs[0],gimbal_ref_us=self.refs[1],
            gate_done_deg=done.get('gate'),gimbal_done_deg=done.get('gimbal'),
            rtt_ms=stats.get('last_rtt_ms'),tx=stats.get('tx_frames'),rx=stats.get('rx_frames'),
            bad=stats.get('bad_frame'),missing=stats.get('reply_missing'),
            tick_ms=(self.log.clock()-started)*1000)
        packet.update(detail.pop('values',{}))
        self.log.emit('tick',data=packet,action=cmd,stats=stats,**detail)


class CameraLog:
    """Only copy frames on the camera thread. Encode original pixels in the background."""
    def __init__(self,base=None):
        self.base=Path(base) if base else BASE
        self.identity=uuid.uuid4().hex[:12]
        self.path=None
        self.pending=queue.Queue(24)
        self.done=threading.Event()
        self.seq=self.saved=self.dropped=0
        self.last_frame=0.
        self.problem=None
        self.lossless=os.environ.get('B3_CAPTURE')=='png'
        self.thread=threading.Thread(target=self._work,daemon=True)
        self.thread.start()

    def tag(self,data):
        self.seq+=1
        data['frame_id']=f'{self.identity}-{self.seq:08d}'
        path=self.path
        if path:
            data['record_run']=path.name
        return path

    def offer(self,path,image,data,sent):
        if path is None:
            return
        try:
            if self.pending.full():
                self.dropped+=1
                return
            self.pending.put_nowait((path,image.copy(),data,sent))
        except queue.Full:
            self.dropped+=1

    def _status(self,path):
        atomic(path/'camera.json',dict(camera=self.identity,stamp=self.last_frame,saved=self.saved,
                    dropped=self.dropped,issue=self.problem,format='png' if self.lossless else 'jpg'))

    def _work(self):
        path=out=None
        next_check=0
        failed=None
        while not self.done.is_set() or not self.pending.empty():
            try:
                if time.monotonic()>=next_check:
                    next_check=time.monotonic()+.25
                    current=active(self.base)
                    if current is not None and current!=failed:
                        self.path=current
                    else:
                        self.path=None
                    if out:
                        sync(out)
                        self._status(path)
                        enough(path)
                try:
                    dest,img,data,sent=self.pending.get(timeout=.1)
                except queue.Empty:
                    if out and path!=self.path:
                        sync(out)
                        self._status(path)
                        out.close()
                        path=out=None
                    continue
                if dest==failed:
                    continue
                if dest!=path:
                    if out:
                        sync(out)
                        self._status(path)
                        out.close()
                    path=dest
                    import cv2
                    self.saved=self.dropped=0
                    self.problem=None
                    out=(path/('frames-'+self.identity+'.jsonl')).open('a',encoding='utf8')
                    print('B3_CAMERA_RECORDING',path,flush=True)
                suffix='.png' if self.lossless else '.jpg'
                params=[cv2.IMWRITE_PNG_COMPRESSION,1] if self.lossless else [cv2.IMWRITE_JPEG_QUALITY,92]
                ok,encoded=cv2.imencode(suffix,img,params)
                if not ok:
                    raise OSError('图像编码失败')
                filename=data['frame_id']+suffix
                target=path/'frames'/filename
                with target.open('xb') as image:
                    image.write(memoryview(encoded))
                out.write(encode(dict(file=filename,sent=sent,packet=data,
                                      written=time.monotonic()))+'\n')
                self.saved+=1
                self.last_frame=data['stamp']
            except Exception as e:
                self.problem=str(e)
                self.path=None
                failed=path
                print('B3_CAMERA_RECORD_ERROR',e,file=sys.stderr,flush=True)
                try:
                    if path:
                        self._status(path)
                    if out:
                        out.close()
                except OSError:
                    pass
                path=out=None
        if out:
            try:
                sync(out)
                self._status(path)
                out.close()
            except OSError as e:
                print('B3_CAMERA_RECORD_ERROR',e,file=sys.stderr,flush=True)

    def close(self):
        self.done.set()
        self.thread.join(5)
