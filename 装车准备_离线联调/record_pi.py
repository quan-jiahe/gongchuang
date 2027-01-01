"""Pi 5 shadow monitor. Default: camera JSONL only, no UART; no vehicle commands.
Requires the user's existing vision_final model/runtime, no download, no firmware tool.
"""
import argparse,contextlib,json,sys,time
from pathlib import Path
from wire import Command,Mode,Team,encode_report,observe,telemetry
from rescue_vision import open_camera,open_detector
from rescue_perception import assess,_in_scoop,Block,INBOX,DANGER_ROI
from calibrate import FILE

def pack(image,ds,seq,ms,cap,team,spawn,mode,first,params):
    inbox=params.get("inbox") or INBOX
    roi=params.get("danger_roi") or DANGER_ROI
    side=params.get("material_side") or 'left'
    cmd=Command(Mode(mode),Team(team))
    r=assess(image,ds,cmd,first,inbox,roi,side,black_target_confidence=.28)
    load=[d for d in ds if _in_scoop(d,inbox)]
    known=all(d.confidence>=.40 and d.block!=Block.DANGER for d in load)
    letters={Block.GREEN:'G',Block.BLACK:'B',Block.ORANGE:'O'}
    return dict(ms=ms,capture_ms=cap,seq=seq&65535,team=team,spawn=spawn,start=False,
        mode=mode,hex=encode_report(cmd.mode,r).hex(),load=''.join(letters.get(d.block,'?') for d in load),
        detections=[[d.block.value,*map(float,[d.confidence,d.x1,d.y1,d.x2,d.y2])] for d in ds],
        ids=None,confident=known,proof=None,fixture=False,estop=None,safe=None,
        edge=None,enemy_zone=None,opponent=None,contact=None,moving=None,left_start=None,
        roi_unverified=not all(params.get(k) for k in ('inbox','danger_roi','material_side')))

def args():
    p=argparse.ArgumentParser(description='只记录相机与诊断报文；无驱动命令。须物理断开驱动使能。')
    p.add_argument('--root',type=Path,default=Path.home()/'b3_rescue'/'vision_final')
    p.add_argument('--team',type=int,required=True,choices=(1,2))
    p.add_argument('--spawn',type=int,required=True,choices=(1,2,3,4))
    p.add_argument('--mode',type=int,default=1,choices=(1,2,3))
    p.add_argument('--after-first-test',action='store_true',help='仅供台架后续趟识别采样')
    p.add_argument('--camera-index',type=int,default=0)
    p.add_argument('--seconds',type=int,default=20,choices=range(1,181),metavar='1..180')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--diagnostic-port',choices=('/dev/ttyAMA0',),help='只允许连接本包无动力诊断板')
    p.add_argument('--driver-physically-disconnected',action='store_true')
    a=p.parse_args()
    if a.mode==2 and not a.after_first_test:p.error('台架采集第 2 模式必须显式声明 --after-first-test')
    if a.mode==1 and a.after_first_test:p.error('首趟与首趟后不可同时启用')
    if a.diagnostic_port and not a.driver_physically_disconnected:p.error('必须先物理断开车轮与舵机供电，并确认使用本版诊断固件')
    return a

def handshake(port):
    start=time.monotonic();last=None
    while time.monotonic()-start<2:
        try:t=telemetry(port.read_until(b'\n',size=32))
        except ValueError:continue
        if not t['status']&16:continue
        if last is not None and 0<((t['board_ms']-last)&0xffffffff)<160:return
        last=t['board_ms']
    raise RuntimeError('未确认 2 帧有效的只读台架状态，拒绝写串口。')

def main():
    a=args()
    if not sys.platform.startswith('linux'):raise SystemExit('Pi 专用。Windows 请用离线自检。')
    a.root=a.root.resolve()
    a.arm_runtime=a.root/'arm-runtime'/'lib'/'libarm-yolo26n.so.0'
    a.model=a.root/'b3_arm_yolo26n_480';a.imgsz=480
    a.labels=['putong','hexin','shuangyuan','danger']
    if not a.arm_runtime.is_file() or not (a.model/'model.bin').is_file():raise SystemExit('找不到原 Pi 运行库或模型，检查 --root')
    sys.path.insert(0,str(a.root/'arm-runtime'/'py'))
    params=json.loads(FILE.read_text(encoding='utf-8-sig'))['measured']
    import cv2
    with contextlib.ExitStack() as s:
        detector=s.enter_context(open_detector(a))
        read=s.enter_context(open_camera('usb',a.camera_index))
        log=s.enter_context(a.out.open('x',encoding='utf8',buffering=1))
        port=None
        if a.diagnostic_port:
            import serial
            port=s.enter_context(serial.Serial(a.diagnostic_port,115200,timeout=.07,write_timeout=.05,exclusive=True))
            handshake(port)
        start=time.monotonic();seq=0;telem=None;last_rx=None
        while time.monotonic()-start<a.seconds:
            frame=read()
            if frame is None:raise RuntimeError('摄像头未交付新图，采样中止')
            cap=round((time.monotonic()-start)*1000)
            frame=cv2.resize(frame,(640,480))
            ds=detector.detect(frame)
            f=pack(frame,ds,seq,round((time.monotonic()-start)*1000),cap,a.team,a.spawn,a.mode,not a.after_first_test,params)
            if port:
                while port.in_waiting>=32:
                    telem=telemetry(port.read_until(b'\n',size=32));last_rx=time.monotonic()
                    if not telem['status']&16:raise RuntimeError('未处于无动力诊断状态')
                if last_rx is not None and time.monotonic()-last_rx>=.16:raise RuntimeError('板端遥测断流')
                if last_rx is None and time.monotonic()-start>.16:raise RuntimeError('板端无回读')
                f['telemetry']=telem
                f['ms']=round((time.monotonic()-start)*1000)
                data=observe(f,True)
                if port.write(data)!=len(data):raise RuntimeError('观测发送不完整')
            log.write(json.dumps(f,ensure_ascii=False,separators=(',',':'))+'\n')
            seq+=1
        print(f'已采集 {seq} 帧。UART={bool(port)}；观测模式，无运动命令。')
if __name__=='__main__':main()
