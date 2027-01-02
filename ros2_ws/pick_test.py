"""Pi-only single pickup. Start automatically after warmup. SW1 stops."""
import csv
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parent/'src/b3_robot'))
from b3_robot.pick_trial import Trial, DEFAULTS, MAX_AGE, validate
from b3_robot.race import STOP
from b3_robot.race_driver import Driver
from b3_robot.recording import RunLog, RecordedBoard, atomic, enough

FIELDS = ('decision remaining_s inspect retries steps mode layout split_steps fork aim_x aim_y seam_dx gap_px tool_block '
          'rank confidence dx cx bottom foot_y green_px duplicate_green foreign_px pocket reason '
          'ready veto tilt_deg mat_forward_cm right_cm map_status result direct_x direct_y pile_px seam_rows '
          'pile_source pile_ratio depth_source cv_green align_p align_i align_d align_pwm brake_px '
          'gate_watch gate_shock gate_braking gyro_tilt_deg gate_artifacts verified_black green_overflow '
          'wing_left wing_right wing_danger peel_side black_contact').split()


def export(path, desktop):
    from b3_robot.review import collect,render
    render(path,collect(path))
    with (path/'telemetry.csv').open(encoding='utf8',newline='') as src, \
         (path/'tuning.csv').open('w',encoding='utf-8-sig',newline='') as out:
        keys = 's state frame_id frame_age_ms command left_pwm right_pwm yaw_deg rate_dps'.split()
        writer = csv.writer(out)
        writer.writerow(keys+FIELDS)
        for row in csv.DictReader(src):
            report = json.loads(row['match'])
            writer.writerow([row[k] for k in keys]+[report.get(k) for k in FIELDS])
    dest = desktop if desktop.is_dir() else path.parent
    archive = dest/('B3-pick-'+path.name+'.zip')
    stage = archive.with_suffix('.zip.part')
    files = [f for f in path.rglob('*') if f.is_file() and not f.name.startswith('.')]
    if enough(dest)-sum(f.stat().st_size for f in files)<512*1024**2:
        raise OSError('打包空间不足，原始记录保留')
    with zipfile.ZipFile(stage,'x') as z:
        for f in files:
            z.write(f,f.relative_to(path),zipfile.ZIP_STORED if f.suffix in ('.jpg','.png')
                    else zipfile.ZIP_DEFLATED)
    stage.replace(archive)
    print('已打包', archive)
    return archive


def control(d, board, log, proc, link, cfg):
    trial = last = None
    warned = False
    frame = {}
    print('初始化完成后立即自动发车。保持静止校零约 5 秒，前门和车身周围留空。SW1 停止，Ctrl+C 退出。', flush=True)
    while True:
        start = time.monotonic()
        pressed,yaw,yaw_rate = d.sample()
        if pressed:
            return 'SW1_STOP'
        if proc.poll() is not None:
            return 'CAMERA_EXIT'
        while True:
            try:
                packet = json.loads(link.recv(65536))
            except BlockingIOError:
                break
            if packet.get('quit'):
                return 'QUIT'
            if packet['stamp']>frame.get('stamp',-1):
                frame = packet
        now = time.monotonic()
        cam = log.latest_camera
        if not warned and (log.issue or log.dropped or cam.get('issue') or cam.get('dropped')):
            print('记录可能不完整',log.status())
            warned = True
        healthy = (cam.get('saved',0)>0 and 0<=now-cam['stamp']<2
                   and frame.get('record_run')==log.path.name and 0<=now-frame['stamp']<=MAX_AGE)
        if not trial:
            if now-log.start>120:
                return 'START_TIMEOUT'
            if d.ready and healthy:
                d.arm()
                trial = Trial(now,yaw,cfg)
        elif now-frame['stamp']>2:
            return 'CAMERA_TIMEOUT'
        cmd = STOP
        if trial:
            imu = dict(gyro_stamp=d._last,gyro_xyz=board.gyro_xyz,yaw_rate=yaw_rate,
                       accel_stamp=board.accel_at,accel_xyz=board.accel_xyz)
            cmd = trial.step(now,yaw,frame,imu,d.servo_done)
            d.apply(cmd)
            state,mode = trial.state,trial.mode
        else:
            state = 'WARMUP'
            mode = 'WAIT'
        if last!=state:
            print('PICK',state,flush=True)
            log.emit('state',status=dict(state=state),frame_id=frame.get('frame_id'))
            last = state
        try:
            link.send(json.dumps([state,mode,trial.note if trial else '']).encode())
        except BlockingIOError:
            pass
        report = {k:frame[k] for k in FIELDS if k in frame}
        plan = frame.get('guidance') or {}
        if plan:
            ax,ay = plan.get('aim',(None,None))
            report.update(layout=plan['mode'],fork=plan.get('fork'),aim_x=ax,aim_y=ay,
                          seam_dx=plan.get('dx'),gap_px=plan.get('gap_px'))
        if trial:
            report.update(result=trial.result,steps=trial.pulses,retries=trial.retries,
                          decision=trial.note,split_steps=trial.split.steps,
                          remaining_s=round(max(0,trial.deadline-now),2))
            report.update(trial.gate_report)
            report['peel_side'] = trial.peel_side
            if trial.brake_px:
                report['brake_px'] = round(trial.brake_px, 1)
            if cmd[0] == 'drive' and (trial.aligning or trial.split.phase == 'V_ALIGN'):
                report.update(trial.align_pid.report)
        board.tick(now,start,d,cmd,state,'',frame,int(pressed),report)
        if trial and trial.result:
            return trial.result
        board.extra(d,start)
        time.sleep(max(0,start+.020-time.monotonic()))


def session(raw, wire, cal, pulse, log, cfg):
    board = RecordedBoard(raw,log)
    d = Driver(board,wire,cal,pulse)
    link,child = socket.socketpair(type=socket.SOCK_DGRAM)
    with link,child:
        link.setblocking(False)
        fd = child.fileno()
        proc = subprocess.Popen([str(Path.home()/'b3_rescue/venv/bin/python'),'-B','-u','-c',
                                 f'from pick_camera import run; run({fd})'],pass_fds=(fd,))
        child.close()
        try:
            try:
                return control(d,board,log,proc,link,cfg)
            finally:
                d.stop()
                log.emit('outputs_off')
                print('已撤销输出，正在保存记录')
        finally:
            try:
                link.send(b'["EXIT","WAIT"]')
            except OSError:
                pass
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                log.emit('camera_flush_timeout')


def main():
    sys.path.insert(0,os.environ['B3_APP'])
    import wire
    from service import validated,pulse
    cal = validated(Path(os.environ['B3_CAL']))
    if not cal['driver_verified'] or any(e['forward_ph_sign']!=1 for e in cal['encoder'].values()):
        raise SystemExit('先核对两轮驱动和方向标定')
    for role,angles in [('gimbal',(0,50)),('gate',(120,210))]:
        for angle in angles:
            pulse(cal['servo'][role],angle)
    path = Path('pick-settings.json')
    if not path.exists():
        atomic(path,DEFAULTS)
    saved = json.loads(path.read_text(encoding='utf-8-sig'))
    cfg = validate(saved)
    if saved!=cfg:
        atomic(path,cfg)
    reason = 'ABORTED'
    def interrupt(*_):
        raise KeyboardInterrupt
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,interrupt)
    with wire.line('/dev/ttyAMA0') as raw:
        log = RunLog('pick',dict(calibration=cal,tuning=cfg,encoders_used=False))
        if log.issue:
            raise SystemExit(log.issue)
        try:
            reason = session(raw,wire,cal,pulse,log,cfg)
        except KeyboardInterrupt:
            reason = 'INTERRUPTED'
        except Exception as exc:
            reason = 'STOP '+repr(exc)
            print(reason,file=sys.stderr)
        finally:
            log.close(reason)
    try:
        export(log.path,Path.home()/'Desktop')
    except (OSError,ValueError,zipfile.BadZipFile) as e:
        raise SystemExit(f'打包失败 {e}，请保留 {log.path}')
    if log.issue or reason.startswith('STOP '):
        raise SystemExit(log.issue or reason)


if __name__=='__main__':
    main()

