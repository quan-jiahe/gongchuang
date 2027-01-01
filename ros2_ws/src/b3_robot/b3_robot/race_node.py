"""Exclusive Demo 07/08 ROS 2 runner. The host camera never opens the UART."""
import json
import math
import os
from pathlib import Path
import sys
import time

from .race import Race, STOP, pile_fresh, mask_from, blank_profile, validate
from .race_button import RaceButton, panel
from .race_driver import Driver, SpinShock
from .recording import RecordedBoard, RunLog
from .race_view import fingerprint, load
from .continuous import Continuous
from .full_view import full_fingerprint, validate_full


def coast_time(path,pwm):
    import csv
    with path.open(encoding='utf-8-sig',newline='') as stream:
        rows=[r for r in csv.DictReader(stream) if r['state'] in ('TURN','TRIAL_END')]
    if not rows or rows[-1]['state']!='TRIAL_END':
        raise ValueError('需要已完成的单项左转记录')
    drive=str(('drive',-pwm,pwm))
    i=next((j for j,r in enumerate(rows) if r['command']==str(STOP)),0)
    if not i or any(r['command']!=drive for r in rows[:i]) or any(
            r['command']!=str(STOP) for r in rows[i:]):
        raise ValueError('参考记录的转向 PWM 或动作不匹配')
    speed=float(rows[i]['rate_dps'])
    coast=float(rows[-1]['yaw_deg'])-float(rows[i]['yaw_deg'])
    if not (0<coast<45 and math.isfinite(speed) and speed>0 and coast/speed<1):
        raise ValueError('参考记录无法估算停转余量')
    return coast/speed


def trial_profile(name, value,reference=None):
    cfg=blank_profile()
    if name=='opening':
        cfg=load('race.json')
        m=cfg['motion']
        for k in ('turn_pwm','rush_s','brake_s','turn_error_deg','rest_dps'):
            if type(m[k]) not in (int,float) or not math.isfinite(m[k]):
                raise ValueError('开局试验需先标定 motion.'+k)
        if not (type(m['turn_pwm']) is int and 20<=m['turn_pwm']<=70 and
                0<m['rush_s']<=5 and m['brake_s']>=0 and 0<m['turn_error_deg']<45
                and m['rest_dps']>0):
            raise ValueError('开局动作参数越界')
    elif name=='rush':
        t=float(value)
        if not math.isfinite(t) or not 0<t<=5:
            raise ValueError('直冲时间上限为正，最多 5 秒，含从 20% 起步的时间')
        cfg['motion']['rush_s']=t
    else:
        pwm=int(value)
        if name not in ('turn','spin') or not 20<=pwm<=70:
            raise ValueError('转向试验需指定 20–70 的整数 PWM')
        # With no reference keep measuring the uncompensated coast.
        cfg['motion'].update(turn_pwm=pwm,turn_error_deg=0,brake_s=0,rest_dps=1)
        if reference and name=='turn':
            seconds=coast_time(Path('records')/reference/'telemetry.csv',pwm)
            cfg['motion'].update(brake_s=seconds,brake_run=reference)
            print(f'BRAKE reference={reference} brake_s={seconds:.4f}',flush=True)
    return cfg


def buttons(board, w):
    board.version()
    btn=RaceButton()
    last=-1
    print('只读按键测试。先松开全部键。SW1 返回，SW3 换队，SW4 确认，再按 SW4 模拟启动。模拟启动后 SW1 退出。')
    while True:
        mask=panel(board,btn.page(),0,0)
        event=btn.update(time.monotonic(),mask)
        if last!=mask or event:
            print('按下',','.join('SW'+str(i+1) for i in range(4) if mask>>i&1) or '无',
                  '队色',btn.team,'事件',event or '-')
        last=mask
        if event=='stop':
            return
        time.sleep(.025)


def run(board,w,cal,pulse,cfg,trial,full=None):
    expected=full_fingerprint(full) if full else None if trial else fingerprint()
    mode='finish' if full else 'race-trial' if trial else 'race'
    alias=Path(('finish-' if full else 'race-')+str(time.time_ns())+'.csv')
    log=RunLog(mode,dict(profile=expected,config=cfg,calibration=cal,trial=trial,full=full),
               alias=alias,clock=time.monotonic)
    reason='interrupted'
    try:
        reason=_execute(RecordedBoard(board,log),w,cal,pulse,cfg,trial,full,expected,log)
    except BaseException as exc:
        reason=type(exc).__name__
        log.emit('exception',error=repr(exc))
        raise
    finally:
        log.close(reason)


def _execute(board,w,cal,pulse,cfg,trial,full,expected,log):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from std_msgs.msg import String
    from std_srvs.srv import Trigger
    from .perception import Perception
    driver=Driver(board,w,cal,pulse)
    mode={'turn':1,'spin':2,'rush':3,'opening':4}.get(trial,6 if full else 5)
    pwm=50 if trial=='rush' else cfg['motion']['turn_pwm']
    panel(board,1,mode,pwm)
    label='连续运输' if full else trial or '首趟'
    rclpy.init(args=[])
    node=rclpy.create_node('b3_race')
    ex=SingleThreadedExecutor()
    ex.add_node(node)
    visual_trial=trial in ('rush','opening')
    needs_camera=not trial or visual_trial
    receiver=None
    last=None
    halted=False

    def read(msg):
        nonlocal last
        packet=json.loads(msg.data)
        obs=packet.get('race')
        pile=packet.get('pile',(obs or {}).get('pile'))
        if trial!='rush' and (pile or {}).get('h2',90)!=90:
            pile=None
        if visual_trial:
            obs={}
        accepted=(visual_trial or bool(obs and obs.get('profile')==expected))
        log.emit('perception',accepted=accepted,packet=packet)
        if accepted:
            last=dict(obs,pile=pile,stamp=packet['stamp'],frame_id=packet.get('frame_id'))
        else:
            last=None

    def cancel(req,res):
        nonlocal halted
        halted=True
        log.emit('stop_requested')
        res.success,res.message=True,'已请求停止'
        return res

    reason='ros_shutdown'
    btn=RaceButton()
    race=None
    shock=SpinShock()
    try:
        if needs_camera:
            receiver=Perception()
            ex.add_node(receiver)
            node.create_subscription(String,'/b3/detections',read,1)
        pub=node.create_publisher(String,'/b3/race_state',1)
        node.create_service(Trigger,'/b3/stop',cancel)
        print('实车动作',label,'静止校零约 5 秒。SW3 换队，SW4 确认，松开后再按 SW4 启动。SW1 返回或停机。')
        previous=None
        next_health=0.
        next_menu=0.
        previous_loop=None
        next_pub=0.
        ready_frames=0
        seen=None
        while rclpy.ok():
            started=time.monotonic()
            deadline=started+.020
            if needs_camera:
                ex.spin_once(timeout_sec=0)
            ex.spin_once(timeout_sec=0)
            if halted or not rclpy.ok():
                reason='service_stop' if halted else 'ros_shutdown'
                break
            down,yaw,rate=driver.sample()
            mask=int(down)
            now=time.monotonic()
            before=race.state if race else None
            event=None
            if not race:
                camera_ready=not needs_camera
                if visual_trial:
                    if not pile_fresh(last,now):
                        ready_frames=0
                    elif seen!=last['stamp']:
                        seen=last['stamp']
                        ready_frames+=1
                    camera_ready=ready_frames>=3
                elif not trial:
                    if not (pile_fresh(last,now) and last['pose']==[120,90] and last['pocket']=='empty'
                            and (not full or last.get('safety',{}).get('valid'))
                            and last['calibrated'] and 0<=now-last['stamp']<=cfg['vision']['max_age_s']):
                        ready_frames=0
                    elif seen!=last['stamp']:
                        seen=last['stamp']
                        ready_frames+=1
                    camera_ready=ready_frames>=cfg['vision']['frames']
                ready=driver.ready and camera_ready
                page=btn.page() if ready else 2 if driver.ready else 1
                if ready or now>=next_menu:
                    mask=panel(board,page,mode,pwm)
                    next_menu=now+.25
                    now=time.monotonic()
                event=btn.update(now,mask if ready else None)
                if event:
                    print('MENU',event,btn.team,'PWM',pwm,flush=True)
                state='ZERO' if not driver.ready else 'WAIT_CAMERA' if not camera_ready else 'CONFIRM_TEAM' if btn.confirm else 'READY'
                if event:
                    log.emit('button',button=event,mask=mask)
                if event=='start':
                    if panel(board,btn.page(),mode,pwm) & 1:
                        raise RuntimeError('SW1 STOP')
                    driver.arm()
                    race=(Continuous(cfg,btn.team,now,yaw,full) if full
                          else Race(cfg,btn.team,now,yaw,trial))
                    print('发车',btn.team,label)
            cmd=STOP
            impact=None
            if race:
                if down:
                    reason='sw1'
                    break
                measuring=trial in ('turn','spin')
                if measuring:
                    braking,origin=race.braking,race.origin
                if race.state=='SPIN':
                    impact=shock.sample(driver._last,board.gyro_xyz,driver.pwm)
                if impact:
                    # Close the driver before logging or executing another planner tick.
                    driver.stop()
                    impact['angle_deg']=round(yaw-race.origin,2)
                    race.go('SPIN_SHOCK',now,yaw)
                    if full:
                        race.finish_reason='spin_shock'
                    log.emit('spin_shock',**impact)
                else:
                    if race.gate_loop:
                        imu=dict(gyro_stamp=driver._last,gyro_xyz=board.gyro_xyz,
                                 accel_stamp=board.accel_at,accel_xyz=board.accel_xyz)
                        cmd=race.step(now,yaw,rate,last,driver.servo_done,imu=imu)
                        if race.state=='RESET_OPEN' and before!='RESET_OPEN' and race.last_gate_error:
                            log.emit('gate_failure',phase=before,reason=race.last_gate_error,
                                     tilt=race.tilt.degrees if race.tilt else None)
                    else:
                        cmd=race.step(now,yaw,rate,last,driver.servo_done)
                    if race.state=='SPIN' and before!='SPIN':
                        shock=SpinShock()
                        shock.sample(driver._last,board.gyro_xyz,driver.pwm)
                if cmd!=driver._action and cmd!=STOP:
                    log.emit('intent',state=before,command=cmd,frame_id=(last or {}).get('frame_id'))
                if not impact:
                    driver.apply(cmd)
                state=race.state
                if measuring and not braking and race.braking:
                    cutoff=yaw
                    print(f'CUTOFF angle={yaw-origin:+.1f} rate={rate:+.1f} dps',flush=True)
                if measuring and state=='TRIAL_END':
                    goal=45 if trial=='turn' else 360
                    print(f'SETTLED angle={yaw-origin:+.1f} coast={yaw-cutoff:+.1f} error={yaw-origin-goal:+.1f}',flush=True)
            report=race.report(now) if full and race else {}
            if race and (state=='RUSH' or before=='RUSH'):
                report.update(pile=(last or {}).get('pile'),pile_hits=race.pile_hits)
                if before=='RUSH' and state!='RUSH':
                    print('RUSH_END',state,'pile_hits',race.pile_hits,'view',report['pile'],flush=True)
            if impact:
                report['spin_shock']=impact
            board.tick(now,started,driver,cmd,state,btn.team,last,
                       mask if before is None and driver.ready else None,report,
                       state_before=before,button=event,profile=expected,
                       target=race.target if race else None,active=driver._action,
                       servo_target_us=getattr(driver,'_target',None) if driver._action and driver._action[0]=='servo' else None,
                       gyro_bias=getattr(driver,'_bias',None),
                       cycle_ms=(started-previous_loop)*1000 if previous_loop is not None else None)
            previous_loop=started
            mark=(state,btn.team,report.get('risk'),report.get('kind'))
            if mark!=previous or now>=next_pub:
                status=dict(state=state,team=btn.team,yaw=round(yaw,2),pwm=driver.pwm,trial=trial,record=log.status(),**report)
                pub.publish(String(data=json.dumps(status)))
                if mark!=previous:
                    print(state,btn.team or '-',f'yaw={yaw:+.1f}',report or '',flush=True)
                    log.emit('state',status=status)
                    previous=mark
                next_pub=now+.2
            if impact:
                reason='SPIN_SHOCK'
                print('旋转震荡，已撤销输出并结束本次运行，不再补转。',flush=True)
                break
            if race and state in ('DONE','TIME','TRIAL_END','UNCONFIRMED','RUSH_NO_VIEW','RUSH_TIMEOUT'):
                reason=state
                print('本次结束',state,'估计结果须核对实际落点')
                break
            if now>=next_health:
                cam=log.latest_camera
                recording=cam and time.monotonic()-cam['stamp']<2 and not cam['issue'] and cam['saved']
                print('整车记录',log.path,'画面',cam.get('saved',0) if recording else '未收到，请检查相机终端',
                      '丢帧',cam.get('dropped',0),'丢记录',log.dropped,log.issue or '',flush=True)
                next_health=now+5
            board.extra(driver,started)
            time.sleep(max(0,deadline-time.monotonic()))
    finally:
        try:
            driver.stop()
            log.emit('stop_confirmed',reason=reason)
        finally:
            ex.shutdown()
            if receiver:
                receiver.sock.close()
                receiver.destroy_node()
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
    return reason


def main():
    sys.path.insert(0,os.environ['B3_APP'])
    import wire
    mode=os.environ['B3_MODE']
    if mode=='race-buttons':
        with wire.line('/dev/ttyAMA0') as board:
            buttons(board,wire)
        return
    if mode not in ('race','race-trial','finish'):
        raise SystemExit('请使用 bash b3 finish、race 或 race-trial')
    from service import validated,pulse
    cal=validated(Path(os.environ['B3_CAL']))
    trial=os.environ['B3_TRIAL'] if mode=='race-trial' else None
    full=load('finish.json') if mode=='finish' else None
    if mode=='finish':
        validate_full(full)
    if trial:
        cfg=trial_profile(trial,os.environ['B3_VALUE'],os.getenv('B3_BRAKE_RUN'))
    else:
        cfg=load('race.json')
        validate(cfg)
    with wire.line('/dev/ttyAMA0') as board:
        run(board,wire,cal,pulse,cfg,trial,full)


if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
