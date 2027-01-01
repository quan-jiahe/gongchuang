"""Demo 02. One exclusive ROS base session and one bounded manoeuvre."""
import csv
import math
import os
from pathlib import Path
import statistics
import sys
import time
from heading import Heading

TARGETS = {'straight': 0, 'right': -90, 'left': 90, 'uturn': 180, 'bump': 0, 'imu': 0}


ACCEL = 0x1b
NAV = 0x2a
PWM_MIN, PWM_MAX = 20, 70


class Launch:
    def __init__(self, bump=False):
        self.bump = bump
        self.pitch = self.peak = self.next_step = 0.
        self.crest = self.previous = None
        self.samples = []
        self.rest = None
        self.level = PWM_MIN
        self.responded = False

    def observe(self, acc, h, rates, fresh=True):
        if not .70 < math.hypot(*acc) < 1.30:
            raise ValueError('加速度异常，停止')
        if self.rest is None:
            if fresh:
                self.samples.append(acc)
            if h.bias is None:
                return
            axes = list(zip(*self.samples))
            self.rest = tuple(map(statistics.mean,axes))
            if (abs(self.rest[2])<.9 or abs(math.hypot(*self.rest)-1)>.08
                    or math.hypot(*self.rest[:2])>.18 or max(map(statistics.pstdev,axes))>.012):
                raise ValueError('加速度校零失败，检查量程、水平与静止')
        delta = math.dist(acc,self.rest)
        dt = h.last-self.previous if self.previous is not None else 0
        self.previous = h.last
        self.pitch += rates[1]*dt
        self.peak = max(self.peak,self.pitch)
        if (delta>(.65 if self.bump else .26) or abs(rates[0])>65
                or abs(rates[1])>(150 if self.bump else 45) or abs(self.pitch)>24):
            raise ValueError('冲击或车体倾斜，停止')
        # Latch any activity. Constant speed must never re-enable boost.
        if delta>.018 or abs(h.rate)>3:
            self.responded=True

    def boost(self, elapsed):
        if self.bump:
            # Positive gyro Y pitches the -X nose upward. Latch descent.
            if self.crest is None and self.peak>=2 and self.pitch<=self.peak-1.4:
                self.crest=elapsed
            if self.crest is not None:
                self.level=PWM_MIN
                return
            if elapsed>=3.0:
                raise ValueError('越障超时，未检测到越顶')
            if elapsed>=self.next_step:
                self.next_step=elapsed+.09
                if self.pitch>=2 or (not self.responded and elapsed>.12):
                    if self.pitch<2 and self.level>=30:
                        raise ValueError('无爬坡证据，停止检查堵转')
                    self.level=min(PWM_MAX,self.level+2)
            return
        if self.responded:
            return
        if elapsed>=.54:
            raise ValueError('起步无明显响应，停止检查')
        self.level = 24 if elapsed>=.36 else 22 if elapsed>=.18 else PWM_MIN


def demand(target, yaw, rate, elapsed, level, bump=False):
    if abs(rate) > 220:
        raise ValueError('转速超限')
    if target == 0:
        if abs(yaw) > 12 or abs(rate) > 65:
            raise ValueError('直行偏航过大')
        if not bump and elapsed >= .7:
            return None
        # Positive yaw means left of course. Speed up the left wheel.
        correction = max(-2, min(2, round(.55*yaw + .045*rate)))
        return min(PWM_MAX,level+max(0,2*correction)), min(PWM_MAX,level+max(0,-2*correction))
    sign = 1 if target > 0 else -1
    progress = sign*yaw
    if progress < -3 or sign*rate < -30:
        raise ValueError('转向与预期相反')
    if elapsed >= .5 and progress < 3:
        raise ValueError('转向无明显响应，检查动力或打滑')
    if elapsed >= (5 if abs(target)==180 else 3):
        raise ValueError('转向超时')
    if progress + max(0, sign*rate)*.065 >= abs(target)-1:
        return None
    return -PWM_MIN*sign, PWM_MIN*sign


def run(board, w, target, publish, cancelled, rows, clock=time.monotonic, sleep=time.sleep, mode=None, recorder=None):
    if target not in TARGETS.values():
        raise ValueError('未知动作')
    h = Heading('+Z')
    launch = Launch(mode=="bump")
    passive = mode=="imu"
    board.version()
    phase = board.exchange(w.STATUS)[0]
    if board.key or phase not in (w.IDLE, w.DONE, w.ABORTED):
        raise ValueError('SW1 按下或底盘忙')
    current = None
    start = stopped = None
    next_accel = 0.
    next_tick = clock()
    deadline = next_tick + 7

    def guard():
        if cancelled() or clock() >= deadline:
            raise ValueError('取消或超时')
        if h.last is not None and clock()-h.last > .085:
            raise ValueError('IMU 采样中断')

    def expect(op, expected, *args):
        state, token, *_ = board.exchange(op, *args)
        if state != expected or board.key:
            raise ValueError('SW1 或底盘状态改变，取消本轮')
        return token

    try:
        if not passive:
            expect(w.STOP, w.IDLE)
        while True:
            sleep(max(0, next_tick-clock()))
            next_tick = max(next_tick+.02, clock()+.005)
            guard()
            cycle_start=clock()
            expect(w.STATUS, w.RUNNING if current else phase if passive else w.IDLE)
            # Keep STATUS and GYRO on every cycle. During stationary zeroing,
            # avoid a third UART round trip except for independent gravity samples.
            # Restore full-rate acceleration before enabling any motion.
            fresh_acc=(h.start is None or h.bias is not None or
                       cycle_start-h.start>=4.90 or cycle_start>=next_accel)
            if fresh_acc:
                marker, *raw = board.frame(ACCEL)
                if not marker&0x8000 or (marker&32767)>30:
                    raise ValueError('ACCEL_INVALID_OR_STALE')
                acc = tuple(w.signed(v)/8192 for v in raw)
                next_accel=cycle_start+.10
            xyz, age = board.gyro()
            if xyz is None or age is None or not 0 <= age <= 30:
                raise ValueError('IMU 数据过期')
            t = clock()-age*.001
            if h.last is not None and t-h.last < .003:
                if t < h.last-.01:
                    raise ValueError('IMU 时间倒退')
                continue
            h.update(t, xyz)
            guard()
            rates = [v-b for v,b in zip(xyz,h.bias or (0,0,0))]
            launch.observe(acc,h,rates,fresh_acc)
            publish(h.yaw, h.rate, acc)
            if recorder is not None:
                l,r=current or (0,0)
                recorder.tick(clock(),cycle_start,None,current,
                              mode.upper() if h.bias else 'ZERO',None,None,None,{},
                              values=dict(left_pwm=l,right_pwm=r,yaw_deg=h.yaw,rate_dps=h.rate),
                              pitch=launch.pitch)
            if h.bias is None:
                continue
            if start is None:
                hz=(h.n-1)/(t-h.start)
                print(f'B3_IMU_STATS gyro_hz={hz:.2f} samples={h.n} '
                      f'accel_samples={len(launch.samples)} max_gap_ms={1000*h.max_gap:.1f} '
                      f'z_residual_dps={h.rate:+.3f} sigma_max_dps={max(h.sigma):.3f}',flush=True)
                if abs(h.rate)>1:
                    raise ValueError('IMU_NOT_STILL: abs(z_residual_dps) > 1')
                if hz<40:
                    raise ValueError(f'IMU_RATE_LOW: {hz:.2f} Hz < 40 Hz')
                print('zero gyro dps',h.bias,'accel g',launch.rest)
                if passive:
                    return h.yaw
                start = clock()
                deadline = start + (3.5 if launch.bump else 1 if not target else 5.2 if target==180 else 3.2)
            now = clock()
            rows.append((t-h.start, h.yaw, h.rate, *(current or (0,0)), *acc, launch.pitch, *rates[:2]))
            if stopped is not None:
                if now-stopped >= .45:
                    if abs(h.rate)>4:
                        raise ValueError('停机后仍有明显角速度')
                    return h.yaw
                continue
            if not target:
                launch.boost(now-start)
            wanted = demand(target, h.yaw, h.rate, now-start, launch.level, launch.bump)
            if launch.crest is not None and now-start-launch.crest>=.28:
                wanted = None
            if wanted is None:
                if expect(w.STOP, w.IDLE)!=w.RUNNING:
                    raise ValueError('输出已中断，禁止重启')
                current = None
                stopped = clock()
                deadline = stopped + .8
                continue
            guard()
            if not current:
                token = expect(w.PREP, w.ARMED, 0, w.VERSION)
                if not token:
                    raise ValueError('无授权令牌')
                guard()
                current = tuple(PWM_MIN if v>0 else -PWM_MIN for v in wanted)
                expect(NAV, w.RUNNING, token, current[0]&65535, current[1]&65535, 0)
                seq, changed_beat = 0, clock()
            elif now-changed_beat >= .035:
                seq += 1
                guard()
                mags = [min(abs(old)+4,abs(new)) for old,new in zip(current,wanted)]
                expect(w.KEEP, w.RUNNING, token, seq, *mags)
                current = tuple(m if old>0 else -m for old,m in zip(current,mags))
                changed_beat = clock()
    finally:
        if not passive and board.exchange(w.STOP)[0] not in (w.IDLE, w.SW_STOP):
            raise RuntimeError('未确认停机，请断动力')


def main():
    import rclpy
    from std_msgs.msg import Float64
    from geometry_msgs.msg import Vector3
    from std_srvs.srv import Trigger
    sys.path.insert(0, os.environ['B3_APP'])
    import wire
    from service import validated
    name = os.environ['B3_MOVE']
    config = validated(Path(os.environ['B3_CAL']))
    if name!="imu" and (not config['driver_verified'] or any(config['encoder'][k]['forward_ph_sign'] != 1
                                            for k in ('left','right'))):
        raise ValueError('请核对驱动配置与两轮 PH +1')
    rclpy.init()
    node = rclpy.create_node('b3_base')
    yaw_pub = node.create_publisher(Float64, '/b3/yaw_rad', 1)
    rate_pub = node.create_publisher(Float64, '/b3/yaw_rate_rad_s', 1)
    acc_pub = node.create_publisher(Vector3, '/b3/accel_mps2', 1)
    cancel = False
    def stop(req, res):
        nonlocal cancel
        cancel = True
        res.success, res.message = True, '已请求取消，请核对停机'
        return res
    node.create_service(Trigger, '/b3/stop', stop)
    def cancelled():
        rclpy.spin_once(node, timeout_sec=0.)
        return cancel or not rclpy.ok()
    def publish(yaw, rate, acc):
        x,y,z = (v*9.80665 for v in acc)
        acc_pub.publish(Vector3(x=x,y=y,z=z))
        yaw_pub.publish(Float64(data=math.radians(yaw)))
        rate_pub.publish(Float64(data=math.radians(rate)))
    rows = []
    try:
        print('只读六轴检查，保持水平静止 5 秒' if name=='imu' else f'静止校零 5 秒后自动执行 {name}，SW1 或 Ctrl+C 取消')
        with wire.line('/dev/ttyAMA0') as board:
            if __package__:
                from .recording import RecordedBoard, RunLog
            else:
                from recording import RecordedBoard, RunLog
            log=RunLog('motion-'+name,dict(calibration=config))
            tap=RecordedBoard(board,log)
            reason='interrupted'
            try:
                yaw = run(tap, wire, TARGETS[name], publish, cancelled, rows, mode=name, recorder=tap)
                reason='completed'
            except BaseException as exc:
                log.emit('exception',error=repr(exc))
                raise
            finally:
                log.close(reason)
        if name=="imu":
            print("B3_IMU_OK")
            return
        error = yaw-TARGETS[name]
        print(f'{name} yaw={yaw:+.2f}° error={error:+.2f}°')
        print('B3_MOTION_DONE' if abs(error)<=5 else 'B3_MOTION_CHECK_REQUIRED')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        with open('motion.csv' if name!='imu' else os.devnull,'w',newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['time_s','yaw_deg','rate_dps','left_pwm','right_pwm','ax_g','ay_g','az_g','pitch_deg','gx_dps','gy_dps'])
            writer.writerows(rows)


if __name__ == '__main__':
    main()
