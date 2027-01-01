"""Demo 07. Offline replay of the race logic, with no camera or motor access.

This synthesizes perception *results*, not pixels or contact physics. The
fixture deliberately lives under tests. It is never saved as a car profile.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/b3_robot'))
from b3_robot.heading import Heading
from b3_robot.race import Race, STOP, blank_profile, mask_from, missing
from b3_robot.race_button import RaceButton, SW2, SW3, SW4


def fixture():
    cfg = blank_profile()
    cfg['motion'].update(turn_pwm=25, brake_s=.01, turn_error_deg=.5, rest_dps=1,
                         rush_s=.8, reverse_s=.4, scan_pwm=20, carry_pwm=28,
                         push_s=.3, exit_s=.4)
    cfg['vision'].update(max_age_s=.25, frames=3, pose_error=1, switch_m=.25,
                         mouth_m=.08, center_m=.01, turn_deg=5, track_m=.07,
                         sweep_m=.08, coast_m=.02, margin_px=1, foreground_delta=1,
                         max_residual_px=1)
    cfg['zone'].update(red='synthetic', blue='synthetic', purple='synthetic',
                       black='synthetic', min_area=1, divider_fraction=.5,
                       lip_fraction=.5, align_px=8, release_y=330, inset_px=1, level_px=1)
    for pose in cfg['poses'].values():
        pose.update(dict.fromkeys(pose, 'synthetic'))
    return cfg


class Buttons:
    """Only the four-key read command is allowed in this mock."""
    def frame(self, op):
        assert op == 0x1C
        return 0xB304, self.mask, 0, 0


def zone(**changes):
    result = dict(dx=0, lip_y=340, level=True, blocked=False, inside=0, delivered=False)
    result.update(changes)
    return result


class Scene:
    """Advance synthetic observations only when the required commands occur."""
    def __init__(self):
        self.rush_steps=0
        self.pose = {'gate': 120, 'gimbal': 90}
        self.distance, self.lip = .35, 250
        self.scanned = self.saw_own = self.pushed = self.exited = False

    def observe(self, state, team, now):
        f = dict(stamp=now, pile=dict(hit=self.rush_steps>=16), calibrated=True, pose=[self.pose['gate'], self.pose['gimbal']],
                 pocket='empty', entry_clear=True, targets=[], zones={})
        other = 'blue' if team == 'red' else 'red'
        if state == 'FIND' and self.scanned:
            # The nearest green has a narrower approach than the requested one.
            f['targets'] = [[self.distance - .06, .12, .02], [self.distance, 0, .04]]
        if state == 'TAKE':
            f['targets'] = [[self.distance, 0, .04]]
            if self.distance < .14:
                f.update(pocket='entering', cargo_xy=[self.distance, 0])
        if (state == 'TAKE' and self.distance < .09) or state in ('CONFIRM', 'CARRY'):
            f.update(pocket='single', cargo_xy=[self.distance, 0])
        if state == 'CARRY':
            f['zones'][other] = zone()
            if self.saw_own:
                f['zones'][team] = zone(lip_y=self.lip)
        if state == 'PUSH':
            f.update(pocket='single', cargo_xy=[self.distance, 0])
            f['zones'][team] = zone()
        if state == 'VERIFY' and self.pushed and self.exited:
            f['zones'][team] = zone(inside=1, delivered=True)
        return f

    def apply(self, state, cmd):
        if cmd[0] == 'servo':
            self.pose[cmd[1]] = cmd[2]
        if cmd[0] != 'drive':
            return 0.
        _, left, right = cmd
        if left == -right:
            if state == 'FIND':
                self.scanned = True
            if state == 'CARRY':
                self.saw_own = True
            return 112.5 if right > 0 else -112.5  # simulated gyro Z, degrees/s
        if state=='RUSH' and left==right>0:
            self.rush_steps+=left/50
        if state in ('FIND', 'TAKE') and left == right > 0:
            self.distance -= .008
        if state == 'CARRY' and left == right > 0:
            self.lip += 4
        if state == 'PUSH' and left == right > 0:
            self.pushed = True
        if state == 'EXIT' and left == right < 0:
            self.exited = True
        return 0.


def replay(team):
    colour, key = ('红', 0) if team == 'red' else ('蓝', SW3)
    board, keys, gyro, scene = Buttons(), RaceButton(), Heading('+Z'), Scene()
    # 50 Hz static bias calibration, then select, release and start.
    for i in range(260):
        gyro.update(i / 50, (0, 0, .125))
    events = []
    for board.mask in [0]*6 + [key]*6 + ([0]*6 + [SW4]*6)*2:
        i += 1
        gyro.update(i / 50, (0, 0, .125))
        event = keys.update(i / 50, mask_from(board))
        if event:
            events.append(event)
    assert events == (['blue'] if key else []) + ['confirm','start'] and keys.running and gyro.bias is not None
    print(f'\n{colour}方 → SW4 确认 → 松开 → SW4 启动')
    race = Race(fixture(), keys.team, i / 50, gyro.yaw)
    frame, rate, previous = None, 0., None
    board.mask = 0
    for _ in range(1500):
        i += 1
        now = i / 50
        gyro.update(now, (0, 0, rate + .125))
        assert keys.update(now, mask_from(board)) is None
        state, origin = race.state, race.origin
        if i % 5 == 0:  # 10 Hz observations, deliberately slower than control
            frame = scene.observe(state, team, now)
        cmd = race.step(now, gyro.yaw, gyro.rate, frame, lambda role, angle: scene.pose[role] == angle)
        if (state, cmd) != previous and cmd != STOP:
            if cmd[0] == 'drive':
                label = f'左右 PWM {cmd[1]:+d}% / {cmd[2]:+d}%'
                if state == 'RUSH':
                    assert cmd == ('drive', 50, 50)
                    label += '  冲散'
                if state == 'CARRY' and cmd[1] > 0:
                    label += f'  前往{colour}方物资区'
            else:
                label = ('H1 前框' if cmd[1] == 'gate' else 'H2 云台') + f' {cmd[2]}°'
            print(f'  {now-race.started:5.2f}s  {state:8s}  {label}')
        previous = state, cmd
        rate = scene.apply(state, cmd)
        if state != race.state:
            if state in ('TURN', 'SPIN'):
                delta = gyro.yaw-origin
                assert abs(delta - (45 if state == 'TURN' else 360)) < .5
                print(f'          +Z 积分左转 {delta:.1f}°，累计 {gyro.yaw:.1f}°')
            elif state == 'FIND':
                assert race.target and race.target[1] == 0
                print(f'          选中独立绿块，前方 {race.target[0]:.2f} m，切入通道更宽')
            elif state == 'CONFIRM':
                print('          落框后确认同一绿块，未夹带')
        if race.state == 'DONE':
            break
    expected = ('TURN RUSH SETTLE SPIN BACK OPEN FIND DOWN TAKE CLOSE CONFIRM '
                'UP CARRY RELEASE PUSH EXIT VERIFY DONE').split()
    assert race.trace == expected, race.trace
    assert scene.exited and scene.pushed and scene.saw_own and race.released
    print(f'          DONE 退车后复核，{colour}方物资区内新增 1 件，首趟逻辑通过')


def driver_replay():
    from test_race_driver import Board, pulse
    from b3_robot.race_driver import Driver
    board=Board()
    calibration=dict(driver_verified=True,servo=dict(gate='gate',gimbal='gimbal'),
                     encoder={s:dict(forward_ph_sign=1) for s in ('left','right')})
    driver=Driver(board,board,calibration,pulse,lambda:board.t)
    for i in range(260):
        board.t+=.02
        driver.sample()
    driver.arm()
    machine=Race(fixture(),'red',board.t,0)
    scene=Scene()
    frame=None
    peak=0
    try:
        for i in range(2000):
            board.t+=.02
            _,yaw,rate=driver.sample()
            state=machine.state
            if i%5==0:
                frame=scene.observe(state,'red',board.t)
            cmd=machine.step(board.t,yaw,rate,frame,driver.servo_done)
            driver.apply(cmd)
            if state=='RUSH':
                peak=max(peak,*driver.pwm)
            if cmd[0]=='servo':
                scene.apply(state,cmd)
            board.gz=scene.apply(state,('drive',*driver.pwm) if any(driver.pwm) else STOP)
            if machine.state=='DONE':
                break
        assert peak==50 and machine.state=='DONE', (peak,machine.trace)
        assert not any(driver.pwm)
        print('B3_RACE_DRIVER_OK 真实调度器 + 模拟板，验证升至 50%、舵机完成和单绿交付')
    finally:
        driver.stop()


def checks():
    cfg = blank_profile()
    assert 'motion.rush_s' in missing(cfg)
    try:
        Race(cfg, 'red', 0, 0)
    except ValueError as error:
        assert '待实测' in str(error)
    else:
        raise AssertionError('空白标定意外通过')

    def staged(state):
        race = Race(fixture(), 'red', 0, 0)
        race.go(state, 1., 0)
        race.entered = True
        race.target = (.08, 0)
        f = dict(stamp=1., calibrated=True, pose=race.poses[state], pocket='single',
                 cargo_xy=[.08, 0], entry_clear=True, targets=[], zones={'red': zone()})
        return race, f

    def step(t, frame):
        return race.step(t, 0, 0, frame, lambda *args: False)

    race, f = staged('CARRY')
    f['zones']['red']['lip_y'] = 200
    assert step(1., f)[0] == 'drive'
    assert step(1.4, f) == STOP
    race, f = staged('CONFIRM')
    for t in (1., 1.05, 1.1):
        assert step(t, f) == STOP and race.state == 'CONFIRM'
    assert race.hits == 1  # one frame must never count as three
    for state, fields in (
        ('FIND', dict(pocket='conflict')), ('TAKE', dict(pocket='conflict')),
        ('TAKE', dict(entry_clear=False)), ('CONFIRM', dict(cargo_xy=[.35, 0])),
        ('CARRY', dict(pocket='empty')),
    ):
        race, f = staged(state)
        f.update(fields)
        assert step(1., f) == STOP and race.state == 'RESET_OPEN'
    race, f = staged('CARRY')
    f['zones'] = {'blue': zone()}
    assert step(1., f)[1] < 0 and not race.released
    for zones in ({'blue': zone(inside=1, delivered=True)},
                  {'red': zone(inside=1, delivered=True, blocked=True)},
                  {'red': zone(inside=1, delivered=False)},
                  {'red': zone(inside=2, delivered=True)}):
        race, f = staged('VERIFY')
        race.released = True
        f.update(zones=zones, pocket='empty')
        for i in range(4):
            f['stamp'] = 1 + i/10
            assert step(f['stamp'], f) == STOP and race.state == 'VERIFY'
    race,f=staged('TAKE')
    f.update(pocket='empty',targets=[[.08,0,.12]])
    step(1., f)
    assert not race.entered
    f.update(stamp=1.05,pocket='single')
    assert step(1.05, f)==STOP and race.state=='RESET_OPEN'
    race=Race(fixture(),'red',0,0,'opening')
    for t,yaw in [(0,0),(.5,46),(.52,45),(.6,45),(.7,45),(.8,45),(.9,45),(1.,45),(5,405),(5.1,405)]:
        race.step(t,yaw,0,dict(stamp=t,pile=dict(hit=t>=.7)),None)
    assert race.trace==['TURN','RUSH','SETTLE','SPIN','TRIAL_END'],race.trace
    print('\n回归通过：空白标定、过期帧、重复帧、夹带或粘连、换件、丢件、错方及落区复核')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('回归检查使用断言，请关闭 Python -O 优化')
    print('Demo 07 无车逻辑回放。按键、陀螺、视觉结论、舵机反馈均为合成输入。')
    print('不接硬件，不验证碰撞、图像识别或实车得分，显示的是目标 PWM。')
    for team in ('red', 'blue'):
        replay(team)
    checks()
    driver_replay()
    print('B3_RACE_OK')
