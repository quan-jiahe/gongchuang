"""Replay recorded JPEGs + YOLO boxes offline. No serial, camera, or motion output.

Run with Python from ros2_ws. Optional arguments are directories of downloaded
pick-*.zip files or individual run directories. Prefer the fullest copy of each run.
"""
from collections import Counter
from contextlib import ExitStack
import csv
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pick_camera import Observer
from b3_robot.pick_trial import Trial, DEFAULTS
from b3_robot.race import STOP


def sources(paths, stack):
    best = {}

    def register(name, read, files):
        run = name.removeprefix('B3-pick-')
        size = sum(f.startswith('frames/') and f.endswith('.jpg') for f in files)
        if size > best.get(run, (0,))[0]:
            best[run] = (size, read, files)

    for path in paths:
        if (path/'run.json').is_file():
            register(path.name, lambda f, p=path: (p/f).read_bytes(),
                     {f.relative_to(path).as_posix() for f in path.rglob('*') if f.is_file()})
            continue
        for archive in ([path] if path.is_file() else path.glob('pick-*.zip')):
            z = stack.enter_context(ZipFile(archive))
            for key in z.namelist():
                if not key.endswith('/run.json'):
                    continue
                prefix = key[:-len('run.json')]
                register(prefix.strip('/'), lambda f, p=prefix, z=z: z.read(p+f),
                         {s[len(prefix):] for s in z.namelist() if s.startswith(prefix)})
    return best


def replay(source, *, cv_only=False):
    _, read, files = source
    obs = Observer()
    rows = {}
    packets = [json.loads(line) for key in sorted(files)
               if key.startswith('frames-') and key.endswith('.jsonl')
               for line in read(key).splitlines()]
    for item in sorted(packets, key=lambda r: r['packet']['seq']):
        p = item['packet']
        name = 'frames/' + item['file']
        if name not in files or p['mode'] == 'WAIT':
            continue
        image = cv2.imdecode(np.frombuffer(read(name), np.uint8), cv2.IMREAD_COLOR)
        assert image is not None, name
        t = p['stamp']
        boxes = [] if cv_only and p['mode'] != 'FAR' else p['boxes']
        rows[p['seq']] = dict(obs.observe(p['mode'], image, boxes, t, t),
                              frame_id=p['frame_id'])
    return rows


def first_action(rows, state):
    """Stop at the first command. Later recorded images belong to the old trajectory."""
    mode = {'FIND': 'FAR', 'TAKE': 'NEAR', 'WEDGE': 'WEDGE'}[state]
    frames = [f for f in rows.values() if f['mode'] == mode]
    t = frames[0]['stamp']
    q = Trial(t-1, 0, DEFAULTS)
    q._enter(state, t-.05)
    for f in frames:
        if f['stamp'] - t > .5:
            break
        cmd = q.step(f['stamp']+.03, 0, f, {}, lambda *_: False)
        if cmd != STOP:
            return q.note, cmd
    raise AssertionError(f'{state}: no action within first 0.5s')


def verify(run, source):
    rows = replay(source)
    counts = Counter(p['mode'] for p in rows.values())
    check = sum(bool(p.get('inside')) for p in rows.values())
    ready = sum(bool(p.get('ready')) for p in rows.values())
    print(run, dict(counts), 'ready', ready, 'inside', check)
    if run in ('190603', '185406'):
        note, cmd = first_action(rows, 'FIND')
        assert note == 'V_WEDGE_PUSH' and cmd[0] == 'drive' and min(cmd[1:]) > 0, (note, cmd)
        assert first_action(rows, 'TAKE')[1] == ('servos', 120, 0)
        for mode, expected in [('NEAR', 193 if run == '185406' else 623),
                               ('WEDGE', 0 if run == '185406' else 241)]:
            frames = [f for f in rows.values() if f['mode'] == mode]
            assert len(frames) == expected, 'Full-resolution run required'
            assert all('direct_x' not in f and not f.get('ready') for f in frames)
            assert all(f.get('layout') == 'V' or f['reason'] == 'HSV_CONFIRM' for f in frames)
            if frames:
                print(' ', mode, Counter(f['reason'] for f in frames))
        if run == '190603':
            note, cmd = first_action(rows, 'WEDGE')
            assert note == 'V_WEDGE_PUSH' and min(cmd[1:]) > 0, (note, cmd)
            print('  first closed-gate action', note, cmd)
    elif run == '181154':
        assert 'direct_x' not in rows[814]
        # The old controller opened on push count. Re-evaluate its last settled
        # closed-gate frames from the servo wait as WEDGE before deciding.
        _, read, files = source
        obs = Observer()
        settled = {}
        for key in sorted(files):
            if not key.startswith('frames-') or not key.endswith('.jsonl'):
                continue
            for line in read(key).splitlines():
                item = json.loads(line)
                p = item['packet']
                if 1111 <= p['seq'] <= 1113:
                    im = cv2.imdecode(np.frombuffer(read('frames/'+item['file']), np.uint8), 1)
                    settled[p['seq']] = obs.observe('WEDGE', im, p['boxes'], p['stamp'], p['stamp'])
        assert first_action(settled, 'WEDGE')[0] == 'V_CLEAR_OPEN'
        assert ready and check == counts['CHECK'] == 16
    elif run == '180426':
        reasons = {p['reason'] for p in rows.values()}
        assert {'STAGGER_FORK', 'BAR_CLEAR'} <= reasons
        assert ready and check == counts['CHECK'] > 0
    elif run == '140117':
        assert ready and all('pile_source' not in f for f in rows.values())


def replay_depth(source, *, cv_only=False):
    """Check independent 201015 clips. Stop at the new command in each clip."""
    _, read, _ = source
    frames = {p['frame_id']: p for p in replay(source, cv_only=cv_only).values()}
    ticks = list(csv.DictReader(io.StringIO(read('telemetry.csv').decode('utf-8-sig'))))
    settings = json.loads(read('run.json'))['settings']['tuning']

    def clip(start, end):
        for r in ticks:
            if start <= float(r['s']) < end and r['frame_id'] in frames:
                yield r, frames[r['frame_id']]

    def until(start, end, state, note):
        q = None
        for r, f in clip(start, end):
            now = float(r['stamp'])
            if q is None:
                q = Trial(now, 0, settings)
                q._enter(state, now-.15)
            cmd = q.step(now, float(r['yaw_deg']), f, dict(yaw_rate=float(r['rate_dps'])), None)
            if q.note == note:
                print('  %.3f' % float(r['s']), note, cmd)
                return cmd
            assert q.state == state, q.note
        raise AssertionError('missing '+note)

    closed = {f['frame_id']:f for r, f in clip(28.875, 44.89)
              if json.loads(r['match']).get('reason') == 'WEDGE_NO_SEAM'}
    pairs = sum(f['reason']=='STAGGER_FORK' for f in closed.values())
    print('201015', 'CV only' if cv_only else 'YOLO + CV', 'closed-gate pair frames', pairs, '/', len(closed))
    assert len(closed) == 142 and pairs >= .95*len(closed)
    assert until(26.92, 27.39, 'FIND', 'ALIGN_BRAKE') == STOP
    assert until(29.61, 30.20, 'WEDGE', 'V_FORK_OPEN') == ('servo', 'gate', 210)
    assert until(45.94, 46.58, 'TAKE', 'STAGGER_LEFT') == ('drive', 28, -28)
    wing = [f for _, f in clip(47., 47.50)]
    assert wing and all(f['reason'] == 'BAR_CLEAR' and not f.get('ready') for f in wing)
    assert until(57.62, 58.8, 'TAKE', 'SINGLE_READY') == STOP
    assert not any(f.get('depth_source') for _, f in clip(57.62, 60.))
    assert until(60.85, 61.25, 'CHECK', 'CHECK_LOAD') == STOP
    assert any(f.get('inside') for _, f in clip(60.85, 61.25))


def replay_gate(source, run):
    """Re-evaluate independent decisions, without simulating new vehicle motion."""
    _, read, files = source
    ticks = list(csv.DictReader(io.StringIO(read('telemetry.csv').decode('utf-8-sig'))))
    cfg = json.loads(read('run.json'))['settings']['tuning']
    frames = {}
    for key in files:
        if key.startswith('frames-') and key.endswith('.jsonl'):
            for line in read(key).splitlines():
                item = json.loads(line)
                frames[item['packet']['frame_id']] = item
    obs = Observer()

    def observe(r, mode):
        item = frames[r['frame_id']]
        p = item['packet']
        image = cv2.imdecode(np.frombuffer(read('frames/'+item['file']), np.uint8), 1)
        return obs.observe(mode, image, p['boxes'], p['stamp'], float(r['stamp']))

    def clip(start, end, state, approach=False):
        q = None
        for r in ticks:
            if not start <= float(r['s']) < end:
                continue
            now = float(r['stamp'])
            if q is None:
                q = Trial(now, 0, cfg)
                first = next(t for t in ticks if t['state'] == 'POSE_FAR')
                q.level = [float(first[k+'_g']) for k in ('ax','ay','az')]
                q._enter(state, now if state.startswith('POSE_') else now-.2)
                if approach:
                    q.tracking = True
                    q.motor = ('drive', 24, 24)
                    q.until = now+1.
            imu = dict(gyro_stamp=now-float(r['gyro_age_ms'])*.001,
                       gyro_xyz=[float(r[k+'_dps']) for k in ('gx','gy','gz')],
                       accel_stamp=float(r['accel_stamp']),
                       accel_xyz=[float(r[k+'_g']) for k in ('ax','ay','az')])
            f = dict(json.loads(r['match']), stamp=float(r['image_stamp']))
            if q.state == 'CHECK':
                f = observe(r, 'CHECK')
            cmd = q.step(now, 0, f, imu, lambda role, a: r[role+'_done_deg']==str(a))
            if approach and q.state == 'POSE_WEDGE' and r['state'] == 'RESET_OPEN':
                # The old path diverges at this tick. No later sensor samples
                # can establish whether the new gate stroke finishes cleanly.
                return q.state, cmd
            if q.note == 'REARM' and run == '205405':
                return q.note, cmd
            if (approach or state == 'POSE_WEDGE') and q.state == 'WEDGE':
                return q.state, cmd
            if q.state in ('RESET_OPEN', 'DONE'):
                print('  %.3f' % float(r['s']), q.result or q.note, cmd)
                return q.result or q.note, cmd
        raise AssertionError(('no gate decision', start, q.state))

    jam = ('JAM_TILT', ('servo','gate',210))
    if run == '205405':
        changes = Counter()
        prev = None
        for r in ticks:
            report = json.loads(r['match'])
            decision = report.get('decision')
            t = float(r['s'])
            if decision == 'WEDGE_DANGER' and prev != decision:
                f = observe(r, 'WEDGE')
                assert f.get('verified_black') and not f.get('veto'), f
                changes['black'] += 1
            if decision == 'SWITCH_WEDGE' and prev != decision and 35 < t < 48:
                assert clip(t-.16, t+.45, 'TAKE', True) == ('POSE_WEDGE', ('servos',120,0))
                changes['brake'] += 1
            prev = decision
        print('  false retreats avoided at trigger', dict(changes))
        assert changes == {'black':4, 'brake':7}
        assert clip(31.23, 31.80, 'TAKE') == ('REARM', STOP)
        assert clip(49.1, 50.3, 'TAKE', True) == ('WEDGE', STOP)
        assert clip(54.14, 56.4, 'TAKE') == ('CLOSED_SINGLE', STOP)
        return
    if run == '201015':
        assert clip(46.88, 48.43, 'TAKE') == jam
        assert clip(50.14, 51.25, 'POSE_WEDGE') == ('WEDGE', STOP)
        assert clip(59.35, 61.3, 'TAKE') == ('CLOSED_SINGLE', STOP)
        return
    assert clip(24.94, 26.25, 'POSE_FAR') == jam
    actions = Counter()
    seen = set()
    for r in ticks:
        if json.loads(r['match']).get('reason') != 'WEDGE_DANGER' or r['frame_id'] in seen:
            continue
        seen.add(r['frame_id'])
        f = observe(r, 'WEDGE')
        assert f.get('gate_artifacts') and not f.get('veto'), f
        if r['state'] == 'V_OPEN':  # stale WEDGE packet after a confirmed opening
            continue
        assert f.get('layout') == 'V' and 'direct_x' not in f, f
        note, cmd = first_action({0:f}, 'WEDGE')
        assert note in ('V_ALIGN', 'V_WEDGE_PUSH') and cmd[0]=='drive', (note, cmd)
        actions[note] += 1
    print('  gate false positives', dict(actions))
    assert sum(actions.values()) == 7
    assert clip(66.605, 69., 'TAKE') == ('CLOSED_SINGLE', STOP)


def replay_alignment(run, source):
    """Replay logged observations, not vehicle dynamics. No encoder feedback."""
    _, read, _ = source
    settings = json.loads(read('run.json'))['settings']['tuning']
    modes = {'NEAR_ALIGN': 'TAKE', 'FAR_ALIGN': 'FIND', 'V_ALIGN': 'WEDGE'}
    counts = Counter()
    stalled = []
    q = None
    for r in csv.DictReader(io.StringIO(read('telemetry.csv').decode('utf-8-sig'))):
        f = json.loads(r['match'] or '{}')
        decision = f.get('decision')
        if decision not in modes:
            q = None
            continue
        now = float(r['stamp'])
        if q is None or q.state != modes[decision]:
            q = Trial(now, 0, settings)
            q._enter(modes[decision], now - .3)
        f['stamp'] = float(r['image_stamp'])
        cmd = q.step(now, float(r['yaw_deg']), f, dict(yaw_rate=float(r['rate_dps'])), None)
        if cmd[0] != 'drive' or not (q.aligning or q.split.phase == 'V_ALIGN'):
            continue
        assert cmd[1] == -cmd[2] and 20 <= abs(cmd[1]) <= q.cfg['align_max_pwm']
        assert cmd[1] * f['dx'] > 0
        counts[decision] += 1
        if run == '193649' and 35.12 <= float(r['s']) < 36.3:
            stalled.append((float(r['s']), abs(cmd[1])))
    assert all(counts[name] for name in modes), counts
    print(run, 'alignment commands', dict(counts))
    if run == '193649':
        assert stalled and stalled[0][1] == 22
        peak = next(t for t, pwm in stalled if pwm == 28)
        assert peak - stalled[0][0] < .7
        print('  stalled turn: 22 to 28 in %.3f s' % (peak - stalled[0][0]))


def replay_jan2(source, run):
    """Use independent recorded windows, not subsequent motion from a different action."""
    _, read, _ = source
    frames = {f['frame_id']: f for f in replay(source).values()}
    ticks = list(csv.DictReader(io.StringIO(read('telemetry.csv').decode('utf-8-sig'))))
    def segment(start, end, mode):
        unique = {}
        for tick in ticks:
            f = frames.get(tick['frame_id'])
            if f and f['mode'] == mode and start <= float(tick['s']) <= end:
                unique[tick['frame_id']] = f
        return list(unique.values())

    if run == '140958':
        for start, end, mode, state in [(20.48,21.1,'NEAR','TAKE'), (22.14,22.5,'CHECK','CHECK')]:
            clip = segment(start,end,mode)
            assert len(clip) >= 9 and all(f.get('black_contact') and not f['inside'] for f in clip)
            t = clip[0]['stamp']
            q = Trial(t-1,0,DEFAULTS)
            q._enter(state,t-.1)
            for f in clip[:2]:
                cmd = q.step(f['stamp'],0,f,{},None)
            expected = ('servo','gate',210) if state == 'CHECK' else ('drive',-26,-26)
            assert cmd == expected and q.note == 'BLACK_RELEASE' and not q.result
            print(run, mode, len(clip), 'black contacts', q.note, cmd)
        return

    for t in (10.28,12.49,15.77,19.96,23.26):
        clip = segment(t-.025,t+.09,'FAR')
        assert clip and all('direct_x' not in f for f in clip)
        assert any(f.get('layout') == 'V' for f in clip)
    for t in (36.91,42.16,47.81,52.28):
        clip = segment(t-.05,t+.04,'NEAR')
        assert clip and any(f.get('wing_right',[0]*4)[3] >= 275 for f in clip)
    # Replay the actual IMU, servo completion and image timestamps through
    # the first outward stroke. Do not seed which side was obstructed.
    cfg = json.loads(read('run.json'))['settings']['tuning']
    for start, end in [(36.53,37.), (41.82,42.2), (47.1,51.4), (51.7,55.7)]:
        q = None
        notes = []
        for r in ticks:
            if not start <= float(r['s']) <= end:
                continue
            now = float(r['stamp'])
            if q is None:
                q = Trial(now,0,cfg)
                q._enter('TAKE',now-.3)
            imu = dict(gyro_stamp=now-float(r['gyro_age_ms'])*.001,
                       gyro_xyz=[float(r[k+'_dps']) for k in ('gx','gy','gz')],
                       accel_stamp=float(r['accel_stamp']),
                       accel_xyz=[float(r[k+'_g']) for k in ('ax','ay','az')])
            cmd = q.step(now, float(r['yaw_deg']), frames.get(r['frame_id'], {}), imu,
                         lambda role,a: r[role+'_done_deg'] == str(a))
            if not notes or q.note != notes[-1]:
                notes.append(q.note)
            if q.note == 'PEEL_OUT_RIGHT':
                break
        assert q.note == 'PEEL_OUT_RIGHT' and cmd == ('drive',28,-28), notes
        expected = ['JAM_TILT','JAM_BACK','PEEL_APPROACH_RIGHT'] if start > 47 else ['PEEL_AT_FORK']
        assert [note for note in notes if note in expected] == expected, notes
        print('  %.3f' % float(r['s']), notes)
    check = segment(55.9,58.,'CHECK')
    assert len(check) >= 3 and all(f['inside'] for f in check)
    print(run, '5 crowded views, 4 wing sightings,', q.note, cmd, 'clean check',len(check))


if __name__ == '__main__':
    cv2.setNumThreads(1)
    paths = list(map(Path, sys.argv[1:])) or [ROOT/'records/pick-downloads',
        Path.home()/'Desktop/B3-pick-20270101-181154-pick-05fcf4a9']
    with ExitStack() as stack:
        data = sources(paths, stack)
        for key in data:
            if key.startswith(('20270102-140433-pick-', '20270102-140958-pick-')):
                replay_jan2(data[key], key.split('-')[1])
            if key.startswith(('20270101-205405-pick-', '20270101-203727-pick-', '20270101-201015-pick-')):
                print('Gate replay', key)
                replay_gate(data[key], key.split('-')[1])
            if key.startswith('20270101-201015-pick-'):
                replay_depth(data[key])
                replay_depth(data[key], cv_only=True)
        for run in ('193649', '193534'):
            key = next((name for name in data if name.startswith('20270101-'+run+'-pick-')), None)
            if key:
                replay_alignment(run, data[key])
        for run in ('190603', '185406', '181154', '180426', '140117'):
            key = next((name for name in data if name.startswith('20270101-'+run+'-pick-')), None)
            if key is None:
                raise SystemExit('Missing recording: '+run)
            verify(run, data[key])
