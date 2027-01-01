import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
app = Path(os.environ['B3_APP']) if 'B3_APP' in os.environ else next(
    root.parent.glob('装车准备_离线联调/18_*/01_Pi上位机_2.3.4_完整程序'))
sys.path[:0] = [str(root/'src/b3_robot'), str(app)]
from b3_robot.wheel_test import run, infer
from b3_robot.encoder_check import stats, assess, phases
assert phases([65530,7,0,0,1,0],[2,7,0,2,65534,0]) == dict(A=8,B=0,both=0,A_level=1,B_level=0,soft=-3,reg=0)
from service import Hub, MockBoard, validated


def simulate(fault=None):
    now = 10.
    board = MockBoard(lambda: now)
    board.counter = [65530., 2.]
    cfg = validated(app/'config_demo.json')
    if fault == 'ph':
        cfg['encoder']['right']['forward_ph_sign'] = -1
    hub = Hub(board, cfg, True, True)
    hub.mono = board.clock
    moves = []

    def wait():
        nonlocal now
        now += .03
        if any(board.duty):
            if not moves or moves[-1] != board.duty:
                moves.append(board.duty)
            if fault == 'stop':
                board.key = True
            if fault == 'stall':
                now += .16
        if fault == 'drift':
            board.counter[1] += 2
        if fault == 'between' and hub.last:
            board.key = True

    try:
        rows = run(hub, wait, lambda line: None)
    except RuntimeError:
        assert fault in ('stop', 'stall', 'drift', 'between')
        assert len(moves) == (0 if fault == 'drift' else 1)
    else:
        assert fault in (None, 'ph')
        right = -12 if fault == 'ph' else 12
        assert moves == [(12,0),(-12,0),(0,right),(0,-right)]
        assert rows['left']['forward_count_sign'] == 1
        assert rows['right']['forward_count_sign'] == (-1 if right > 0 else 1)
    assert board.duty == (0,0) and hub.active is None


for case in (None,'ph','stop','stall','drift','between'):
    simulate(case)
for a,b in [([2,0],[-12,0]),([10,0],[11,0]),([10,7],[-11,0])]:
    assert infer([dict(delta=a),dict(delta=b)],0)[0] is None
still = stats([0,0,0])
pos = stats([65534,1,3])
neg = stats([3,1,65534])
assert pos['net']==5 and neg['net']==-5
assert assess([[pos,still],[neg,still]],0)[0]==1
assert assess([[still,neg],[still,pos]],1)[0]==-1
bounce = stats([0,65535,0,65535,0])
assert '抵消' in assess([[bounce,still],[neg,still]],0)[1]
assert '未见' in assess([[still,still],[still,still]],1)[1]
assert '另一侧' in assess([[pos,neg],[neg,still]],0)[1]
print('B3_WHEEL_TEST_OK')
