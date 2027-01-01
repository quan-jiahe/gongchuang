"""No ROS installation or hardware required."""
import json,os,sys,time,threading,urllib.request
from pathlib import Path

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src/b3_robot'))
app=Path(os.environ['B3_APP']) if 'B3_APP' in os.environ else next(root.parent.glob('装车准备_离线联调/18_*/01_Pi上位机_2.3.4_完整程序'))
sys.path.insert(0,str(app))
from b3_robot.control import Control,wheels,POSES
from dashboard import Hub,MockBoard,validated,Camera,make_server

def rejected(fn):
    try:fn()
    except ValueError:return
    raise AssertionError('unsafe acceptance')

now=10.
board=MockBoard(lambda:now)
hub=Hub(board,validated(app/'config_demo.json'),True,True)
hub.epoch=0
hub.mono=board.clock
hub.poll()
ctrl=Control(hub,board.clock)
for args in [(21,21),(1,1),(10,11),(float('nan'),0)]:
    rejected(lambda:wheels(*args))
for args,direction in [((10,10),'forward'),((-10,-10),'back'),((-10,10),'left'),((10,-10),'right')]:
    assert wheels(*args)['direction']==direction
def go():
    # The simulated next message must follow arm(), even on a coarse Windows clock.
    stamp=max(time.time_ns(),ctrl.last_stamp+1)
    ctrl.drive(10,10,stamp,stamp)
rejected(go)
ctrl.arm()
hub.epoch+=1
rejected(go)
ctrl.arm()
rejected(lambda:ctrl.drive(10,10,1,time.time_ns()))
go()
assert board.duty==(10,10)
now+=.13
ctrl.tick()
assert board.duty==(0,0)
rejected(go)
ctrl.arm()
go()
board.key=True
hub.poll()
assert board.duty==(0,0)
ctrl.stop()
board.key=False
hub.poll()
rejected(go)
for pose,expected in zip(POSES,[1167,1667,1000,1500]):
    ctrl.arm()
    ctrl.pose(pose)
    for _ in range(125):
        now+=.04
        hub.poll()
        ctrl.tick()
    assert board.refs[int(pose.startswith('look'))]==expected and not ctrl.ticket
with make_server(0,hub,Camera(demo=True)) as srv:
    t=threading.Thread(target=srv.serve_forever,daemon=True);t.start()
    try:
        with urllib.request.urlopen('http://127.0.0.1:%d/api/state'%srv.server_port,timeout=2) as response:
            state=json.load(response)
        assert state['demo'] and state['up'] and state['servo_refs']['gate']['angle']==210
    finally:srv.shutdown();t.join()
print('B3_CORE_OK: watchdog, SW1, stale input, four poses, shared UI')
