import contextlib
import io
import csv
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/b3_robot'))
from b3_robot.heading import acquire, Heading, axis_report


class Sim:
    key=False
    t=0.
    def version(self):return '2.3'
    def exchange(self,op):
        assert op==16
        self.t+=.007
        return 0,0,0,0
    def board_ms(self):
        self.t+=.010
        return (round(1000*self.t)-2000)&0xffffffff
    def gyro(self):
        self.t+=.01
        w=0.
        for start,rate in [(16,30),(24,-30),(32,-30),(40,30)]:
            if start<=self.t<start+3:w=rate
        return [-.2,.1,.35-w],2
    def sleep(self,dt):self.t+=dt


wire=SimpleNamespace(STATUS=16,IDLE=0,DONE=4,ABORTED=5)
sim=Sim()
buffer=io.StringIO()
out=[]
with contextlib.redirect_stdout(io.StringIO()):
    d=acquire(sim,wire,lambda a,w:out.append(a),buffer,lambda:sim.t,sim.sleep)
assert d['sign_ok'] and max(map(abs,d['angle_error_deg']))<1
assert max(map(abs,d['return_deg']))<1 and abs(d['static_drift_10s_deg'])<.001
assert min(out)<-1.5 and max(out)>1.5 and d['hz']>45
assert abs(d['bias_dps'][2]-.35)<1e-6
assert d['issues']==[]
rows=list(csv.DictReader(io.StringIO(buffer.getvalue())))
assert axis_report(rows)[1]=='+Z'
for row in rows:
    row['gy_dps'],row['gz_dps']=str(-float(row['gz_dps'])),row['gy_dps']
assert axis_report(rows)[1]=='-Y'
for row in rows:row['gy_dps']='0'
assert axis_report(rows)[1] is None
z=Heading('+Z')
for i in range(2351):
    z.update(i*.02,[0,.35,-30 if 800<=i<950 else 0])
assert abs(z.result()['right_deg']+90)<.01
static=Heading()
for i in range(2351):
    static.update(.02*i,[0,.35,0])
assert len(static.result()['issues'])==2 and not static.result()['sign_ok']
for scenario in ['gap','moving','invalid']:
    h=Heading()
    try:
        for i in range(260):
            h.update(i*(.12 if scenario=='gap' else .02),
                     [0,6 if scenario=='moving' else (float('nan') if scenario=='invalid' else 0),0])
    except ValueError:pass
    else:raise AssertionError(scenario)
print('B3_HEADING_SIM_OK',d)
