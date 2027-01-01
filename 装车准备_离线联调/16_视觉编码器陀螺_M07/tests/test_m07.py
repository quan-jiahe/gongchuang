"""Synthetic units only. Values below are deliberately unrelated to the vehicle."""
from pathlib import Path
from dataclasses import replace,asdict
from types import SimpleNamespace
from io import StringIO
import unittest,json,ast
from m07.contracts import *
from m07.sensors import record,from_frame
from m07.configuration import check,load,missing,TEMPLATE
from m07.servo import ServoChannel
from m07.perception_boundary import local_ground
from m07.fsm import Review
from m07.shadow import replay

def cfg():
    c=load()
    c["clock"]=dict(max_age_ms=12,max_skew_ms=6,max_gap_ms=110)
    c["encoders"]=dict(left_mm_per_count=1.,right_mm_per_count=2.,left_sign=1,right_sign=-1,max_counts_per_s=1000.)
    c["gyro"]=dict(z_sign=-1,z_bias_rad_s=.25,max_abs_rad_s=6.)
    for a in Axis:
        c[a.value]=dict(direction=1,safe_limits_deg=[1.,11.],pulse_us_at_limits=[2.,12.],settle_ms=25.,feedback_available=True,
                    tolerance_deg=.1,presets_deg=dict(zip(c[a.value]["presets_deg"],(3.,7.))))
    r=dict(valid_roi_px=[0,0,20,20],pixel_to_local_ground_h=[1,0,0,0,1,0,0,0,1])
    c["camera"]=dict(width=20,height=20,min_confidence=.6,stable_frames=3,max_drift_px=2.,
                     profiles=dict(observe=r,intake=dict(**r,pocket_roi_px=[7,10,13,19],sweep_roi_px=[3,4,17,19])))
    return c

green=Box(Kind.GREEN,.9,8,11,12,15)
def sample(k,targets=(green,),seen=True):
    t=k*50_000_000
    return Sample(t,Vision(t,20,20,targets,seen),Encoders(t,k,-k),Gyro(t,1.25),k==1)
def ready():
    r=Review(cfg());assert r.tick(sample(0)).stage=="IDLE"
    return r
def tick(r,f):
    result=r.tick(f,ServoObservation(Axis.CAMERA,Quality.MEASURED,7.,"intake",f.now_ns,0),
                  ServoObservation(Axis.GATE,Quality.MEASURED,3.,"open",f.now_ns,0))
    assert result.output==Output()
    return result

class Checks(unittest.TestCase):
    def test_blank(self):
        c=load();self.assertTrue(list(missing(c)));self.assertFalse(check(c))
        self.assertEqual(Review(c).tick(sample(0)).stage,"CALIBRATION_REQUIRED")
        for a in Axis:self.assertIsNone(ServoChannel(a,c).preview("open"))
    def test_packet(self):
        self.assertEqual(record(json.loads(json.dumps(asdict(sample(1))))),sample(1))
    def test_only_sensor_fields(self):
        for key in ("qpos","depth","identity","world_pose","contact","score"):
            d=asdict(sample(1));d["vision"][key]=9
            with self.assertRaises(ValueError):record(d)
    def test_stale(self):
        for field in ("encoders","vision","gyro"):
            r=ready();self.assertEqual(r.tick(replace(sample(1),**{field:None})).stage,"STOPPED")
            self.assertEqual(r.tick(sample(2)).stage,"STOPPED")
        self.assertEqual(ready().tick(sample(0)).stage,"STOPPED")
        self.assertEqual(ready().tick(replace(sample(1),now_ns=85_000_000)).stage,"STOPPED")
    def test_drift(self):
        q=sample(1);r=ready()
        self.assertEqual(r.tick(replace(q,gyro=Gyro(40_000_000,.1))).stage,"STOPPED")
        self.assertEqual(ready().tick(replace(q,encoders=Encoders(q.now_ns,8000,1))).stage,"STOPPED")
    def test_relative(self):
        x=tick(ready(),sample(1))
        self.assertEqual(x.travel,RelativeStep(1.,2.,-.05))
    def test_projection(self):
        p=cfg()["camera"]["profiles"]["intake"]
        self.assertEqual(local_ground(p,9,5),(9.,5.));self.assertIsNone(local_ground(p,-1,5))
        self.assertIsNone(local_ground(None,9,5))
    def test_motion_requires_feedback(self):
        r=ready();self.assertEqual(r.tick(sample(1)).stage,"VIEW_UNKNOWN")
        s=ServoChannel(Axis.CAMERA,cfg());cmd=s.preview("intake")
        self.assertEqual(s.observe(0).quality,Quality.UNKNOWN)
        s.note_history(cmd,0)
        self.assertEqual(s.observe(1).quality,Quality.MOVING)
        self.assertEqual(s.observe(50_000_000).quality,Quality.UNKNOWN)
        ok=s.observe(50_000_000,(50_000_000,7.))
        self.assertEqual(ok.quality,Quality.MEASURED)
        self.assertEqual(r.tick(sample(2),ok).stage,"STOPPED")
        self.assertEqual(ready().tick(sample(1),ok).stage,"GATE_UNKNOWN")
    def test_image_predates_settle(self):
        r=ready();old=sample(1);f=replace(old,vision=replace(old.vision,t_ns=old.now_ns-100))
        status=ServoObservation(Axis.CAMERA,Quality.MEASURED,7.,"intake",f.now_ns,f.now_ns)
        self.assertEqual(r.tick(f,status).stage,"RESAMPLE")
    def test_servo_channels(self):
        c=cfg();c["front_gate"]["feedback_available"]=False
        a=ServoChannel(Axis.CAMERA,c);b=ServoChannel(Axis.GATE,c)
        with self.assertRaises(ValueError):b.note_history(a.preview("intake"),0)
        b.note_history(b.preview("open"),0);status=b.observe(50_000_000)
        self.assertEqual(status.quality,Quality.TIMED);self.assertIsNone(status.measured_deg)
        self.assertEqual(a.observe(50_000_000).quality,Quality.UNKNOWN)
    def test_invalid_settings(self):
        c=cfg();c["front_gate"]["presets_deg"]["open"]=18
        with self.assertRaises(ValueError):check(c)
        c=cfg();c["gimbal_pitch"]["direction"]=-1
        with self.assertRaises(ValueError):check(c)
    def test_neighbour_and_occlusion(self):
        r=ready()
        self.assertEqual(tick(r,sample(1)).stage,"OBSERVE")
        self.assertEqual(tick(r,sample(2,seen=None)).stage,"OCCLUDED")
        self.assertEqual(tick(r,sample(3,(green,Box(Kind.BLACK,.3,13,8,16,11)))).stage,"NEIGHBOUR")
        self.assertEqual(tick(r,sample(4,())).stage,"SEARCH")
        self.assertEqual(tick(r,sample(5,(green,green))).stage,"AMBIGUOUS")
        self.assertEqual(tick(r,sample(6,(replace(green,kind=Kind.DANGER),))).stage,"HAZARD")
    def test_shadow_never_actuates(self):
        r=ready()
        for k in range(1,5):last=tick(r,sample(k))
        self.assertEqual(last.stage,"REVIEW_ONLY")
        self.assertEqual(tick(r,replace(sample(5),stop=True)).stage,"STOPPED")
    def test_fault_log(self):
        buf=StringIO();replay(['{"bad":3}'],buf,cfg())
        x=json.loads(buf.getvalue());self.assertEqual(x["stage"],"STOPPED")
        self.assertEqual(x["output"],asdict(Output()))
    def test_imports(self):
        allowed={"math","enum","dataclasses","typing","argparse","pathlib","json","collections","numpy"}
        for p in (TEMPLATE.parent/"m07").glob("*.py"):
            for n in ast.walk(ast.parse(p.read_text(encoding="utf8"))):
                if isinstance(n,ast.Import):self.assertTrue(all(a.name in allowed for a in n.names))
                if isinstance(n,ast.ImportFrom)and not n.level:self.assertIn(n.module,allowed)
    def test_detector(self):
        try:import numpy
        except ImportError:self.skipTest("多框图像适配测试需要 numpy")
        class Fake:
            def detect(self,arr):
                assert arr.shape==(20,20,3)
                return [SimpleNamespace(block=b.kind,confidence=b.confidence,x1=b.x1,y1=b.y1,x2=b.x2,y2=b.y2)
                        for b in (green,replace(green,kind=Kind.BLACK))]
        v=from_frame(Exposure(0,20,20,bytes(1200)),Fake())
        self.assertIsNone(v.fork_visible);self.assertEqual([b.kind for b in v.boxes],[Kind.GREEN,Kind.BLACK])
