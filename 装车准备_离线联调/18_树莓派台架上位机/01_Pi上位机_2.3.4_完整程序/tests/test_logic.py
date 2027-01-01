from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import tempfile
import json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from camera import Camera
from service import Hub, MockBoard, pulse, validated
import wire as w

class Tests(unittest.TestCase):
    def test_legacy_null_config(self):
        cfg=json.loads((ROOT/'config.example.json').read_text())
        cfg.pop('driver_verified')
        for e in cfg['encoder'].values():e['forward_ph_sign']=None
        for s in cfg['servo'].values():s.update(channel=None,mode=None)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'old.json'
            path.write_text(json.dumps(cfg))
            c=validated(path)
            self.assertFalse(c['driver_verified'])
            for e in c['encoder'].values():
                self.assertEqual(e['forward_ph_sign'],1)
                self.assertIsNone(e['forward_count_sign'])
            self.assertEqual(c['servo']['gate']['channel'],'pc6')
            self.assertEqual(c['servo']['gimbal']['channel'],'pc7')
            self.assertEqual(json.loads(path.read_text()),cfg)
    def test_pulse_interpolation_and_end(self):
        s=validated(ROOT/'config.example.json')['servo']
        for angle,us in [(120,1167),(180,1500),(185,1528),(210,1667)]:
            self.assertEqual(pulse(s['gate'],angle),us)
        for invalid in [0,119.99,210.01,360]:
            with self.assertRaises(w.Fault):pulse(s['gate'],invalid)
        self.assertEqual(pulse(s['gimbal'],0),1000)
        with self.assertRaises(w.Fault):pulse(s['gimbal'],-1)
        self.assertEqual(pulse(s['gimbal'],10),1056)
        self.assertEqual(pulse(s['gimbal'],90),1500)
        self.assertEqual(pulse(s['gimbal'],95),1528)
        with self.assertRaises(w.Fault):pulse(s['gimbal'],181)
    def bench(self):
        self.now=10.
        b=MockBoard(lambda:self.now)
        h=Hub(b,validated(ROOT/'config_demo.json'),True,True)
        h.mono=b.clock
        h.poll()
        return h,b
    def test_held_wheels_and_signs(self):
        h,b=self.bench()
        b.counter=[65530,3]
        for side,expected in [('left',1),('right',-1)]:
            for direction in ('positive','negative'):
                ticket=h.permit()['ticket']
                h.action(dict(ticket=ticket,kind='wheel',direction=direction,side=side,pwm=10))
                for i in range(48):
                    self.now+=.05
                    h.poll()
                    self.assertFalse(h.keep(dict(ticket=ticket))['done'])
                self.assertEqual(h.phase,w.RUNNING)
                h.stop()
                self.assertEqual(b.duty,(0,0))
                self.assertTrue(h.last['valid'])
                h.mark()
            self.assertEqual(h.trials[side]['sign'],expected)
        self.assertIn('l_delta,r_delta',h.csv_text(True))
    def test_low_signal_and_crossfeed_rejected(self):
        h,b=self.bench()
        for pwm in (4,10):
            h.action(dict(ticket=h.permit()['ticket'],kind='jog',side='left',direction='positive',pwm=pwm,ms=100))
            if pwm==10:b.counter[1]+=12
            self.now+=.12
            h.poll()
            self.assertIsNone(h.trials['left']['forward'])
            self.assertIsNone(h.trials['left']['sign'])
    def test_sw1_no_restart(self):
        h,b=self.bench()
        h.action(dict(ticket=h.permit()['ticket'],kind='drive',direction='forward',pwm=10))
        self.assertEqual(b.duty,(10,10))
        b.key=True;h.poll()
        self.assertFalse(h.last['valid'])
        self.assertEqual(b.duty,(0,0))
        with self.assertRaises(w.Fault):h.permit()
        b.key=False;h.poll()
        self.assertIsNone(h.active)
        self.assertEqual(b.duty,(0,0))
    def test_servo_centre_step_and_timeout(self):
        h,b=self.bench()
        def move(us,deg=None,center=False):
            ticket=h.permit()['ticket']
            h.action(dict(ticket=ticket,kind='servo',role='gate',ref_us=us,deg=deg,center=center))
            return ticket
        with self.assertRaises(w.Fault):move(0,361)
        h.stop()
        for us,deg,center in [(0,None,True),(1500,185,False)]:
            ticket=move(us,deg,center)
            for i in range(8):
                self.now+=.1
                h.poll()
                h.keep(dict(ticket=ticket))
            self.assertTrue(h.last['valid'])
        self.assertEqual(h.refs,[1528,0])
        self.assertEqual(h.servo_refs()['gate']['angle'],185)
        for us,deg in [(1500,185),(1528,-1)]:
            with self.assertRaises(w.Fault):move(us,deg)
            h.stop()
        move(1528,180)
        self.now+=.16;h.poll()
        self.assertFalse(h.last['valid'])
        self.assertEqual(b.refs,[1528,0])
    def test_reverse_pulse(self):
        self.assertEqual(pulse({'channel':'pc7','mode':'position','points_deg_us':[[0,1900],[20,1400]]},10),1650)
    def test_duplicate_mapping(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'config.json';c=validated(ROOT/'config_demo.json')
            c['servo']['gimbal']['channel']='pc6'
            p.write_text(json.dumps(c))
            with self.assertRaises(w.Fault):validated(p)
    def test_keepalive_without_start_never_moves(self):
        b=MockBoard();h=Hub(b,validated(ROOT/'config_demo.json'),True,True)
        h.poll()
        with self.assertRaises(w.Fault):h.keep({'ticket':'unknown'})
        with self.assertRaises(w.Fault):h.action({'ticket':'unknown','kind':'drive','direction':'forward','pwm':20})
        self.assertEqual(b.duty,(0,0))
    def test_stop_revokes_late_start(self):
        b=MockBoard();h=Hub(b,validated(ROOT/'config_demo.json'),True,True)
        h.poll();grant=h.permit()['ticket'];h.stop();b.key=True;h.poll()
        with self.assertRaises(w.Fault):h.action({'ticket':grant,'kind':'drive','direction':'forward','pwm':20})
        self.assertEqual(b.duty,(0,0))
    def test_readonly_ignores_control(self):
        b=MockBoard();h=Hub(b,validated(ROOT/'config.example.json'),False)
        h.poll()
        with self.assertRaises(w.Fault):h.permit()
        self.assertIsNone(h.state()['rpm'][0])
    def test_camera_no_device_default(self):
        c=Camera();data,age,label=c.sample()
        self.assertIsNone(data);self.assertIsNone(age)
        self.assertEqual(label,'未开启摄像头')
    def test_camera_reader_artificial_pixels_and_stale(self):
        class Buf:
            def tobytes(self):return b'artificial-jpeg'
        class Cap:
            def set(self,*args):return True
            def isOpened(self):return True
            def read(self):return True,SimpleNamespace(shape=(480,640,3))
            def release(self):pass
        cv=SimpleNamespace(VideoCapture=lambda *a:Cap(),VideoWriter_fourcc=lambda *a:0,
            imencode=lambda *a:(True,Buf()),CAP_V4L2=200,CAP_PROP_FOURCC=1,CAP_PROP_FRAME_WIDTH=2,
            CAP_PROP_FRAME_HEIGHT=3,CAP_PROP_BUFFERSIZE=4,IMWRITE_JPEG_QUALITY=5)
        with patch.dict(sys.modules,{'cv2':cv}):
            c=Camera('/dev/video123987');start=time.monotonic()
            while not c.sample()[0] and time.monotonic()-start<.5:time.sleep(.01)
            c.done.set()
            self.assertEqual(c.sample()[0],b'artificial-jpeg')
            with c.lock:c.at=time.monotonic()-1
            self.assertIsNone(c.sample()[0])
    def test_camera_and_ports_cannot_mix_demo(self):
        self.assertEqual(w.dec(w.enc(w.GYRO,2,0,65535,0,100)),(w.GYRO,2,0,65535,0,100))
        self.assertNotIn(b'\xaa',w.enc(w.DUAL,0xAA55,0x55aa,0,123,900))
        self.assertNotIn(b'\x55',w.enc(w.DUAL,0xAA55,0x55aa,0,123,900))
if __name__=='__main__':unittest.main()
