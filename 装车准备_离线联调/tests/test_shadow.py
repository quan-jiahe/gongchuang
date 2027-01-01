import unittest,json,random
from pathlib import Path
from fixtures import *
from strategy import Match,load_ok
from calibrate import problems,measurement,Odometry,FILE,wrap16
from loopback import exercise
from record_pi import handshake
from unittest.mock import Mock

class WireTests(unittest.TestCase):
    def test_existing_bytes(self):
        self.assertEqual(report(bytes.fromhex('AA 01 00 00 00 00 00 00 00 01 55'))[1],Report())
        for x in [-320,-1,0,1,320]:
            row=frame(1,x=x);self.assertEqual(report(bytes.fromhex(row['hex']))[1].x_error,x)
    def test_recover_noise(self):
        r=LegacyReader();b=bytes.fromhex(frame(0)['hex'])
        self.assertEqual(list(r.feed(b'noise'+b[:4])),[])
        self.assertEqual(len(list(r.feed(b[4:]+b'\xaa\xaa\x01'+b+b))),3)
        self.assertGreater(r.bad,0)
    def test_bad_mode_or_fields(self):
        for m,k,x,y in [(1,2,0,200),(2,4,0,200),(3,3,0,200),(1,1,321,60),(1,1,0,481),(1,0,0,20)]:
            with self.assertRaises(ValueError):report(encode_report(m,Report(k,x,y)))
    def test_ascii_crc_and_bitflip(self):
        raw=observe(frame(1,x=-72,load='G'))
        self.assertEqual(len(raw),48);self.assertNotIn(b'\xaa',raw)
        self.assertEqual(parse(raw)[4].x_error,-72)
        for j in range(len(raw)):
            x=bytearray(raw);x[j]^=1
            with self.assertRaises(ValueError):parse(bytes(x))
    def test_telemetry(self):
        p=packet(b'@',TELE.pack(2,5,65535,0,16,50,1))
        self.assertEqual(len(p),32);self.assertEqual(telemetry(p)['left'],65535)
        port=Mock();port.read_until.side_effect=[p,packet(b'@',TELE.pack(2,6,0,1,16,100,1))]
        handshake(port);port.write.assert_not_called()
    def test_legacy_48(self):
        rows=(ROOT/'inputs'/'validation_stills.jsonl').read_text(encoding='utf8').splitlines()
        self.assertEqual(len(rows),48)
        for row in rows:
            v=json.loads(row);raw=bytes.fromhex(v['hex']);m,r=report(raw)
            self.assertEqual(encode_report(m,r),raw)
    def test_garbage_memory(self):
        random.seed(33)
        r=LegacyReader()
        for _ in range(250):
            list(r.feed(random.randbytes(71)));self.assertLess(len(r.buf),11)
class StrategyTests(unittest.TestCase):
    def test_good_first(self):
        r=runner(scenario(trips=('G',)))
        self.assertTrue(all(a.first for a in r[:-1]));self.assertFalse(r[-1].first)
        self.assertEqual(r[-1].request,2);self.assertEqual(r[-1].estimate,5)
    def test_all_cases(self):
        for name,rows in cases():
            log=runner(rows)
            self.assertEqual(log[-1].estimate,40 if name.startswith('team') else 0,name)
            self.assertTrue(all(tuple(x.outputs)==(0,0,0) for x in log))
    def test_non_physical(self):
        rows=scenario();c=json.loads(FILE.read_text(encoding='utf8'))
        c['measured'].update(pixel_deadband=32,stop_y_px=390,lip_y_px=330)
        self.assertTrue(runner(rows,c)[-1].first)
        rows[0]['fixture']=False
        with self.assertRaises(ValueError):runner(rows)
    def test_load_rules(self):
        self.assertTrue(load_ok('G',True))
        for bad in ['B','O','GG','GB','GGG','?','']:self.assertFalse(load_ok(bad,True))
        for load in ['GB','O','BGG','B','BBB']:self.assertTrue(load_ok(load,False))
        for load in ['GO','BO','OO','GGGG','X']:self.assertFalse(load_ok(load,False))
    def test_evidence_gates(self):
        for k,bad in [('side',5),('team',2),('seq',0),('trip',8),('crossed',False),('released',False),
                      ('bounce',True),('stable',False),('on_fence',True),('occluded',True),('source','AI')]:
            rows=scenario(trips=('G',));rows[10]['proof'][k]=bad
            self.assertTrue(runner(rows)[-1].first,k)
    def test_identity(self):
        for field,value in [('id','different'),('kind','B'),('box',[1,1,2,float('nan')])]:
            rows=scenario(trips=('G',));rows[10]['proof']['items'][0][field]=value
            self.assertTrue(runner(rows)[-1].first)
    def test_identity_reuse(self):
        r=scenario(trips=('G','G'))
        r[18]['ids']=r[4]['ids']
        self.assertEqual(runner(r)[-1].estimate,5)
    def test_gaps_latched(self):
        m=Match(1,1)
        m.accept(frame(0));self.assertNotEqual(m.tick(159).phase,'LOCK')
        self.assertEqual(m.tick(160).why,'link_timeout');self.assertEqual(m.accept(frame(4)).why,'link_timeout')
    def test_frame_age(self):
        m=Match(1,1)
        m.accept(frame(0));x=frame(1);x.update(ms=150,capture_ms=1);m.accept(x)
        self.assertEqual(m.tick(201).why,'frame_expired')
    def test_repeat_seq(self):
        r=frame(1);r['seq']=0;self.assertEqual(runner([frame(0),r])[-1].why,'sequence_gap')
    def test_seq_wrap(self):
        a,b=frame(0),frame(1);a['seq']=65535;b['seq']=0
        self.assertNotEqual(runner([a,b])[-1].phase,'LOCK')
    def test_no_start(self):
        m=Match(1,1);self.assertEqual(m.accept(frame(2)).phase,'WAIT')
    def test_malformed(self):
        for bad in [None,42,{},dict(ms=-1),dict(ms=0,start=True,estop=False)]:
            self.assertEqual(Match(1,1).accept(bad).phase,'LOCK')
    def test_uncalibrated_forever(self):
        m=Match(1,1)
        for n in range(5):self.assertEqual(m.accept(frame(n)).intent,'HOLD')
    def test_departure_not_fifteen(self):
        m=Match(1,1,exit_limit=100)
        for n in range(3):d=m.accept(dict(frame(n),left_start=False))
        self.assertEqual(d.why,'exit_deadline')
    def test_avoid_contact(self):
        for k in ['edge','opponent','enemy_zone','contact']:
            r=scenario(trips=('G',));r[3][k]=True
            self.assertEqual(runner(r)[3].intent,'HOLD')
    def test_10s(self):
        m=Match(1,1)
        for n in range(201):d=m.accept(dict(frame(n),contact=True))
        self.assertEqual(d.why,'yield_contact')
        self.assertEqual(m.accept(dict(frame(201),contact=True)).why,'separation_required_timer_not_reset')
    def test_15s(self):
        m=Match(1,1)
        for n in range(301):d=m.accept(dict(frame(n),moving=False))
        self.assertEqual(d.why,'stationary_15s')
    def test_180s(self):
        m=Match(1,1)
        for n in range(3601):d=m.accept(frame(n))
        self.assertEqual(d.why,'time_180s')
    def test_approach_lock(self):
        m=Match(1,1,deadband=12,stop=380,lip=330,fixture=True)
        for n in range(103):d=m.accept(frame(n))
        self.assertEqual(d.why,'approach_timeout')
    def test_dynamic_images(self):
        for team in (1,2):
            for start in range(1,5):
                rows,d=exercise(team,start);self.assertEqual(d[-1].estimate,5)
                self.assertIn('GROUND_PUSH',[q.intent for q in d])
                self.assertTrue(all(q.outputs==(0,0,0) for q in d))
    def test_dynamic_unsafe(self):
        for fault in ('danger','half','hidden'):
            rows,d=exercise(2,3,fault)
            self.assertEqual(d[-1].phase,'LOCK');self.assertTrue(d[-1].first)
class Measurements(unittest.TestCase):
    def test_measure(self):
        x=measurement(1000,4,-4000,720,180)
        self.assertEqual(x['sign'],-1);self.assertEqual(x['counts_per_output_rev'],1000)
    def test_wrap(self):
        self.assertEqual(wrap16(65534,2),4);self.assertEqual(wrap16(2,65534),-4)
    def test_invalid(self):
        template=json.loads((ROOT/'reference'/'schema.json').read_text(encoding='utf8'))
        self.assertGreaterEqual(len(problems(template)),20)
        with self.assertRaises(ValueError):Odometry(template)
    def test_odom(self):
        cfg=dict(measured=dict(left_diameter_mm=80,right_diameter_mm=80,left_counts_per_output_rev=100,
            right_counts_per_output_rev=100,left_sign=1,right_sign=-1,effective_track_mm=220,encoder_max_count_per_s=1000))
        m=Odometry(cfg);m.step(0,65534,2);p=m.step(50,2,65534)
        self.assertAlmostEqual(p[0],10.053096,places=5);self.assertEqual(p[1:],(0.,0.))
        with self.assertRaises(ValueError):m.step(60,100,0)
        with self.assertRaises(ValueError):m.step(210,4,65532)
    def test_physical_bounds(self):
        c=json.loads((ROOT/'reference'/'schema.json').read_text(encoding='utf8'))
        c['measured'].update(full_mass_g=1501,start_width_mm=301)
        self.assertIn('full_mass_g',problems(c));self.assertIn('start_width_mm',problems(c))
