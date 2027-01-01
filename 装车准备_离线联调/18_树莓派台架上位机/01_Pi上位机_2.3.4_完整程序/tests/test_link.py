"""Deterministic link faults. No device, socket or real clock required."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import wire as w
from service import Hub, MockBoard, validated


class LinkTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.
        self.board = MockBoard(lambda: self.now)
        self.hub = Hub(self.board, validated(ROOT/'config_demo.json'), True, True)
        self.hub.mono = self.board.clock
        self.stats = self.hub.serial_stats
        self.calls = []
        self.drop = []
        exchange = self.board.exchange

        def lossy(op, *args):
            self.calls.append(op)
            reply = exchange(op, *args)  # command reached MCU, acknowledgement lost
            if self.drop and self.drop[0] == op:
                self.drop.pop(0)
                self.now += .095
                raise w.NoReply(op)
            return reply
        self.board.exchange = lossy

    def poll(self, dt=.05):
        self.now += dt
        self.hub.poll()
        return self.hub.state()

    def test_wrong_key_firmware_cannot_handshake(self):
        port=w.Serial(0)
        for ver,caps in [(0x0203,63),(0x0203,31),(0x0202,15),(0x0203,15),(0x0201,7),(0x0202,7),(0x0201,15)]:
            with patch.object(port,'frame',return_value=(0xb307,0,ver,caps)):
                with self.assertRaises(w.FirmwareMismatch):port.version()

    def test_no_flapping_on_intermittent_recovery(self):
        self.poll()
        self.drop=[w.STATUS]*2
        self.assertFalse(self.poll()['up'])
        for i in range(6):
            self.assertFalse(self.poll(2.)['up'])
            with self.assertRaises(w.Fault):self.hub.permit()
            self.drop=[w.STATUS]
            state=self.poll()
            self.assertFalse(state['up'])
            self.assertEqual(state['probe_in_ms'],round(120*2**min(i+1,4)))
        self.assertFalse(self.poll(2.)['up'])
        self.assertTrue(self.poll()['up'])
        self.assertEqual(self.stats['recovery'],1)

    def test_unconfirmed_driver_pinout_blocks_jog(self):
        self.hub.config['driver_verified']=False
        self.poll()
        ticket=self.hub.permit()['ticket']
        with self.assertRaisesRegex(w.Fault,'driver_verified'):
            self.hub.action(dict(ticket=ticket,kind='jog',direction='positive',side='left',pwm=8,ms=100))
        self.assertNotIn(w.DUAL,self.calls)

    def test_no_retry_on_initial_handshake(self):
        self.drop = [w.STATUS]
        self.assertFalse(self.poll()['up'])
        self.assertEqual(self.calls, [w.STATUS])
        self.assertTrue(self.poll(.2)['up'])

    def test_idle_retry_and_sample_midpoint(self):
        self.poll()
        self.drop = [w.STATUS]
        self.board.counter[0] += 29
        s = self.poll()
        self.assertTrue(s['up'])
        self.assertEqual(s['rate'][0], 200.)  # 29 in 145 ms
        self.assertEqual(self.stats['retry_ok'], 1)
        self.assertEqual(self.stats['recovery'], 0)
        self.assertEqual(self.calls, [w.STATUS,w.REFS,w.STATUS,w.STATUS])

    def test_two_losses_require_info_and_status(self):
        self.poll()
        self.drop = [w.STATUS]*2
        self.assertFalse(self.poll()['up'])
        self.assertEqual(self.stats['status_fail'], 1)
        with patch.object(self.board, 'version', side_effect=w.FirmwareMismatch('wrong')):
            self.assertEqual(self.poll(.2)['link_state'], 'mismatch')
        self.assertEqual(self.calls, [w.STATUS,w.REFS,w.STATUS,w.STATUS])
        self.assertEqual(self.poll(.7)['link_state'],'recovering')
        s = self.poll()
        self.assertTrue(s['up'])
        self.assertEqual(self.stats['recovery'], 1)
        self.assertEqual(s['rate'], [None, None])

    def test_grant_is_revoked_on_first_loss(self):
        self.poll()
        ticket = self.hub.permit()['ticket']
        self.drop = [w.STATUS]
        self.assertFalse(self.poll()['up'])
        self.assertEqual(self.calls[-2:], [w.STATUS,w.STOP])
        self.assertFalse(self.poll(.2)['up'])
        self.assertTrue(self.poll()['up'])
        with self.assertRaises(w.Fault):
            self.hub.action({'ticket':ticket, 'kind':'drive','direction':'forward','pwm':10})
        self.assertNotIn(w.DUAL, self.calls)

    def start_drive(self):
        self.poll()
        ticket = self.hub.permit()['ticket']
        self.hub.action({'ticket':ticket,'kind':'drive','direction':'forward','pwm':10})
        return ticket

    def test_active_status_never_retried(self):
        self.start_drive()
        self.drop = [w.STATUS]
        self.assertFalse(self.poll()['up'])
        self.assertEqual(self.calls[-2:], [w.STATUS,w.STOP])
        self.assertEqual(self.stats['status_retry'], 0)
        self.assertEqual(self.board.duty, (0,0))
        self.assertIsNone(self.poll(.2)['active'])

    def test_lost_action_ack_and_stop_ack(self):
        self.drop = [w.DUAL, w.STOP]
        with self.assertRaises(w.NoReply):
            self.start_drive()
        self.assertEqual(self.calls[-2:], [w.DUAL,w.STOP])
        self.assertEqual(self.calls.count(w.DUAL), 1)
        self.assertFalse(self.hub.online())
        self.assertIn('STOP 未确认', self.hub.state()['msg'])

    def test_lost_heartbeat(self):
        ticket = self.start_drive()
        self.drop = [w.KEEP]
        with self.assertRaises(w.NoReply):
            self.hub.keep({'ticket':ticket})
        self.assertEqual(self.calls[-2:], [w.KEEP,w.STOP])
        self.assertIsNone(self.hub.active)

    def test_pause_revokes_grant(self):
        self.poll()
        self.hub.permit()
        self.assertFalse(self.poll(.51)['up'])
        self.assertEqual(self.stats['sample_expired'], 1)
        self.assertIsNone(self.hub.grant)

    def test_clock_jump_separate_from_status_loss(self):
        self.poll()
        self.poll(.16)
        self.poll(.16)
        self.poll(.16)
        self.poll(.16)  # DIAG
        self.poll(.16)  # GYRO
        self.board.t0 = self.now + .15
        self.assertFalse(self.poll(.16)['up'])
        self.assertEqual(self.stats['clock_discontinuity'], 1)
        self.assertEqual(self.stats['status_fail'], 0)

    def test_stale_gyro_absent_in_csv(self):
        self.poll()
        self.assertIsNotNone(self.poll(.16)['gyro'])
        ticket=self.start_drive()
        for _ in range(4):
            state=self.poll(.10)
            self.hub.keep({'ticket':ticket})
        self.assertIsNone(state['gyro'])
        self.assertEqual(self.hub.rows[-1][12:15], [None]*3)

    def test_silence_corruption_and_late_reply(self):
        line = w.Serial(9)
        line.seq = 65534
        late = w.enc(w.STATUS|128,65535,0,0,123,456)
        fresh = w.enc(w.STATUS|128,1,0,0,321,654)
        writable = ([],[9],[])
        readable = ([9],[],[])
        timeout = ([],[],[])
        waits = [writable,timeout,writable,readable,timeout,writable,readable]
        chunks = [late[:-1]+b'!', late+fresh]
        with patch.object(w.select,'select',side_effect=waits), \
             patch.object(w.os,'write',return_value=w.N), \
             patch.object(w.os,'read',side_effect=chunks):
            for _ in range(2):
                with self.assertRaises(w.NoReply):
                    line.frame(w.STATUS)
            self.assertEqual(line.exchange(w.STATUS)[2:],(321,654))
        for k in ('silent_timeout','invalid_timeout','bad_frame','stale_seq'):
            self.assertEqual(line.stats[k],1)


if __name__ == '__main__':
    unittest.main()
