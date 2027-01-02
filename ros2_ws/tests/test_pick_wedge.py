"""V5 pickup regression tests with recorded box geometry and simulated IMU readings."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pick_camera import Observer
from b3_robot.pick_trial import Trial, DEFAULTS
from b3_robot.race import STOP


def box(x1, y1, x2, y2, kind='green', confidence=.85):
    return dict(kind=kind, xyxy=[x1, y1, x2, y2], confidence=confidence)


FLOOR = np.full((480, 640, 3), 180, dtype=np.uint8)
PAIR = [box(200, 130, 287, 220), box(287, 130, 374, 220)]
CLEAR = [box(106, 177, 215, 278), box(433, 195, 565, 292)]
OPEN = ('servo', 'gate', 210)
CLOSE = ('servo', 'gate', 120)


class Wedge(unittest.TestCase):
    def setUp(self):
        self.q = Trial(0, 0, DEFAULTS)
        self.q._enter('POSE_WEDGE', 0)
        self.q._enter('WEDGE', 0)
        self.obs = Observer()

    def feed(self, t, boxes, stamp=None):
        f = self.obs.observe('WEDGE', FLOOR, boxes, t if stamp is None else stamp, t)
        return self.q.step(t, 0, f, {}, lambda *_: False)

    def test_gate_false_alarm_needs_dark_continuous_arm(self):
        image = FLOOR.copy()
        for x in range(300, 500):
            y = round(246 + .235*(x-287))
            image[y-19:y+19, x] = 30
        weak = box(385, 260, 405, 280, 'danger', .45)
        f = self.obs.observe('WEDGE', image, PAIR+[weak], .1, .1)
        self.assertEqual(f['gate_artifacts'], 1)
        self.assertEqual(f['layout'], 'V')
        cyan = image.copy()
        cyan[260:280, 385:405] = (90, 80, 15)
        for mode, im, b in [('NEAR', image, weak), ('WEDGE', FLOOR, weak),
                            ('WEDGE', image, dict(weak, confidence=.9)), ('WEDGE', cyan, weak)]:
            self.assertEqual(self.obs.observe(mode, im, [b], .15, .15)['veto'], 'OBSTACLE_danger')

    def test_blocked_offset_pair_pushes_when_fork_has_no_clear_plan(self):
        pair = [box(244, 83, 302, 147), box(291, 122, 363, 207)]
        self.assertEqual(self.feed(.1, pair), ('drive', 28, 28))
        self.assertEqual(self.q.note, 'V_WEDGE_PUSH')

    def test_blue_block_and_high_confidence_danger_keep_veto(self):
        import cv2
        outline = np.array([[144,126], [133,166], [152,186], [188,161]])
        for color, confidence in [((190,150,55), .55), ((43,35,35), .92)]:
            image = FLOOR.copy()
            cv2.fillConvexPoly(image, outline, color)
            d = box(131, 126, 190, 187, 'danger', confidence)
            f = self.obs.observe('WEDGE', image, PAIR+[d], .10, .10)
            self.assertEqual(f['reason'], 'WEDGE_DANGER')
            self.assertNotIn('verified_black', f)

    def test_green_overflow_clears_once_then_inspects_with_flat_gate(self):
        self.q._enter('TAKE', 0.)
        boxes = [box(180, 336, 290, 460), box(291, 336, 401, 460)]
        f = self.obs.observe('NEAR', FLOOR, boxes, .1, .1)
        self.assertTrue(f['green_overflow'])
        self.assertEqual(self.q.step(.1, 0, f, {}, None), ('drive', -26, -26))
        self.assertEqual(self.q.step(.63, 0, {}, {}, None), ('servos', 120, 0))
        self.q.step(1.6, 0, {}, {}, lambda *_: True)
        self.assertEqual(self.feed(1.7, PAIR), ('drive', 28, 28))

    def test_181154_false_gap_frame_814_then_resume(self):
        # 73 px gap after a weak green is dropped, but the orange still crowds the target.
        frame814 = [box(337, 116, 423, 234, 'orange'), box(218, 135, 299, 227),
                    box(45, 132, 145, 230), box(104, 149, 195, 253, confidence=.28)]
        self.assertEqual(self.feed(.1, frame814)[0], 'drive')
        self.assertEqual(self.q.note, 'V_ALIGN')
        self.assertEqual(self.q.split.clear_hits, 0)
        self.assertEqual(self.feed(.14, PAIR)[0], 'drive')
        self.assertEqual(self.q.note, 'V_WEDGE_PUSH')

    def test_apart_flag_alone_never_opens(self):
        for t in (.10, .14, .18, .22):
            f = dict(mode='WEDGE', stamp=t, layout='APART', gap_px=73)
            self.assertEqual(self.q.step(t, 0, f, {}, None), STOP)
        self.assertEqual(self.q.state, 'WEDGE')

    def test_partial_split_stays_flat_and_pushes_again(self):
        # Two 90 px blocks with a 60 px gap still intrude into the projected forks.
        boxes = [box(167, 130, 257, 230), box(317, 130, 407, 230)]
        self.assertEqual(self.feed(.10, boxes)[0], 'drive')
        self.assertEqual(self.q.note, 'V_WEDGE_PUSH')

    def test_clear_lane_wins_over_distant_pair_and_survives_handover(self):
        for i in range(3):
            cmd = self.feed(.1 + i*.04, CLEAR + [box(620, 243, 640, 314)])
            self.assertEqual(cmd, OPEN if i == 2 else STOP)
        self.assertEqual(self.q.state, 'V_OPEN')
        self.assertGreater(self.q.wedge_cooldown_until, 3)
        self.q.step(.99, 0, {}, {}, lambda *_: True)
        f = self.obs.observe('NEAR', FLOOR, CLEAR, 1.1, 1.1)
        self.assertEqual(f['reason'], 'CORRIDOR_STRAIGHT')
        self.assertAlmostEqual(f['cx'], 160.5)
        self.assertEqual(self.q.step(1.1, 0, f, {}, None)[0], 'drive')
        self.assertEqual(self.q.state, 'TAKE')

    def test_unique_frames_same_target_only(self):
        self.feed(.1, CLEAR)
        self.feed(.12, CLEAR, stamp=.1)
        self.assertEqual(self.q.split.clear_hits, 1)
        other = [box(345, 155, 411, 245)]
        self.assertEqual(self.feed(.14, other), STOP)
        self.assertEqual(self.feed(.18, other), STOP)
        self.assertEqual(self.feed(.22, []), STOP)
        self.assertEqual(self.feed(.26, other), STOP)
        self.assertEqual(self.feed(.30, other), STOP)
        self.assertEqual(self.feed(.34, other), OPEN)

    def test_stale_breaks_streak(self):
        self.feed(.10, CLEAR)
        self.feed(.14, CLEAR)
        self.feed(.50, CLEAR, stamp=.14)
        self.assertEqual(self.feed(.65, CLEAR), STOP)
        self.assertEqual(self.q.split.clear_hits, 1)

    def test_no_clear_lane_with_intervening_block(self):
        for t in (.1, .14, .18):
            self.assertEqual(self.feed(t, [box(280, 100, 326, 150),
                                           box(265, 235, 345, 320, 'orange')]), STOP)
        self.assertEqual(self.q.split.clear_hits, 0)

    def test_third_push_and_back_do_not_force_open(self):
        self.q.split.steps = 3
        self.q.split.phase = 'V_BACK'
        self.q.until = .25
        self.feed(.20, CLEAR)
        self.assertEqual(self.feed(.25, CLEAR), STOP)
        self.assertEqual(self.feed(.28, CLEAR), STOP)
        self.assertEqual(self.feed(.36, PAIR)[0], 'drive')
        self.assertEqual(self.q.split.steps, 4)
        self.assertEqual(self.q.state, 'WEDGE')

    def test_limit_still_checks_for_direct_green(self):
        self.q.split.steps = DEFAULTS['split_steps']
        for t in (.1, .14, .18):
            cmd = self.feed(t, CLEAR)
        self.assertEqual(cmd, OPEN)

    def test_no_forced_open_on_limit_or_missing_seam_or_danger(self):
        self.q.split.steps = DEFAULTS['split_steps']
        self.assertEqual(self.feed(.1, PAIR), ('servos', 120, 50))
        self.q.step(.9, 0, {}, {}, lambda *_: True)
        far = dict(mode='FAR', stamp=1., cx=305, dx=0, bottom=280)
        self.assertEqual(self.q.step(1., 0, far, {}, None), STOP)
        self.assertEqual(self.q.state, 'FIND')
        self.q._enter('WEDGE', 1.5)
        self.feed(1.6, [])
        self.assertEqual(self.feed(2.2, []), ('servos', 120, 50))
        self.q._enter('WEDGE', 2.5)
        self.feed(2.6, CLEAR + [box(220, 180, 300, 255, 'danger')])
        self.assertEqual(self.q.state, 'BACK')
        self.assertEqual(self.q.back_next, 'POSE_FAR')


class ClosePile(unittest.TestCase):
    """185406: four adjacent cubes, only a partial or missing YOLO result."""
    def setUp(self):
        self.q = Trial(0, 0, DEFAULTS)
        self.obs = Observer()

    def pile(self, y, seam=287, height=164):
        image = FLOOR.copy()
        image[y:y+height, seam-96:seam+96] = (35, 150, 40)
        # Upper faces have a narrow slit. The lower half is one connected blob.
        image[y:y+height//2, seam-3:seam+3] = 15
        return image

    def step(self, t, image, boxes=(), done=False):
        f = self.obs.observe(self.q.mode, image, boxes, t, t)
        return self.q.step(t, 0, f, {}, lambda *_: done)

    def test_close_far_pair_never_uses_near_height_limit(self):
        for i, bottom in enumerate((374, 402, 440)):
            self.q._enter('FIND', i)
            pair = [box(211, 270, 303, bottom), box(308, 271, 400, bottom)]
            self.assertEqual(self.step(i+.1, FLOOR, pair), ('drive', 28, 28))
            self.assertEqual(self.q.mode, 'FAR')

    def test_start_closed_and_push_after_new_view(self):
        self.q._enter('FIND', 0)
        far = self.pile(252, 292, 170)
        self.assertEqual(self.step(.10, far), STOP)
        self.assertEqual(self.step(.14, far), ('drive', 28, 28))
        self.assertEqual(self.q.mode, 'FAR')
        self.q._enter('POSE_WEDGE', .23)
        self.assertEqual(self.step(.84, FLOOR, done=True), STOP)
        # Only the top of the pile is visible with the gate flat.
        near = self.pile(158, height=86)
        self.assertEqual(self.step(.94, near), STOP)
        self.assertEqual(self.step(.98, near)[0], 'drive')
        self.assertEqual(self.q.note, 'V_WEDGE_PUSH')

    def test_one_green_box_cannot_hide_pile(self):
        self.q._enter('FIND', 0)
        far = self.pile(254, 312)
        partial = [box(262, 255, 342, 339, confidence=.46)]
        self.step(.1, far, partial)
        self.assertEqual(self.step(.14, far, partial), ('drive', 28, 28))
        self.assertEqual(self.q.mode, 'FAR')

    def test_open_gate_blindspot_returns_to_wedge_without_lifting_camera(self):
        self.q._enter('TAKE', 0)
        near = self.pile(150, 372)
        for i in range(5):
            self.step(.1+i*.04, near, [box(278, 164, 370, 310, confidence=.21)])
        self.assertEqual(self.q.state, 'POSE_WEDGE')
        self.assertFalse(self.q.take_moved)
        self.assertEqual(self.q.pulses, 0)

    def test_stale_or_moving_seam_cannot_launch_push(self):
        self.q._enter('WEDGE', 0)
        for t, x in ((.1, 287), (.1, 287), (.4, 287), (.44, 360)):
            self.assertEqual(self.step(t, self.pile(154, x)), STOP)
        self.assertIsNone(self.q.split.phase)

    def test_empty_inspection_does_not_reopen_on_same_far_detection(self):
        self.q._enter('TAKE', 0)
        self.step(.1, FLOOR)
        self.assertEqual(self.step(.85, FLOOR), ('servos', 120, 50))
        self.step(1.8, FLOOR, done=True)
        self.assertEqual(self.step(1.95, FLOOR, [box(272, 245, 342, 336)]), STOP)
        self.assertEqual(self.q.state, 'FIND')

    def test_no_split_on_big_single_or_horizontal_edge(self):
        image = FLOOR.copy()
        image[148:314, 195:396] = (35, 150, 40)
        image[220:314, 195:396] = (20, 78, 25)
        single = [box(195, 148, 396, 314)]
        for t in (.1, .14, .18):
            f = self.obs.observe('NEAR', image, single, t, t)
            self.assertEqual(f['reason'], 'CORRIDOR_STRAIGHT')

    def test_danger_veto_has_priority(self):
        for mode in ('FAR', 'NEAR', 'WEDGE'):
            for t in (.1, .14):
                f = self.obs.observe(mode, self.pile(150), [box(252, 214, 311, 290, 'danger')], t, t)
                self.assertEqual(f['veto'], 'OBSTACLE_danger')

    def test_faint_seam_inside_one_box_at_multiple_scales(self):
        for w in (84, 108, 126, 186):
            obs = Observer()
            x, h = 287-w//2, round(.74*w)
            image = FLOOR.copy()
            image[125:125+h, x:x+w] = (40, 155, 45)
            image[126:125+h//4, 286:288] = (40, 128, 45)
            for t in (.1, .14, .18):
                f = obs.observe('WEDGE', image, [box(x, 125, x+w, 125+h)], t, t)
                self.assertNotIn('direct_x', f)
            self.assertEqual(f['pile_source'], 'SEAM')
            self.assertLess(abs(f['dx']), 4)

    def test_merged_box_in_pocket_cannot_pass_check(self):
        image = self.pile(330, 300, 120)
        for mode in ('NEAR', 'WEDGE', 'CHECK'):
            f = self.obs.observe(mode, image, [box(204, 330, 396, 450)], .1, .1)
            self.assertFalse(f.get('inside') or f.get('ready'))
            self.assertEqual(f['reason'], 'MERGED_GREEN')

    def test_no_seam_far_to_near_centroid_push(self):
        self.q._enter('FIND', 0)
        far = FLOOR.copy()
        far[205:285, 251:359] = (35, 150, 40)
        merged = [box(253, 206, 357, 282)]
        self.assertEqual(self.step(.1, far, merged), STOP)
        self.assertEqual(self.step(.14, far, merged), ('drive', 28, 28))
        self.assertEqual(self.q.mode, 'FAR')
        self.q._enter('POSE_WEDGE', .23)
        self.step(.9, FLOOR, done=True)
        near = FLOOR.copy()
        near[112:205, 225:351] = (35, 150, 40)
        for t in (1., 1.04):
            f = self.obs.observe('WEDGE', near, [box(226, 115, 350, 201)], t, t)
            self.assertNotIn('direct_x', f)
            cmd = self.q.step(t, 0, f, {}, None)
        self.assertEqual(f['pile_source'], 'AREA')
        self.assertAlmostEqual(f['cx'], 287.5)
        self.assertEqual(cmd[0], 'drive')
        self.assertEqual(self.q.note, 'V_WEDGE_PUSH')
        self.assertGreater(cmd[1], 0)
        self.assertEqual(cmd[1], cmd[2])

    def test_no_seam_off_axis_align_first_and_danger_cancels(self):
        image = FLOOR.copy()
        image[112:205, 300:426] = (35, 150, 40)
        self.q._enter('TAKE', 0)
        self.step(.1, image)
        self.assertEqual(self.step(.24, image), ('servos', 120, 0))
        self.step(1., FLOOR, done=True)
        self.step(1.1, image)
        cmd = self.step(1.14, image)
        self.assertEqual(self.q.note, 'V_ALIGN')
        self.assertEqual(cmd[1], -cmd[2])
        self.step(1.18, image, [box(228, 175, 310, 240, 'danger')])
        self.assertEqual(self.q.note, 'WEDGE_DANGER')

    def test_separate_green_regions_are_not_combined_for_area(self):
        from pick_camera import _pile_center
        mask = np.full((90, 128), 255, np.uint8)
        mask[:, 63:65] = 0
        self.assertIsNone(_pile_center(mask, 220, 110, False))

    def test_same_area_at_larger_depth_row_is_not_a_pile(self):
        image = FLOOR.copy()
        image[227:320, 225:351] = (35, 150, 40)
        f = self.obs.observe('WEDGE', image, [box(225, 227, 351, 320)], .1, .1)
        self.assertIn('direct_x', f)
        self.assertNotIn('pile_source', f)

    def test_two_empty_views_force_bounded_turn_before_next_pose(self):
        self.q._enter('TAKE', 0)
        self.step(.10, FLOOR)
        self.step(.9, FLOOR)
        self.step(1.9, FLOOR, done=True)
        target = [box(268, 210, 343, 301)]
        for t in (2., 2.04):
            self.assertEqual(self.step(t, FLOOR, target), STOP)
        self.assertEqual(self.step(2.08, FLOOR, target), ('servos', 210, 0))
        self.step(2.8, FLOOR, done=True)
        for i in range(19):
            self.step(2.91 + i*.04, FLOOR)
        self.assertEqual(self.q.state, 'POSE_FAR')
        self.step(4.6, FLOOR, done=True)
        cmd = self.step(4.7, FLOOR, target)
        self.assertEqual(self.q.note, 'CHANGE_VIEW')
        self.assertEqual(cmd[0], 'drive')
        self.assertEqual(cmd[1], -cmd[2])
        self.assertEqual(self.step(4.88, FLOOR, target), STOP)
        self.assertEqual(self.q.state, 'FIND')

    def test_view_turn_stops_on_yaw_or_veto(self):
        for yaw, veto in [(8.1, None), (0., 'OBSTACLE_danger')]:
            q = Trial(0, 0, DEFAULTS)
            q._enter('FIND', 0)
            q.view_misses = 2
            q.step(.1, 0, dict(mode='FAR', stamp=.1), {}, None)
            self.assertEqual(q.note, 'CHANGE_VIEW')
            self.assertEqual(q.step(.14, yaw, dict(mode='FAR', stamp=.14, veto=veto), {}, None), STOP)


class SearchAndRecovery(unittest.TestCase):
    def test_far_requires_three_fresh_clear_frames_after_blocker(self):
        q = Trial(0., 0., DEFAULTS)
        q._enter('FIND', 0.)
        obs = Observer()
        def feed(t, extra=()):
            f = obs.observe('FAR', FLOOR, [box(270,230,340,306), *extra], t, t)
            return q.step(t, 0, f, {}, None)
        for t in (.1, .1, .14):
            self.assertEqual(feed(t), STOP)
        self.assertEqual(q.split.clear_hits, 2)
        self.assertEqual(feed(.18, [box(256,277,328,359,'danger')]), STOP)
        self.assertEqual(q.split.clear_hits, 0)
        for t in (.22, .26):
            self.assertEqual(feed(t), STOP)
        self.assertEqual(feed(.30), ('servos',210,0))

    def test_far_push_back_and_relook_stay_at_fifty(self):
        q = Trial(0., 0., DEFAULTS)
        q._enter('FIND', 0.)
        for t in (.1, .15, .25, .35, .45, .55, .65, .85, 1., 1.3):
            f = dict(stamp=t, mode='FAR', layout='V', cx=305, dx=0, bottom=380)
            cmd = q.step(t, 0, f, {}, None)
            self.assertIn(cmd[0], ('stop','drive'))
            self.assertEqual(q.mode, 'FAR')
            if q.note == 'V_SETTLE':
                break
        self.assertEqual(q.note, 'V_SETTLE')
        self.assertEqual(q.split.steps, 1)

    def test_right_and_left_jam_back_reacquire_then_sweep_out(self):
        for side, sign in [('right',1), ('left',-1)]:
            q = Trial(0.,0.,DEFAULTS)
            q.level = [0,0,1]
            q._enter('TAKE', 0.)
            def feed(t, y, **kw):
                wing = [470,110,610,y] if sign > 0 else [0,110,140,y]
                f = dict(stamp=t, mode='NEAR', **{'wing_'+side:wing}, **kw)
                return q.step(t,0,f,{},None)
            feed(.1, 305, pocket='SINGLE')
            q._enter('POSE_FAR', .15)
            imu = dict(accel_stamp=.31, accel_xyz=[.11,0,1])
            self.assertEqual(q.step(.31,0,{},imu,lambda *_:False), OPEN)
            self.assertEqual(q.step(.96,0,{},{},lambda *_:True), ('drive',-26,-26))
            self.assertEqual(q.step(1.51,0,{},{},None), ('servos',210,0))
            q.step(2.12,0,{},{},lambda *_:True)
            self.assertEqual(q.state,'PEEL')
            self.assertEqual(feed(2.2, 214), STOP)
            self.assertEqual(feed(2.2, 214), STOP)
            self.assertGreater(min(feed(2.24, 227)[1:]), 0)
            self.assertEqual(feed(2.28, 280), ('drive',28*sign,-28*sign))
            self.assertEqual(q.note, 'PEEL_OUT_'+side.upper())
            self.assertEqual(q.step(2.33,19,dict(stamp=2.33,mode='NEAR'),{},None), STOP)
            self.assertEqual(q.state,'TAKE')
            self.assertIsNone(q.peel_side)

    def test_peel_requires_current_side_and_no_danger(self):
        for extra in [dict(wing_left=[20,160,110,310]),
                      dict(wing_right=[450,160,602,310],wing_danger=True)]:
            q = Trial(0.,0.,DEFAULTS)
            q.peel_side='right'
            q._enter('PEEL',0.)
            for t in (.1,.15,.4):
                self.assertEqual(q.step(t,0,dict(stamp=t, mode='NEAR',**extra),{},None),STOP)
                if q.state == 'TAKE':
                    break
            self.assertEqual(q.state, 'TAKE')

    def test_empty_center_still_counts_right_wing_at_camera_rate(self):
        q = Trial(0.,0.,DEFAULTS)
        q._enter('TAKE',0.)
        for i in range(8):
            t = .1+.033*i
            f = dict(stamp=t, mode='NEAR', pocket='EMPTY', reason='NEAR_NO_GREEN',
                     wing_right=[428,195,620,360])
            cmd = q.step(t,0,f,{},None)
            if cmd != STOP:
                break
        self.assertEqual(q.note,'PEEL_OUT_RIGHT')
        self.assertEqual(cmd,('drive',28,-28))

    def test_dark_or_white_gate_and_black_trailer_without_boxes(self):
        for mode, state in [('CHECK','CHECK'), ('NEAR','TAKE')]:
            for color in (22,245):
                image = FLOOR.copy()
                if mode == 'CHECK':
                    for x in range(640):
                        y = round(275 + abs(x-287)*.235)
                        image[y-40:y,x] = color
                image[315:,235:410] = (35,150,40)
                obs = Observer()
                self.assertNotIn('black_contact',obs.observe(mode,image,[],.05,.05))
                for y in range(258,315):
                    image[y,330-(y-258)//2:333+y-258] = 24
                q = Trial(0.,0.,DEFAULTS)
                q._enter(state,0.)
                for t in (.10,.10,.14):
                    f = obs.observe(mode,image,[],t,t)
                    self.assertIn('black_contact',f)
                    self.assertFalse(f['inside'])
                    cmd = q.step(t,0,f,{},None)
                    if t == .10:
                        self.assertEqual(cmd, STOP)
                self.assertEqual(cmd, OPEN if state=='CHECK' else ('drive',-26,-26))
                self.assertEqual(q.note, 'BLACK_RELEASE')
                self.assertIsNone(q.result)


class DepthFork(unittest.TestCase):
    def setUp(self):
        self.obs = Observer()
        self.q = Trial(0, 0, DEFAULTS)
        self.q._enter('WEDGE', 0)
        self.pair = FLOOR.copy()
        self.pair[119:229, 291:374] = (35, 150, 40)
        self.green = box(296, 122, 373, 220)
        self.boxes = [self.green, box(76, 129, 229, 222, 'orange')]

    def observe(self, t, boxes=None, image=None, mode='WEDGE'):
        return self.obs.observe(mode, self.pair if image is None else image,
                                self.boxes if boxes is None else boxes, t, t)

    def test_confirm_before_open_even_at_wedge_limit(self):
        self.q.split.steps = DEFAULTS['split_steps']
        for t in (.1, .1, .14, .18):
            f = self.observe(t)
            self.assertEqual((f['depth_source'], f['fork']), ('HSV', 'left'))
            self.assertNotIn('direct_x', f)
            self.assertEqual(self.q.step(t, 0, f, {}, None), OPEN if t == .18 else STOP)
        self.assertEqual(self.q.note, 'V_FORK_OPEN')
        self.assertEqual(self.q.split.steps, 0)

    def test_distinct_aim_and_direct_votes(self):
        for t in (.1, .14):
            self.q.step(t, 0, self.observe(t), {}, None)
        clear = self.observe(.18, [self.green], FLOOR)
        self.assertEqual(self.q.step(.18, 0, clear, {}, None), STOP)
        self.assertEqual(self.q.step(.22, 0, self.observe(.22), {}, None), STOP)
        self.assertEqual(self.q.split.clear_hits, 1)

    def test_pair_without_merge_and_free_side(self):
        pair = [box(260, 211, 340, 295), box(262, 153, 334, 215)]
        for obstacle, side in [(box(90,190,210,245,'orange'), 'left'),
                               (box(390,190,504,245,'orange'), 'right')]:
            f = self.observe(.1, pair+[obstacle], FLOOR)
            self.assertEqual((f['depth_source'], f['fork'], f['bottom']), ('PAIR', side, 295))

    def test_single_and_blocked_approach(self):
        single = FLOOR.copy()
        single[125:216, 239:327] = (35,150,40)
        f = self.observe(.1, [box(241,130,326,211)], single)
        self.assertIn('direct_x', f)
        for obstacle in [box(284,228,377,299,'orange'), box(270,150,331,229,'danger')]:
            f = self.observe(.14, [self.green, obstacle])
            self.assertNotEqual(f.get('layout'), 'FORK')
            self.assertNotIn('direct_x', f)

    def test_sweep_while_approaching_then_fresh_recheck(self):
        self.q._enter('TAKE', 0)
        self.q.step(.10, 0, self.observe(.10, mode='NEAR'), {}, None)
        self.assertTrue(self.q.tracking)
        for t, y in ((.14, 240), (.18, 260), (.22, 275)):
            f = dict(mode='NEAR', stamp=t, layout='FORK', fork='left', cx=330,
                     dx=25, bottom=y, reason='STAGGER_FORK', depth_source='HSV')
            cmd = self.q.step(t, 0, f, {}, None)
        self.assertEqual(cmd, ('drive', 28, -28))
        self.assertEqual(self.q.note, 'STAGGER_LEFT')
        single = dict(mode='NEAR', pocket='SINGLE', ready=True, reason='HSV_IN_ZONE_A')
        for t, expected in ((.52, cmd), (.62, ('drive', -25, -25)), (.86, STOP), (.90, STOP)):
            self.assertEqual(self.q.step(t, 0, dict(single, stamp=t), {}, None), expected)
            self.assertEqual(self.q.state, 'TAKE')
        self.q.step(1., 0, dict(single, stamp=1.), {}, None)
        self.assertEqual(self.q.state, 'ARM')

    def test_green_on_gate_wing_prevents_arm_when_detector_drops_out(self):
        for x, side in [(103, 'left'), (425, 'right')]:
            im = FLOOR.copy()
            im[350:469, 220:380] = (35,150,40)
            im[257:329, x:x+78] = (35,150,40)
            f = self.observe(.2, [], im, 'NEAR')
            self.assertEqual((f['reason'], f['fork']), ('BAR_CLEAR', side))
            self.assertFalse(f['ready'])

    def test_cv_only_recovers_long_pair_on_both_sides(self):
        for x, side in [(120, 'left'), (426, 'right')]:
            im = self.pair.copy()
            im[128:221, x:x+120] = (0, 90, 210)
            for mode in ('WEDGE', 'NEAR'):
                f = self.observe(.1, [], im, mode)
                self.assertEqual(f['cv_green'], [(291,119,374,229)])
                self.assertEqual((f['reason'], f['fork']), ('STAGGER_FORK', side))
                self.assertNotIn('direct_x', f)

    def test_cv_only_single_approach_and_in_pocket(self):
        im = FLOOR.copy()
        im[125:216, 239:327] = (35,150,40)
        self.assertEqual(self.observe(.1, [], im, 'NEAR')['reason'], 'CORRIDOR_STRAIGHT')
        im = FLOOR.copy()
        im[260:476, 329:517] = (35,150,40)
        for t in (.2, .26, .32):
            f = self.observe(t, [], im, 'NEAR')
        self.assertTrue(f['ready'])


class Arm(unittest.TestCase):
    def setUp(self):
        self.q = Trial(0, 0, DEFAULTS)
        self.q._enter('TAKE', 0)
        self.sample(.1)

    def sample(self, t, gyro=0., tilt=0., accel=True):
        f = dict(stamp=t, mode='NEAR', pocket='SINGLE', ready=True)
        imu = dict(gyro_stamp=t, gyro_xyz=[0., gyro, 0.])
        if accel:
            a = math.radians(tilt)
            imu.update(accel_stamp=t, accel_xyz=[math.sin(a), 0., math.cos(a)])
        return self.q.step(t, 0, f, imu, lambda *_: False)

    def test_braking_shock_expires_but_tilt_still_aborts(self):
        self.sample(.13, gyro=15., tilt=7.)
        for i in range(1, 6):
            cmd = self.sample(.13 + i * .03)
        self.assertEqual(cmd, CLOSE)
        self.assertEqual(self.sample(.31, tilt=6.), OPEN)
        self.assertEqual(self.q.state, 'RESET_OPEN')

    def test_visible_entering_cube_overrides_hsv_before_closing(self):
        for i in range(1, 5):
            self.sample(.1 + .03*i)
        f = dict(stamp=.25, mode='NEAR', pocket='ENTERING', green_px=11500, dx=117, bottom=413)
        imu = dict(gyro_stamp=.25, gyro_xyz=[0.,0.,0.], accel_stamp=.25, accel_xyz=[0.,0.,1.])
        self.assertEqual(self.q.step(.25, 0, f, imu, None), STOP)
        self.assertEqual(self.q.state, 'TAKE')
        self.assertEqual(self.q.note, 'REARM')

    def test_pose_brake_impulse_does_not_mask_actual_lift(self):
        for gyro in (False, True):
            q = Trial(0., 0, DEFAULTS)
            q.level = [0.,0.,1.]
            q.last_motion = .10
            q._enter('POSE_WEDGE', .13)
            def feed(t, rate=0., ax=.21):
                imu = dict(accel_stamp=t, accel_xyz=[ax,0.,1.], gyro_stamp=t, gyro_xyz=[0.,rate,0.])
                return q.step(t, 0, {}, imu, lambda *_: False)
            self.assertEqual(feed(.20), ('servos',120,0))
            self.assertTrue(q.gate_report['gate_braking'])
            if gyro:
                self.assertEqual(feed(.25, 100.), OPEN)
            else:
                self.assertEqual(feed(.31), ('servos',120,0))
                self.assertEqual(feed(.45, ax=.06), ('servos',120,0))
                self.assertEqual(feed(.55, ax=.06), OPEN)
            self.assertEqual(q.note, 'JAM_TILT')

    def test_impact_then_level_retains_single(self):
        for i in range(1,6):
            self.sample(.1+i*.03)
        self.q.step(.28, 0, {}, dict(gyro_stamp=.28, gyro_xyz=[0.,0.,0.]), lambda *_:True)
        for t, v in [(.31, [.4,0,.4]), (.41, [-.24,0,1.21]), (.51, [-.05,0,1.07]),
                     (.61, [.03,0,1.]), (.71, [0.,0.,1.])]:
            imu = dict(gyro_stamp=t, gyro_xyz=[0.,0.,0.], accel_stamp=t, accel_xyz=v)
            f = dict(stamp=t, mode='CHECK', inside=True)
            self.assertEqual(self.q.step(t, 0, f, imu, None), STOP)
        self.assertEqual(self.q.result, 'CLOSED_SINGLE')

    def test_pose_tilt_distinct_samples_reopen_and_restore_view(self):
        for pose in ('POSE_FAR', 'POSE_WEDGE'):
            q = Trial(0., 0, DEFAULTS)
            q.level = [0.,0.,1.]
            q._enter(pose, .1)
            imu = dict(accel_stamp=.3, accel_xyz=[.05,0.,1.])
            q.step(.3, 0, {}, imu, lambda *_: True)
            for t in (.31,.33,.35,.37):
                self.assertEqual(q.step(t, 0, {}, imu, None), STOP)
            imu['accel_stamp'] = .4
            self.assertEqual(q.step(.4, 0, {}, imu, None), OPEN)
            self.assertEqual(q.step(1.4, 0, {}, {}, lambda *_:True), ('drive', -26, -26))
            expected = ('servos', 120, 50) if pose == 'POSE_FAR' else ('servos', 210, 0)
            self.assertEqual(q.step(2., 0, {}, {}, None), expected)

    def test_ongoing_vibration_does_not_arm(self):
        for i in range(1, 30):
            self.assertEqual(self.sample(.1 + i*.03, gyro=10*(-1)**i), STOP)
        self.assertEqual(self.q.state, 'ARM')

    def test_gyro_only_still_checks_for_jam(self):
        for i in range(1, 6):
            cmd = self.sample(.1 + i*.03, accel=False)
        self.assertEqual(cmd, CLOSE)
        self.assertEqual(self.sample(.30, gyro=120., accel=False), OPEN)
        self.assertEqual(self.q.state, 'RESET_OPEN')


if __name__ == '__main__':
    unittest.main()
