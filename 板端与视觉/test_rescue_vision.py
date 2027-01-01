import contextlib
import io
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np

import rescue_vision as service
from rescue_perception import Block, Detection, Detector, assess, delivery_point
from rescue_uart import Command, CommandStream, Mode, Report, Target, Team, encode_report


FIRST = Command(Mode.FIRST_GREEN, Team.RED)
SEARCH = Command(Mode.SEARCH, Team.RED)


def block(kind, x=320, bottom=410, confidence=0.9):
    return Detection(kind, confidence, x - 15, bottom - 35, x + 15, bottom)


class ProtocolTests(unittest.TestCase):
    def test_report_little_endian_checksum_and_width(self):
        report = Report(Target.GREEN, -30, 400, 1, True)
        self.assertEqual(encode_report(Mode.FIRST_GREEN, report),
                         bytes.fromhex("AA 01 01 E2 FF 90 01 01 01 76 55"))

    def test_parser_recovers_from_noise_and_fragmentation(self):
        parser = CommandStream()
        self.assertEqual(parser.feed(bytes.fromhex("00 55 AA 01")), [])
        self.assertEqual(parser.feed(bytes.fromhex("01 99 55 AA 01 03 04 55 AA 07 01 08 55 AA")), [])
        self.assertEqual(parser.feed(bytes.fromhex("01 01 02 55 AA 02 02 04 55")),
                         [FIRST, Command(Mode.SEARCH, Team.BLUE)])

    def test_uart_mode_replies_without_running_camera_or_model(self):
        state = service.State()
        port = Mock(in_waiting=5)
        port.read.side_effect = [bytes.fromhex("AA 01 01 02 55"), bytes.fromhex("AA 03 01 04 55")]

        def send(packet):
            if packet[1] == Mode.DELIVERY:
                state.stop.set()
            return len(packet)

        port.write.side_effect = send
        with contextlib.redirect_stdout(io.StringIO()):
            service.run_uart(port, state, uart_test=True)
        self.assertEqual(port.write.call_args_list[0].args[0], bytes.fromhex("AA 01 00 00 00 00 00 00 00 01 55"))
        self.assertEqual(port.write.call_args_list[1].args[0], bytes.fromhex("AA 03 00 00 00 00 00 00 00 03 55"))

    def test_stale_result_and_previous_command_are_rejected(self):
        state = service.State()
        state.set_command(FIRST, 1.0)
        original = state.request
        report = Report(Target.GREEN, 2, 300)
        result = service.Result(original, 1.1, report)
        self.assertEqual(service.fresh_report(original, result, 1.2), report)
        self.assertEqual(service.fresh_report(original, result, 1.31), Report())
        state.set_command(SEARCH, 1.2)
        self.assertEqual(service.fresh_report(state.request, result, 1.2), Report())

    def test_calibration_log_matches_the_transmitted_report(self):
        state = service.State()
        state.set_command(FIRST, time.monotonic())
        report = Report(Target.GREEN, -30, 400, 1)
        state.result = service.Result(state.request, time.monotonic(), report)
        port = Mock(in_waiting=0)
        port.read.return_value = b""

        def write(packet):
            state.stop.set()
            return len(packet)

        port.write.side_effect = write
        with contextlib.redirect_stdout(io.StringIO()) as output:
            service.run_uart(port, state, log_reports=True)
        self.assertEqual(port.write.call_args_list[0].args[0], encode_report(Mode.FIRST_GREEN, report))
        self.assertIn("Mode=1 Class=1 X_err=-30 Y_pos=400 InBox=1 Danger=0", output.getvalue())

    def test_delivery_inherits_search_phase_for_the_same_team(self):
        state = service.State()
        state.set_command(SEARCH, 1.0)
        state.set_command(Command(Mode.DELIVERY, Team.RED), 1.1)
        self.assertFalse(state.request.first_trip)
        state.set_command(Command(Mode.DELIVERY, Team.BLUE), 1.2)
        self.assertTrue(state.request.first_trip)


class PerceptionTests(unittest.TestCase):
    def test_first_trip_uses_only_green_and_rejects_two(self):
        green = block(Block.GREEN, 290)
        self.assertEqual(assess(None, [green], FIRST, True), Report(Target.GREEN, -30, 410, 1))
        self.assertEqual(assess(None, [block(Block.BLACK)], FIRST, True), Report(in_box=1))
        self.assertEqual(assess(None, [green, block(Block.GREEN, 340)], FIRST, True), Report(in_box=2))

    def test_first_trip_blocks_nearby_non_green_in_approach_path(self):
        detections = [block(Block.GREEN, 310, 300), block(Block.BLACK, 338, 300)]
        self.assertEqual(assess(None, detections, FIRST, True), Report())

    def test_detect_only_logs_objects_without_opening_uart(self):
        @contextlib.contextmanager
        def fake_camera(*_args):
            def read():
                if frame_read[0]:
                    raise KeyboardInterrupt
                frame_read[0] = True
                return np.zeros((480, 640, 3), dtype=np.uint8)
            yield read

        frame_read = [False]
        detector = Mock(detect=Mock(return_value=[block(Block.GREEN, 290, 300)]))
        open_serial = Mock(side_effect=AssertionError("Detection-only mode opened UART"))
        with tempfile.TemporaryDirectory(suffix="_ncnn_model") as model:
            with patch.object(service, "open_camera", fake_camera), patch.object(
                    service, "Detector", return_value=detector), patch.dict(
                    "sys.modules", {"serial": SimpleNamespace(Serial=open_serial)}):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(service.main(["--detect-only", "--model", model]), 0)
        self.assertIn("Mode=1 Class=1 X_err=-30 Y_pos=300 InBox=0 Danger=0 Objects=green:0.90",
                      output.getvalue())
        open_serial.assert_not_called()

    def test_search_rejects_uncertain_mixed_or_oversized_load(self):
        self.assertEqual(assess(None, [block(Block.GREEN, confidence=0.25)], SEARCH, False), Report(in_box=1))
        self.assertEqual(assess(None, [block(Block.GREEN, 280), block(Block.ORANGE, 360)], SEARCH, False),
                         Report(in_box=2))
        load = [block(Block.GREEN, x) for x in (240, 285, 335, 380)]
        self.assertEqual(assess(None, load, SEARCH, False), Report(in_box=4))

    def test_lower_black_threshold_only_helps_empty_scoop_search(self):
        distant = block(Block.BLACK, bottom=300, confidence=0.36)
        self.assertEqual(assess(None, [distant], SEARCH, False), Report())
        options = {"black_target_confidence": 0.35}
        self.assertEqual(assess(None, [distant], SEARCH, False, **options), Report(Target.BLACK, 0, 300))
        self.assertEqual(assess(None, [distant], FIRST, True, **options), Report())
        in_scoop = block(Block.BLACK, confidence=0.36)
        self.assertEqual(assess(None, [in_scoop], SEARCH, False, **options), Report(in_box=1))
        self.assertEqual(assess(None, [in_scoop], Command(Mode.DELIVERY, Team.RED), False, **options),
                         Report(in_box=1))
        green = block(Block.GREEN, bottom=300, confidence=0.36)
        self.assertEqual(assess(None, [green], SEARCH, False, **options), Report())
        danger = block(Block.DANGER, bottom=300, confidence=0.21)
        self.assertEqual(assess(None, [distant, danger], SEARCH, False, **options), Report(danger=True))

    def test_danger_overlap_stops_both_target_and_delivery_reports(self):
        detections = [block(Block.GREEN), block(Block.DANGER, 154, 310, 0.21)]
        expected = Report(in_box=1, danger=True)
        self.assertEqual(assess(None, detections, SEARCH, False), expected)
        self.assertEqual(assess(None, detections, Command(Mode.DELIVERY, Team.RED), False), expected)

    @staticmethod
    def zone(team, divider=True, lip=True):
        canvas = np.full((480, 640, 3), (0, 0, 175), dtype=np.uint8)
        hue = 0 if team == Team.RED else 113
        canvas[160:260, 170:310] = (hue, 240, 210)
        canvas[160:260, 322:462] = (hue, 240, 210)
        if divider:
            canvas[160:260, 310:322] = (0, 0, 20)
        if lip:
            canvas[260:278, 165:465] = (145, 230, 200)
        return cv2.cvtColor(canvas, cv2.COLOR_HSV2BGR)

    def test_delivery_aligns_with_selected_half_for_both_teams(self):
        for team in Team:
            with self.subTest(team=team):
                frame = self.zone(team)
                command = Command(Mode.DELIVERY, team)
                material = assess(frame, [block(Block.GREEN)], command, True)
                casualty = assess(frame, [block(Block.ORANGE)], command, False)
                self.assertEqual((material.target, material.x_error), (Target.MATERIAL_SIDE, -80))
                self.assertEqual((casualty.target, casualty.x_error), (Target.CASUALTY_SIDE, 72))
                self.assertTrue(260 <= material.y_pos < 278)
                self.assertEqual(assess(frame, [], command, False), Report())

    def test_delivery_refuses_wrong_team_missing_divider_or_missing_lip(self):
        self.assertIsNone(delivery_point(self.zone(Team.BLUE), Team.RED, Target.MATERIAL_SIDE, "left"))
        self.assertIsNone(delivery_point(self.zone(Team.RED, divider=False), Team.RED, Target.MATERIAL_SIDE, "left"))
        self.assertIsNone(delivery_point(self.zone(Team.RED, lip=False), Team.RED, Target.MATERIAL_SIDE, "left"))


class CaptureTests(unittest.TestCase):
    def test_sequential_camera_discards_a_result_after_mode_change(self):
        state = service.State()
        state.set_command(FIRST, time.monotonic())
        args = SimpleNamespace(camera="usb", camera_index=0, model=None, labels=None, imgsz=416,
                               inbox=service.INBOX, danger_roi=service.DANGER_ROI, material_side="left",
                               black_target_confidence=0.35)
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        captured = 0
        closed = []

        def read_frame():
            nonlocal captured
            captured += 1
            if captured == 4:
                state.stop.set()
            return image

        @contextlib.contextmanager
        def open_camera(*_):
            try:
                yield read_frame
            finally:
                closed.append(True)

        def detect(_):
            if captured == 1:
                state.set_command(SEARCH, time.monotonic())
            else:
                self.assertEqual(captured, 3)
                self.assertIsNone(state.result)
            return [block(Block.BLACK, bottom=300, confidence=0.36)]

        with patch.object(service, "open_camera", open_camera), patch.object(
                service, "Detector", return_value=SimpleNamespace(detect=detect)):
            service.process_frames(state, args, sequential=True)
        self.assertIsNone(state.error)
        self.assertEqual(state.result.report.target, Target.BLACK)
        self.assertEqual(closed, [True])

    def test_processing_overwrites_waiting_frames_and_ignores_old_mode(self):
        state = service.State()
        args = SimpleNamespace(model=None, labels=None, imgsz=416, inbox=service.INBOX, danger_roi=service.DANGER_ROI,
                               material_side="left", black_target_confidence=0.35)
        entered, release = threading.Event(), threading.Event()
        used = []

        def detect(image):
            used.append(int(image[0, 0, 0]))
            if len(used) == 1:
                entered.set()
                if not release.wait(2):
                    raise TimeoutError("Test did not release the first inference")
            return [block(Block.BLACK, bottom=300, confidence=0.36)]

        def publish(value):
            state.frame = service.Frame(time.monotonic(), np.full((480, 640, 3), value, dtype=np.uint8))
            state.changed.notify_all()

        with patch.object(service, "Detector", return_value=SimpleNamespace(detect=detect)) as factory:
            state.set_command(FIRST, time.monotonic())
            worker = threading.Thread(target=service.process_frames, args=(state, args), daemon=True)
            worker.start()
            try:
                with state.changed:
                    publish(1)
                self.assertTrue(entered.wait(1))
                state.set_command(SEARCH, time.monotonic())
                with state.changed:
                    publish(2)
                    publish(3)
                release.set()
                with state.changed:
                    self.assertTrue(state.changed.wait_for(lambda: state.result is not None or state.error is not None, 1))
                    self.assertIsNone(state.error)
                    self.assertIs(state.result.request, state.request)
                    self.assertEqual(state.result.report.target, Target.BLACK)
                self.assertEqual(used, [1, 3])
            finally:
                release.set()
                with state.changed:
                    state.stop.set()
                    state.changed.notify_all()
                worker.join(1)
        factory.assert_called_once_with(None, None, imgsz=416, stretch_input=False)

    def test_detector_predicts_at_exported_input_size(self):
        names = {0: "bluequ", 1: "redqu", 2: "hexin", 3: "putong", 4: "shuangyuan", 5: "danger"}
        model = Mock(names=names)
        model.predict.return_value = [SimpleNamespace(boxes=Mock())]
        model.predict.return_value[0].boxes.data.cpu.return_value.tolist.return_value = []
        ultralytics = SimpleNamespace(YOLO=Mock(return_value=model))
        with patch.dict("sys.modules", {"ultralytics": ultralytics}):
            detector = Detector("b3_416_fp16_ncnn_model", ("putong", "hexin", "shuangyuan", "danger"), imgsz=416)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.assertEqual(detector.detect(frame), [])
        model.predict.assert_called_once_with(frame, imgsz=416, rect=False, device="cpu", verbose=False,
                                              conf=0.20, classes=[3, 2, 4, 5])

    def test_stretched_input_maps_boxes_back_to_camera_pixels(self):
        names = {2: "hexin", 3: "putong", 4: "shuangyuan", 5: "danger"}
        model = Mock(names=names, predictor=SimpleNamespace(imgsz=[320, 448]))
        model.predict.return_value = [SimpleNamespace(boxes=Mock())]
        model.predict.return_value[0].boxes.data.cpu.return_value.tolist.return_value = [
            [56, 20, 224, 200, 0.84, 2]
        ]
        ultralytics = SimpleNamespace(YOLO=Mock(return_value=model))
        with patch.dict("sys.modules", {"ultralytics": ultralytics}):
            detector = Detector("b3_448x320_fp16_ncnn_model", ("putong", "hexin", "shuangyuan", "danger"),
                                imgsz=(320, 448), stretch_input=True)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.assertEqual(detector.detect(frame), [Detection(Block.BLACK, 0.84, 80, 30, 320, 300)])
        self.assertEqual(model.predict.call_args.args[0].shape, (320, 448, 3))
        model.predictor.imgsz = [352, 448]
        with self.assertRaisesRegex(ValueError, "match the NCNN export size"):
            detector.detect(frame)

    def test_usb_probe_uses_v4l2_and_saves_roi_preview(self):
        capture = Mock()
        capture.read.return_value = (True, np.zeros((240, 320, 3), dtype=np.uint8))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preview.jpg"
            with patch.object(cv2, "VideoCapture", return_value=capture) as open_capture:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(service.main(["--camera-test", str(path), "--camera-index", "2"]), 0)
                open_capture.assert_called_once_with(2, cv2.CAP_V4L2)
            capture.release.assert_called_once()
            self.assertEqual(cv2.imread(str(path)).shape, (480, 640, 3))

    def test_arm_detector_remaps_boxes_and_releases_the_runtime(self):
        session = MagicMock(input_shape=(1, 3, 480, 480),
                            class_names=("bluequ", "redqu", "hexin", "putong", "shuangyuan", "danger", "unused_06"))
        session.__enter__.return_value = session
        raw = np.zeros((1, 11, 2), dtype=np.float32)
        raw[0, :4, 0] = (240, 240, 120, 60)
        raw[0, :4, 1] = (268, 240, 120, 60)
        raw[0, 6, 0] = 0.8
        raw[0, 6, 1] = 0.75
        raw[0, 10, 0] = 1.0
        session.execute.return_value = raw
        args = SimpleNamespace(arm_runtime=Path("libarm-yolo26n.so.0"), model=Path("b3_arm_yolo26n_480"),
                               imgsz=480, labels=("putong", "hexin", "shuangyuan", "danger"))
        factory = Mock(return_value=session)
        with patch.dict("sys.modules", {"arm_yolo26n": SimpleNamespace(Yolo26nTensorSession=factory)}):
            with service.open_detector(args) as detector:
                detections = detector.detect(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertEqual(len(detections), 1)
        d = detections[0]
        self.assertEqual((d.block, d.x1, d.y1, d.x2, d.y2), (Block.BLACK, 240, 200, 400, 280))
        self.assertAlmostEqual(d.confidence, 0.8)
        session.__exit__.assert_called_once()
        factory.assert_called_once_with(runtime=args.arm_runtime, model=args.model)


if __name__ == "__main__":
    unittest.main()
