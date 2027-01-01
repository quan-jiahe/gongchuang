import os,sys,tempfile,time,unittest
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/b3_robot'))
from b3_robot.recording import CameraLog,active
from b3_robot.review import probe,inspect_probe,collect,render,video


class ReadOnly:
    key=False
    def version(self):return '2.3'
    def exchange(self,op):
        assert op==16
        return 0,0,10,22
    def frame(self,op):
        assert op in (0x1b,0x1c,0x16)
        if op==0x1c:return 0xb304,0,0,0
        return 0x8001,65535,0,8192
    def gyro(self):return [0,0,0.12],2


class Record(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir,Path.cwd())
        os.chdir(tmp.name)

    def test_camera(self):
        camera=CameraLog()
        board=ReadOnly()
        original=board.gyro
        def frame():
            img=np.full((480,640,3),118,np.uint8)
            data=dict(stamp=time.monotonic(),boxes=[])
            dest=camera.tag(data)
            camera.offer(dest,img,data,False)
            img[:]=0
            return original()
        board.gyro=frame
        try:
            log=probe(board,1.1)
        finally:
            camera.close()
        inspect_probe(log)
        self.assertIsNone(active(log.base))
        p=log.path
        with (p/'timeline.jsonl').open('ab') as f:
            f.write(b'{"event":')
        report=collect(p)
        self.assertEqual(report['invalid'],1)
        self.assertEqual(report['ticks'][0]['imu'][2],1.)
        self.assertEqual(report['ticks'][0]['enc'],[10,22])
        first=p/'frames'/report['frames'][0]['file']
        self.assertGreater(cv2.imdecode(np.fromfile(first,np.uint8),1).mean(),110)
        self.assertNotIn('__B3_LOG__',render(p,report).read_text(encoding='utf8'))
        video(p,report)
        cap=cv2.VideoCapture(str(p/'replay.mp4'))
        self.assertTrue(cap.read()[0])
        cap.release()
        first.unlink()
        self.assertEqual(collect(p)['missing'],1)

    def test_error(self):
        board=ReadOnly()
        board.gyro=lambda: (_ for _ in ()).throw(OSError('uart'))
        with self.assertRaises(OSError):probe(board,1)
        p=next(Path('records').glob('*/timeline.jsonl'))
        self.assertIn('serial_error',p.read_text(encoding='utf8'))


if __name__=='__main__':unittest.main()
