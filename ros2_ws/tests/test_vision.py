"""Run the Pi adapter with a synthetic camera callback and real Unix socket."""
import json,os,socket,sys,tempfile
from types import SimpleNamespace as Obj
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import vision
with tempfile.TemporaryDirectory() as runtime,socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM) as srv:
    os.environ['B3_RUNTIME']=runtime
    srv.bind(runtime+'/vision.sock')
    srv.settimeout(1)
    detector=Obj(paint=lambda img,boxes,fps,age:len(boxes))
    sys.modules['b3_480_window']=detector
    def run():
        boxes=[Obj(block=Obj(value=kind),confidence=p,x1=2,y1=3,x2=44,y2=55)
               for kind,p in [('orange',.70),('green',.71),('black',.1)]]
        assert detector.paint(Obj(shape=(480,640,3)),boxes,24.,43.)==3
    detector.main=run
    vision.main()
    data=json.loads(srv.recv(4096))
    assert [b['kind'] for b in data['boxes']]==['orange','green']
    assert not data['pile']['hit'] and data['pile']['fill']==0
    assert data['width']==640 and data['height']==480
    assert 'range_order' in data
    class SameFrame:
        def observe(self,img,boxes):
            assert not getattr(img,'painted',False)
            assert [b['kind'] for b in boxes]==['orange','green','black']
            boxes[1]['adhesion']=dict(state='unknown')
            return dict(pose=None,pocket='unknown',targets=[],zones={})
    def mark(img,boxes,fps,age):
        img.painted=True
        return len(boxes)
    detector.paint=mark
    vision.main(view=SameFrame())
    data=json.loads(srv.recv(4096))
    assert data['race']['pocket']=='unknown' and data['boxes'][1]['adhesion']['state']=='unknown'
    assert 'range_order' not in data
print('B3_VISION_OK')
