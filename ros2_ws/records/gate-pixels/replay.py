"""Run the 640x480 preview on the two archived frames without camera or control I/O."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
from types import SimpleNamespace as Obj
from unittest.mock import patch
import zipfile

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
import gate_map
import gate_pixels
from gate_samples import package,verify

SOURCE='B3-gate-20261231-205819-764674'


def run(path):
    assert verify(path)==2
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(path) as z:
        root=Path(tmp)
        data=root/SOURCE
        for k in ['session.json','001_DOWN_EMPTY/0000.png','001_DOWN_EMPTY/take.json']:
            dest=data/k
            dest.parent.mkdir(exist_ok=True,parents=True)
            dest.write_bytes(z.read(k))
        p,name=gate_map.restore(root)
        assert name==SOURCE and p.reference_top==314
        def frame(key):
            row=json.loads(z.read(key+'/take.json'))['frames'][0]
            return cv2.imdecode(np.frombuffer(z.read(key+'/0000.png'),np.uint8),1),row['boxes']
        empty,e_boxes=frame('001_DOWN_EMPTY')
        single,boxes=frame('002_OBSERVE')
        assert hashlib.sha256(z.read('002_OBSERVE/0000.png')).hexdigest()=='bcc445d653e31e5a4200af30002bac7dcfa972fbba68b41d35a66cc35cb0983c'
        assert p.observe(empty,e_boxes)['pose']=='down'
        reference=p.observe(single,boxes)
        assert reference['green_px']==p.bottom_cfg['single_green_area']
        for dx in (-15,0,15):
            for dy in (-15,0,15):
                moved=cv2.warpAffine(single,np.float32([[1,0,dx],[0,1,dy]]),(640,480),
                                     borderMode=cv2.BORDER_REPLICATE)
                shifted=[dict(row,xyxy=np.clip(np.array(row['xyxy'])+[dx,dy,dx,dy],
                                               0,[640,480,640,480]).tolist()) for row in boxes]
                check=gate_map.GatePreview(p.observe)
                for i in range(8):
                    obs=check.update(moved,shifted,i*.05,i*.05+.02)
                assert obs['ready'],(dx,dy,obs)
        print('BOTTOM_002_9_POSITIONS_OK')
        # Repeat one still at 20 Hz to exercise the timer, not a live sequence.
        preview=gate_map.GatePreview(p.observe)
        states=[preview.update(single,boxes,i*.05,i*.05+.02) for i in range(8)]
        assert not any(x['ready'] for x in states[:5]) and states[5]['ready']
        assert not preview.update(empty,e_boxes,.4,.42)['ready']
        assert not preview.update(single,boxes+[boxes[-1]],.45,.47)['ready']
        assert preview.update(single,boxes,.5,.52)['locked']
        for reuse in [False,True]:
            folder=root/('simulated-'+str(reuse))
            folder.mkdir()
            samples=iter([single,single])
            cam=Obj(read=lambda:(True,next(samples).copy()),get=lambda code:0)
            det=Obj(detect=lambda img:[Obj(block=Obj(value=b['kind']),confidence=b['confidence'],
                        x1=b['xyxy'][0],y1=b['xyxy'][1],x2=b['xyxy'][2],y2=b['xyxy'][3])
                        for b in (boxes if np.array_equal(img,single) else e_boxes)])
            keys=[13,ord('q')]  # Save a live observation only, no teaching.
            session=dict(takes=[],pre_s=1.5,post_s=2.)
            with patch.object(cv2,'namedWindow'),patch.object(cv2,'imshow'),patch.object(
                    cv2,'setMouseCallback'),patch.object(cv2,'waitKey',side_effect=keys),patch.object(
                    cv2,'getWindowProperty',return_value=1):
                gate_map.teach(cam,det,folder,session,reuse)
            assert session['gate_map']['builtin']==gate_pixels.SINGLE_SHA
            assert verify(package(folder,root,session))==1
            take=json.loads((folder/'001_OBSERVE/take.json').read_text(encoding='utf8'))
            assert take['frames'][0]['gate']['pocket']=='SINGLE'
            assert take['manual_at_trigger']['single_enclosure'] is None
        assert p.observe(single,boxes)['pocket']=='SINGLE'
        for key,im,bs in [('down',empty,e_boxes),('open',single,boxes)]:
            obs=p.observe(im,bs)
            view=im.copy()
            p.draw(view,obs['pose'])
            cv2.imencode('.png',view)[1].tofile(str(HERE/(key+'.png')))
            print(key,obs)
        # Synthetic foreground in the measured shadow, with and without a YOLO box.
        test=single.copy()
        cv2.fillConvexPoly(test,np.int32([[93,455],[115,406],[145,445]]),(25,17,15))
        assert p.observe(test,boxes)['reason']=='DARK OBJECT'
        assert p.observe(single,boxes+[dict(kind='black',xyxy=[93,406,145,455])])['reason']=='FOREIGN'
        print('PIXEL_REPLAY_OK')


if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Desktop'/(SOURCE+'.zip'))
