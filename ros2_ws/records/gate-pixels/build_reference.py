"""Rebuild the Pi reference from the exact two operator-confirmed camera frames."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import gate_map
import gate_pixels as pixels


def build(path):
    with zipfile.ZipFile(path) as z:
        def read(group,sha):
            row=json.loads(z.read(group+'/take.json'))['frames'][0]
            raw=z.read(group+'/0000.png')
            if hashlib.sha256(raw).hexdigest()!=sha or row['sha256']!=sha:
                raise ValueError(group+' does not match the confirmed image')
            image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            if image.shape!=(480,640,3):
                raise ValueError(group+' wrong resolution')
            return np.stack(gate_map.masks(image)),row['boxes']
        empty,_=read('001_DOWN_EMPTY',pixels.EMPTY_SHA)
        single,boxes=read('002_OBSERVE',pixels.SINGLE_SHA)
    np.savez_compressed(gate_map.REFERENCE,empty=empty,single=single,
                        boxes=json.dumps(boxes),empty_sha=pixels.EMPTY_SHA,single_sha=pixels.SINGLE_SHA)
    pocket=gate_map.builtin()
    print(gate_map.REFERENCE,gate_map.REFERENCE.stat().st_size,pocket.reference_top,pocket.reference)


if __name__=='__main__':
    build(Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Desktop'/(pixels.SOURCE+'.zip'))
