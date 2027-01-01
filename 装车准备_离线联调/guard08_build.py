"""GuardedSplit: pin the exact 07 A detector sources, result and vision baseline."""
from pathlib import Path
import json,hashlib,ast,textwrap
HERE=Path(__file__).resolve().parent
PINNED={
    "fast_obs.py": "4b91bb02c2d096c8d1b919b37fc0d5b643c3ac3e87d8433675e002113e80a518",
    "variants.py": "e43845cda855ef0c3ee3611ee9fbd672d7e87fbe98822cb0ce45b0ecaba27e65",
    "exact07.py": "647bf9a674d5ac7e54727a25288565effe50efbfa0825748d62242110647aa23",
    "reports/vision/pi05/resume07_20261213_230004_399910/results.json": "1fe528de9e017dcbb818e432f7b31129713be006d30387c60b928b7342277a6c",
    "../板端与视觉/rescue_vision.py": "cafeb51996d62ee1fe91406df98961eb8b452c4f9d14f3e23f4862bae963a845",
    "../板端与视觉/rescue_perception.py": "680bb6ceb69e8f4b2d9f63375abbe9ed8f44c3879e2f546360f6e75055d5e0b3",
    "../板端与视觉/rescue_uart.py": "e1668d20ba3acc53cf3f13bd587269d975b2895e040e4e2b030418811ac1d0ea"
}
MODEL='3de148fbc2a8256463336f8602a9fb9ba1b8c339b92222b625ae43b61d5d6fa2'
def sha(x):return hashlib.sha256(x).hexdigest()
def syntax(x):return sha(ast.dump(ast.parse(x)).encode())
def make():
    def checked(name):
        raw=(HERE/name).read_bytes()
        if sha(raw)!=PINNED[name]:raise ValueError('07 A input changed: '+name)
        return raw
    classes=[]
    doc=json.loads(checked('reports/vision/pi05/resume07_20261213_230004_399910/results.json'));q=doc['verification']
    if not (doc['valid'] and doc['done'] and q['n']==2560 and q['reports']==15360 and not any(q['variants']['guard_split'].values())):
        raise ValueError('no valid regression')
    for file,names in [('fast_obs.py',['Fast']),('variants.py',['Lookup','SplitLookup']),('exact07.py',['OriginalPost','Guard','GuardedSplit'])]:
        code=checked(file).decode('utf8')
        parts={node.name:ast.get_source_segment(code,node) for node in ast.parse(code).body if isinstance(node,ast.ClassDef)}
        classes.extend(parts[n] for n in names)
    source='''# B3 guard_split 07A: inference preparation and output decoding only.
def _b3_guard07(session, args):
    import hashlib
    # All other models, sizes, orderings and runtimes retain the project's original route.
    model=Path(args.model)
    if (tuple(args.labels)!=("putong","hexin","shuangyuan","danger")
            or args.imgsz not in (480,(480,480))
            or model.name!="b3_arm_yolo26n_480"
            or Path(args.arm_runtime).name!="libarm-yolo26n.so.0"
            or tuple(session.input_shape)!=(1,3,480,480)
            or hashlib.sha256((model/"model.bin").read_bytes()).hexdigest()!="MODEL_SHA"):
        yield_original=ArmDetector(session,args.labels,args.imgsz)
        return yield_original
    import cv2, time
    import numpy as np
    from rescue_perception import Block,Detection
'''.replace('MODEL_SHA',MODEL)
    source+=textwrap.indent('\n\n'.join(classes),'    ')+'\n'
    source+='''    candidate=GuardedSplit(session,args.labels)
    # Prime the reference fallback before consuming the first live camera frame.
    probe=np.zeros((1,10,4725),np.float32)
    probe[0,:4,:2]=np.array([[240,241],[220,220],[20,20],[22,22]],np.float32)
    probe[0,7,:2]=np.float32(.9)
    if len(candidate.post(probe))!=1 or candidate.tie_frames!=1:
        raise RuntimeError("guard07 fallback self-check failed")
    candidate.guarded=candidate.tie_frames=0
    return candidate

'''
    compile(source,'guard07','exec')
    files={'fragment.txt':source.encode()}
    for name in ('rescue_vision.py','rescue_perception.py','rescue_uart.py'):
        b=checked('../板端与视觉/'+name)
        files['ref/'+name]=b
    for n in ('deploy08.py','dryrun08.py'):
        b=(HERE/n).read_bytes();compile(b,n,'exec');files[n]=b
    from legacy08 import recover
    files['ref/pre_demo01.py']=recover(files['ref/rescue_vision.py'])
    return files
