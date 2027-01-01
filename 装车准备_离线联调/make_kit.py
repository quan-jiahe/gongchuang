"""Package only passive Pi tools. No old actuator-compatible UART runner or firmware image."""
import zipfile,ast,hashlib
from pathlib import Path
p=Path(__file__).resolve().parent
vision=p.parent/'板端与视觉'
source=(vision/'rescue_vision.py').read_text(encoding='utf8')
nodes=[node for node in ast.parse(source).body if isinstance(node,ast.FunctionDef)
    and node.name in ('open_camera','open_detector')]
assert len(nodes)==2
reader='from contextlib import contextmanager\nfrom rescue_perception import WIDTH,HEIGHT,Detector,ArmDetector\n'+'\n\n'.join(ast.unparse(n) for n in nodes)+'\n'
out=p/'03_Pi_只读采样.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    for name in ['record_pi.py','wire.py','calibrate.py','calibration.json','Pi采样说明.txt','reference/schema.json']:z.write(p/name,name)
    for name in ('rescue_perception.py','rescue_uart.py'):z.write(vision/name,'reference/'+name)
    z.writestr('reference/rescue_vision.py',reader)
with zipfile.ZipFile(out) as z:
    assert not z.testzip()
    for name in z.namelist():
        if name.endswith('.py'):compile(z.read(name),name,'exec')
    assert b'run_uart' not in z.read('reference/rescue_vision.py')
print(out.name,len(z.namelist()),hashlib.sha256(out.read_bytes()).hexdigest())
