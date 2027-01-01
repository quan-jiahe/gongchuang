from pathlib import Path
import hashlib,json,os,sys
import numpy,mujoco,gymnasium,stable_baselines3,torch
from PIL import Image
from b3 import cad,v03
r=Path(__file__).resolve().parent
s=Path(sys.prefix).resolve()
assert s==r/'.venv',s
for m in (numpy,mujoco,gymnasium,stable_baselines3,torch,Image):
    assert Path(m.__file__).resolve().is_relative_to(s),m
assert not any(('B3_MuJoCo_RL' in p or '.venv-yolo' in p or '仿真模型同步_' in p) for p in sys.path),sys.path
assert v03.SOURCE.resolve().is_relative_to(r) and cad.directory(None) is None
assert hashlib.sha256(v03.SOURCE.read_bytes()).hexdigest()==v03.DIGEST
with numpy.load(v03.SOURCE,allow_pickle=False) as a:assert len(a.files)==48
print('PACKAGE / MESH SELF-CONTAINED',mujoco.__version__,gymnasium.__version__,stable_baselines3.__version__,v03.DIGEST)
print('CUDA',torch.__version__,torch.version.cuda,torch.cuda.is_available())
if torch.cuda.is_available():
    x=torch.arange(10,device='cuda')
    assert int(x.sum().item())==45
    print('GPU tensor check PASS:',torch.cuda.get_device_name(0))
# No default legacy linkage; stale mesh paths cannot silently pair with the new model.
try:
    v03.meshes(r.parent/'不匹配的外部网格')
except ValueError:print('EXTERNAL LEGACY PATH REJECTED')
else:raise AssertionError('legacy asset path not rejected')
