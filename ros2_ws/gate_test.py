"""Stage just the VNC camera preview in a temporary directory on the Pi."""
import hashlib
import io
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import zipfile


FILES = ('green_samples.py', 'gate_samples.py', 'gate_map.py', 'gate_pixels.py', 'fork_preview.py',
         'gate_preview.py', 'gate_reference.npz', 'src/b3_robot/b3_robot/__init__.py',
         'src/b3_robot/b3_robot/pocket_check.py')

RUN = """
from pathlib import Path
import hashlib, io, os, subprocess, sys, tempfile, zipfile
if not Path('/proc/device-tree/model').read_bytes().startswith(b'Raspberry Pi'):
    raise SystemExit('Wrong host')
body=sys.stdin.buffer.read(1024*1024)
if hashlib.sha256(body).hexdigest()!=sys.argv[1]:
    raise SystemExit('Transfer error')
python=Path.home()/'b3_rescue/venv/bin/python'
if not python.is_file():
    raise SystemExit('Missing b3_rescue/venv/bin/python')
env=os.environ.copy()
env['XDG_RUNTIME_DIR']='/run/user/'+str(os.getuid())
desktop=subprocess.run(['systemctl','--user','show-environment'],env=env,
                       stdout=subprocess.PIPE,text=True,timeout=5)
for row in desktop.stdout.splitlines():
    k,_,v=row.partition('=')
    if k in ('WAYLAND_DISPLAY','DISPLAY','XAUTHORITY'):
        env[k]=v
env.setdefault('DISPLAY',':0')
env['OPENBLAS_NUM_THREADS']='1'
with tempfile.TemporaryDirectory(prefix='b3-gate-') as folder:
    with zipfile.ZipFile(io.BytesIO(body)) as source:
        source.extractall(folder)
    print('B3_GATE_TEST  H2=0  H1=210  VIEW ONLY  VNC '+env['DISPLAY'],flush=True)
    result=subprocess.run([str(python),'-B','-u','-c',
        'from gate_samples import main; main(["--map"])'],cwd=folder,
        env=env,stdin=subprocess.DEVNULL)
    raise SystemExit(result.returncode)
"""


def preview(ssh, bench, host, check=False):
    root=Path(__file__).resolve().parent
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as package:
        for name in FILES:
            package.write(root/name,name)
    body=stream.getvalue()
    compile(RUN,'pi-gate-test','exec')
    if check:
        with tempfile.TemporaryDirectory() as folder:
            with zipfile.ZipFile(io.BytesIO(body)) as package:
                package.extractall(folder)
            subprocess.run([sys.executable,'-B','-c',
                'import gate_map; assert gate_map.builtin().bottom_cfg; print("B3_GATE_TEST_OK")'],
                cwd=folder,check=True)
        return
    print('请在本窗口输入树莓派密码，输入时不回显。保持窗口打开，在 VNC 中按 Q 结束。',flush=True)
    command='python3 -c '+shlex.quote(RUN)+' '+hashlib.sha256(body).hexdigest()
    result=subprocess.run(ssh+['-o','ConnectTimeout=10','-o','NumberOfPasswordPrompts=2',
                              'pi@'+host,command],cwd=bench,input=body)
    if result.returncode:
        raise SystemExit('预览未正常结束。检查 SSH 登录、VNC 桌面和相机占用。')
