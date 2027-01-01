"""Install an isolated B3 live detector. No camera images leave the Pi."""
import subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
BENCH=HERE.parents[1]/"装车准备_离线联调/18_树莓派台架上位机"
REMOTE=r'''
from pathlib import Path
import subprocess,sys,os,shutil,tempfile,hashlib
home=Path.home()
python=home/'b3_rescue/venv/bin/python'
root=home/'b3_rescue/vision_final'
original=root/'rescue_vision.py'
digest=lambda:hashlib.sha256(original.read_bytes()).hexdigest()
before=digest()
if before!='d0dfeb3d6448b2bef4fedbfde18141c729d3ecdf590ad7e7ccddad9b0431001a':
    raise RuntimeError('Unknown competition version '+before)
dest=home/'.local/share/b3-480-window'
dest.mkdir(parents=True,exist_ok=True)
launch=dest/'b3_480_window.py'
desktop=home/'Desktop'
if shutil.which('xdg-user-dir'):
    d=Path(subprocess.check_output(['xdg-user-dir','DESKTOP'],text=True).strip())
    if d.is_absolute() and d!=home:desktop=d
entry=desktop/'B3-Rescue-480.desktop'
shortcut=f"""[Desktop Entry]
Type=Application
Version=1.0
Name=小车识别 480
Comment=B3 Arm 480 · 仅本机窗口 · Q 或 Esc 退出
Exec="{python}" -B "{launch}"
Icon=camera-photo
Terminal=true
StartupNotify=false
Categories=Graphics;
"""
if entry.is_symlink() or (entry.exists() and entry.read_text()!=shortcut):
    raise RuntimeError('desktop shortcut conflict')
env=dict(os.environ,XDG_RUNTIME_DIR=f"/run/user/{os.getuid()}",DBUS_SESSION_BUS_ADDRESS=f"unix:path=/run/user/{os.getuid()}/bus")
sockets=[p for p in Path(env["XDG_RUNTIME_DIR"]).glob("wayland-*") if p.is_socket()]
if sockets:env["WAYLAND_DISPLAY"]=sockets[0].name
if Path("/tmp/.X11-unix/X0").exists():env["DISPLAY"]=":0"
with tempfile.NamedTemporaryFile(dir=dest,suffix=".py",delete=False) as tmp:tmp.write(src.encode())
candidate=Path(tmp.name)
try:
    subprocess.run([str(python),'-B',str(candidate),'--check'],env=env,check=True,timeout=75)
    os.replace(candidate,launch)
finally:candidate.unlink(missing_ok=True)
if not entry.exists():
    with entry.open('x',encoding='utf8') as f:f.write(shortcut)
entry.chmod(0o755)
if shutil.which("gio"):
    subprocess.run(["gio","set",str(entry),"metadata::trusted","true"],env=env,timeout=8)
if shutil.which("desktop-file-validate"):subprocess.run(["desktop-file-validate",str(entry)],check=True)
assert entry.read_text()==shortcut and launch.read_text()==src
print('INSTALLED',entry,flush=True)
if Path('/dev/video0').exists() and subprocess.run(['fuser','-s','/dev/video0']).returncode==1:
    print('START_USB_BENCH',flush=True)
    subprocess.run([str(python),'-B',str(launch),'--bench'],env=env,timeout=90,check=True)
else:print('SKIP_USB_BUSY_OR_MISSING')
assert digest()==before
print('ORIGINAL_UNCHANGED',before)
'''
source=(HERE/'b3_480_window.py').read_text(encoding='utf8')
script=f'src={source!r}\n'+REMOTE
compile(source,'window','exec')
compile(script,'install','exec')
if '--check' in sys.argv:sys.exit(0)
print('B3 480 | 输入树莓派密码后安装，并进行约 15 秒本地相机测速。',flush=True)
log=HERE/'b3_480_install.log'
with log.open('wb') as out:
    p=subprocess.run(['ssh.exe','-T','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile=./pi_verified_host.txt',
        '-o','HostKeyAlgorithms=ssh-ed25519','-o','ConnectTimeout=6','pi@192.168.77.2','python3 -Bu - 2>&1'],
        cwd=BENCH,input=script.encode(),stdout=out)
    out.write(f'exit={p.returncode}\n'.encode())
print(log.read_text(encoding='utf8',errors='replace'),flush=True)
if p.returncode and sys.stdin.isatty():input('安装或测速未确认，按回车退出')
