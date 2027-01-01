"""Install the official COCO preview, leaving the competition environment intact."""
from pathlib import Path
import base64,hashlib,subprocess,sys
HERE=Path(__file__).resolve().parent
BENCH=HERE.parents[1]/"装车准备_离线联调/18_树莓派台架上位机"
SHA="9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
REMOTE=r'''
import os,subprocess,shutil,base64,hashlib,tempfile,time,json
from pathlib import Path
home=Path.home()
python=home/"b3_rescue/venv/bin/python"
dest=home/".local/share/yolo26n-coco"
dest.mkdir(parents=True,exist_ok=True)
desktop=home/"Desktop"
if shutil.which("xdg-user-dir"):
    d=Path(subprocess.check_output(["xdg-user-dir","DESKTOP"],text=True).strip())
    if d.is_absolute() and d!=home: desktop=d
old=desktop/"B3-YOLO26n.desktop"
entry=desktop/"YOLO26n-COCO.desktop"
launch=dest/"yolo26n_coco.py"
model=dest/"coco320/model.bin"
model.parent.mkdir(exist_ok=True)
data=base64.b64decode(encoded)
if hashlib.sha256(data).hexdigest()!=manifest['artifact']['sha256'] or manifest['model']['checkpoint_sha256']!=sha:raise RuntimeError('model checksum')
def write(path,content,mode):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(content)
    os.chmod(f.name,mode)
    os.replace(f.name,path)
if model.exists() and model.read_bytes()!=data:raise RuntimeError("weight conflict")
if not model.exists():write(model,data,0o644)
write(model.parent/"manifest.json",manifest_raw.encode(),0o644)
print("OFFICIAL_HASH_OK",sha,flush=True)
env=dict(os.environ,XDG_RUNTIME_DIR=f"/run/user/{os.getuid()}",DBUS_SESSION_BUS_ADDRESS=f"unix:path=/run/user/{os.getuid()}/bus")
sockets=[p for p in Path(env["XDG_RUNTIME_DIR"]).glob("wayland-*") if p.is_socket()]
if sockets:env["WAYLAND_DISPLAY"]=sockets[0].name
if Path("/tmp/.X11-unix/X0").exists():env["DISPLAY"]=":0"
print("Session",env.get("DISPLAY"),env.get("WAYLAND_DISPLAY"),flush=True)
# Send a delete event for the vanished temporary desktop path. Never overwrite a file.
ghost=desktop/"tmplbj5wvq8"
try:
    with ghost.open("xb") as f:inode=os.fstat(f.fileno()).st_ino
except FileExistsError:print("EXISTING_TEMP_PRESERVED")
else:
    time.sleep(.6)
    if ghost.exists() and ghost.lstat().st_ino==inode and ghost.stat().st_size==0:
        ghost.unlink()
        print("STALE_ENTRY_REMOVAL_EVENT",ghost,flush=True)
with tempfile.NamedTemporaryFile(dir=dest,suffix=".py",delete=False) as tmp:
    tmp.write(source.encode())
candidate=Path(tmp.name)
try:
    test="--window-test" if "DISPLAY" in env or sockets else "--check"
    subprocess.run([str(python),"-B",str(candidate),test],check=True,timeout=90,env=env)
    backup=dest/"web-preview.py.bak"
    if launch.exists() and not backup.exists():shutil.copyfile(launch,backup)
    os.replace(candidate,launch)
finally:
    candidate.unlink(missing_ok=True)
shortcut=f"""[Desktop Entry]
Type=Application
Version=1.0
Name=YOLO26n 通用识别
Comment=Ultralytics COCO 80 类 · USB 摄像头
Exec="{python}" -B "{launch}"
Icon=camera-photo
Terminal=true
StartupNotify=false
Categories=Graphics;
"""
if entry.is_symlink() or (entry.exists() and entry.read_text()!=shortcut):
    raise RuntimeError("shortcut conflict")
# Desktop file managers can cache the source name of a renamed temp file.
# Create the launcher under its final basename from the first event.
if not entry.exists():
    with entry.open("x",encoding="utf8") as stream:
        stream.write(shortcut)
entry.chmod(0o755)
if shutil.which("gio"):
    env=dict(os.environ,DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/%s/bus"%os.getuid())
    subprocess.run(["gio","set",str(entry),"metadata::trusted","true"],env=env,timeout=8)
if shutil.which("desktop-file-validate"):subprocess.run(["desktop-file-validate",str(entry)],check=True)
assert entry.read_text()==shortcut and os.access(entry,os.X_OK)
print("VALIDATED",entry,flush=True)
probe="""import sys,shlex,os,subprocess
try:
    from gi.repository import Gio
except ImportError:
    print('GIO_PYTHON_UNAVAILABLE')
    sys.exit(0)
app=Gio.DesktopAppInfo.new_from_filename(sys.argv[1])
assert app and app.get_filename()==sys.argv[1]
argv=shlex.split(app.get_commandline())
assert argv==[sys.argv[2],'-B',sys.argv[3]]
print('GIO_OK',app.get_name(),argv,flush=True)
subprocess.run(argv+['--check'],check=True,timeout=90)
"""
subprocess.run(["/usr/bin/python3","-c",probe,str(entry),str(python),str(launch)],check=True)
if old.is_file() and not old.is_symlink() and (old.read_text()==shortcut or
        str(home/".local/share/b3-yolo26n/yolo26n.py") in old.read_text()):
    backup=dest/"previous-B3-YOLO26n.desktop.bak"
    if not backup.exists() or backup.read_bytes()==old.read_bytes():
        shutil.move(str(old),str(backup))
        print("OLD_SHORTCUT_BACKED_UP",backup)
print("YOLO_DESKTOP_FILES",[f.name for f in desktop.iterdir() if 'yolo' in f.name.lower()])
print("TEMP_MATCHES",[f.name for f in desktop.glob("tmp*") if f.is_file() and f.stat().st_size<4096 and f.read_bytes()==shortcut.encode()])
print("CAMERAS",[(x.name,x.joinpath("name").read_text().strip()) for x in Path("/sys/class/video4linux").glob("video*") if x.name=="video0" or "/usb" in str(x.resolve())])
print("INSTALLED",entry,launch,flush=True)
'''
manifest_raw=(HERE/"coco320/manifest.json").read_text(encoding="utf8")
data=(HERE/"coco320/model.bin").read_bytes()
if hashlib.sha256(data).hexdigest()!="384c4827c43d673d574edfcb68d3b50681e76855682cd9ff95b5981b69e16fc5":raise RuntimeError("ARM model checksum mismatch")
source=(HERE/"yolo26n_window.py").read_text(encoding="utf8")
compile(source,"yolo26n_coco.py","exec")
compile(REMOTE,"install","exec")
if "--check" in sys.argv:sys.exit(0)
script=f"import json\nmanifest_raw={manifest_raw!r}\nmanifest=json.loads(manifest_raw)\nsha={SHA!r}\nsource={source!r}\nencoded={base64.b64encode(data)!r}\n"+REMOTE
print("YOLO26n 320 Fast | 请在 OpenSSH 提示处输入树莓派密码，输入时不显示字符。",flush=True)
log=HERE/"coco_install.log"
with log.open("wb") as out:
    p=subprocess.run(["ssh.exe","-T","-o","StrictHostKeyChecking=yes","-o","UserKnownHostsFile=./pi_verified_host.txt",
        "-o","HostKeyAlgorithms=ssh-ed25519","-o","ConnectTimeout=6","pi@192.168.77.2","python3 -Bu - 2>&1"],
        cwd=BENCH,input=script.encode(),stdout=out)
    out.write(f"exit={p.returncode}\n".encode())
print(log.read_text(encoding="utf8",errors="replace"),flush=True)
if p.returncode and sys.stdin.isatty():input("安装未确认，按回车退出")
