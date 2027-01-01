"""Install a local camera preview via the project's pinned SSH connection."""
from pathlib import Path
import subprocess, sys
HERE=Path(__file__).resolve().parent
BENCH=HERE.parents[1]/'装车准备_离线联调/18_树莓派台架上位机'
REMOTE=r'''
from pathlib import Path
import os,shutil,subprocess,hashlib
home=Path.home()
root=home/'b3_rescue/vision_final'
python=root.parent/'venv/bin/python'
print('PI',os.uname().nodename,home,flush=True)
model=root/'b3_arm_yolo26n_480/model.bin'
for path in (model,python,root/'arm-runtime/lib/libarm-yolo26n.so.0',root/'rescue_vision.py',root/'b3_arm_yolo26n_480/manifest.json'):
    if not path.is_file():raise SystemExit('Missing: '+str(path))
if hashlib.sha256(model.read_bytes()).hexdigest()!='3de148fbc2a8256463336f8602a9fb9ba1b8c339b92222b625ae43b61d5d6fa2':
    raise SystemExit('Unexpected model hash')
desktop=home/'Desktop'
if shutil.which('xdg-user-dir'):
    d=Path(subprocess.check_output(['xdg-user-dir','DESKTOP'],text=True).strip())
    if d.is_absolute() and d!=home:desktop=d
elif (home/'桌面').is_dir():desktop=home/'桌面'
desktop.mkdir(exist_ok=True)
dest=home/'.local/share/b3-yolo26n'
dest.mkdir(parents=True,exist_ok=True)
launch=dest/'yolo26n.py'
entry=desktop/'B3-YOLO26n.desktop'
shortcut=f"""[Desktop Entry]
Type=Application
Version=1.0
Name=YOLO26n 实时识别
Comment=B3 USB 相机检测，退出请在终端按 Ctrl+C
Exec="{python}" -B "{launch}"
Icon=camera-photo
Terminal=true
StartupNotify=false
Categories=Science;Graphics;
"""
for f,data in ((launch,src),(entry,shortcut)):
    if f.is_symlink() or (f.exists() and f.read_text()!=data):raise SystemExit('Conflict: '+str(f))
if not launch.exists():launch.write_text(src)
subprocess.run([str(python),'-B',str(launch),'--check'],check=True,timeout=45)
if not entry.exists():entry.write_text(shortcut)
entry.chmod(0o755)
if shutil.which('gio'):
    env=dict(os.environ,DBUS_SESSION_BUS_ADDRESS='unix:path=/run/user/%s/bus'%os.getuid())
    subprocess.run(['gio','set',str(entry),'metadata::trusted','true'],env=env,timeout=10)
if shutil.which('desktop-file-validate'):subprocess.run(['desktop-file-validate',str(entry)],check=True)
assert entry.read_text()==shortcut and os.access(entry,os.X_OK)
print('INSTALLED',entry,'camera',Path('/dev/video0').exists(),flush=True)
'''
prefix=r'''
import sys,os,fcntl,subprocess,shutil,webbrowser
from pathlib import Path
ROOT=Path.home()/'b3_rescue/vision_final'
os.chdir(ROOT)
sys.path[:0]=[str(ROOT),str(ROOT/'arm-runtime/py')]
os.environ['OMP_WAIT_POLICY']='PASSIVE'
'''
src=prefix+(HERE.parent/'preview_b3_web.py').read_text(encoding='utf8')
src=src.replace('192.168.77.2','127.0.0.1').replace('192.168.77.1','127.0.0.1').replace('PORT = 8765','PORT = 0')
src=src.replace('ROOT = Path(__file__).resolve().parent','').replace('B3 vision preview','B3 YOLO26n 480')
src=src.replace('        self.connection.settimeout(2)','        self.server.viewed = True\n        self.connection.settimeout(2)')
src=src.replace('                self.wfile.write(header.encode("ascii") + image + b"\\r\\n")','                self.wfile.write(header.encode("ascii") + image + b"\\r\\n")\n                self.server.last_frame = monotonic()')
src=src.replace('            print(f"Open http://{PI_ADDRESS}:{PORT}/", flush=True)', '''            server.viewed=False
            server.last_frame=monotonic()
            url=f"http://127.0.0.1:{server.server_port}/"
            print("B3 YOLO26n · 关闭网页后自动退出，或按 Ctrl+C 停止。",url,flush=True)
            if shutil.which("xdg-open"):
                subprocess.Popen(["xdg-open",url])
            else:
                webbrowser.open(url)''')
src=src.replace('                server.handle_request()', '''                server.handle_request()
                if monotonic()-server.last_frame > (8 if server.viewed else 90):
                    break''')
src=src.replace('    main()\n','''    from arm_yolo26n import Yolo26nTensorSession
    if sys.argv[1:]==["--check"]:
        print("IMPORT_OK",open_detector.__module__,Yolo26nTensorSession.__name__)
        sys.exit(0)
    try:
        lock=Path(__file__).with_suffix(".lock").open("a")
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not Path("/dev/video0").exists():raise RuntimeError("未找到 USB 摄像头 /dev/video0")
        if shutil.which("fuser") and subprocess.run(["fuser","-s","/dev/video0"]).returncode==0:
            raise RuntimeError("相机占用中，请先退出台架或其他相机程序")
        main()
    except Exception as error:
        print("启动失败",error)
        if sys.stdin.isatty():input("按回车退出")
        sys.exit(1)
''')
assert all(v in src for v in ('IMPORT_OK','server.last_frame =','server.server_port','PORT = 0')) and '192.168.' not in src
compile(src,'yolo26n.py','exec')
script='src='+repr(src)+'\n'+REMOTE
compile(script,'install','exec')
print('B3 YOLO26n | 请在 OpenSSH password 提示处输入树莓派密码，输入时不显示字符。',flush=True)
with (HERE/'yolo_desktop_install.log').open('wb') as out:
    p=subprocess.run(['ssh.exe','-T','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile=./pi_verified_host.txt',
        '-o','HostKeyAlgorithms=ssh-ed25519','-o','ConnectTimeout=6','pi@192.168.77.2','python3 -B -'],
        cwd=BENCH,input=script.encode(),stdout=out)
    out.write(f'exit={p.returncode}\n'.encode())
print((HERE/'yolo_desktop_install.log').read_text(encoding='utf8'),flush=True)
if p.returncode and sys.stdin.isatty():input('安装未确认，请查看上方错误。回车退出。')
