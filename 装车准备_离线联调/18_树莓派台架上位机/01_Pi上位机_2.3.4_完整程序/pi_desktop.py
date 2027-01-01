#!/usr/bin/env python3
"""Raspberry Pi OS local desktop installation and launch; no external login required."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import webbrowser
from contextlib import ExitStack

HERE=Path(__file__).resolve().parent
HOME=Path.home()
if Path(__file__).is_symlink():raise SystemExit('不要从符号链接运行本安装器')
def xdg(name,default):
    p=Path(os.getenv(name,default))
    return p if p.is_absolute() else Path(default)
def dirs():
    return (
        xdg('XDG_DATA_HOME',str(HOME/'.local/share')),
        xdg('XDG_CONFIG_HOME',str(HOME/'.config'))/'b3-pi-workbench',
        xdg('XDG_RUNTIME_DIR',str(HOME/'.cache'))/'b3-pi-workbench')
def field(val):
    val=str(val)
    if any(k in val for k in '\n\r\0'):raise ValueError('无效路径')
    # Desktop Entry uses an escaping pass for key syntax, followed by Exec unquoting.
    return '"'+val.replace('\\','\\\\\\\\').replace('"','\\\\"').replace('$','\\\\$').replace(chr(96),'\\\\'+chr(96)).replace('%','%%')+'"'
def desktop_entry(root, mode, name):
    return '\n'.join(('[Desktop Entry]','Type=Application','Version=1.0',f'Name={name}',
        f'Exec=/usr/bin/python3 {field(root/"pi_desktop.py")} launch --mode {mode}',
        'Terminal=true','Icon=applications-engineering','Categories=Science;Electronics;',
        'StartupNotify=false',''))
def desktop_path():
    if shutil.which('xdg-user-dir'):
        p=subprocess.run(['xdg-user-dir','DESKTOP'],capture_output=True,text=True,timeout=4)
        if p.returncode==0:
            d=Path(p.stdout.strip())
            if d.is_absolute() and d!=HOME:return d
    return HOME/'Desktop'
def restore_empty(path,data):
    # Only replace absent or zero-length regular files. Never follow a symlink.
    if path.is_symlink():raise SystemExit(f'拒绝替换符号链接 {path}')
    if path.exists() and (not path.is_file() or path.stat().st_size):return False
    if not data:raise SystemExit(f'安装来源为空 {path.name}')
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged=Path(tmp)/'payload'
        with staged.open('wb') as out:
            out.write(data);out.flush();os.fsync(out.fileno())
        if path.is_symlink() or (path.exists() and path.stat().st_size):return False
        staged.replace(path)
    print(f'已补齐 {path}')
    return True

def smoke_test(dest):
    # Run the installed code in a new interpreter, never the staging modules.
    code="""
import http.client,json,threading
from dashboard import Hub,MockBoard,Camera,validated,make_server
hub=Hub(MockBoard(),validated('config_demo.json'),True,True)
hub.poll()
with make_server(0,hub,Camera(demo=True)) as server:
    t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
    try:
        for route,marker in [('/',b'b3-token'),('/app.js',b'function render'),('/style.css',b':root'),('/api/state',b'app_revision')]:
            c=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=3)
            c.request('GET',route);res=c.getresponse();body=res.read();c.close()
            if res.status!=200 or marker not in body:raise SystemExit('HTTP check failed '+route)
            if route=='/api/state':
                d=json.loads(body)
                if not (d['demo'] and d['up'] and d['app_revision']=='2.3.4'):raise SystemExit('Invalid demo')
    finally:
        server.shutdown();t.join()
"""
    subprocess.run([sys.executable,'-B','-c',code],cwd=dest,check=True,timeout=15)
    print('B3_HTTP_OK · 已安装程序的模拟网页和状态接口均正常')

def install():
    if os.geteuid()==0 and not os.getenv('B3_INSTALL_TEST'):raise SystemExit('用 Pi 桌面普通用户运行，不要 sudo 装本工具。')
    xdg_data,cfg,_=dirs()
    install_parent=xdg_data/'b3-pi-workbench'
    dest=install_parent/'v2.3.4-desktop'
    for d in (install_parent,cfg,xdg_data/'applications'):d.mkdir(parents=True,exist_ok=True)
    essential=['dashboard.py','wire.py','camera.py','service.py','config.example.json','config_demo.json','README.md',
               'pi_desktop.py','install-desktop.sh','Pi桌面快速开始.md','通讯变更与验收.md']
    essential+=['static/'+n for n in ('index.html','style.css','app.js','scene.svg')]
    files={}
    for name in essential:
        src=HERE/name
        if src.is_symlink() or not src.is_file() or not src.stat().st_size:raise SystemExit(f'安装源缺失或为空 {name}')
        files[name]=src.read_bytes()
    files['installed-version.txt']=b'b3-pi-workbench v2.3.4 desktop\n'
    if dest.is_symlink() or (dest/'static').is_symlink():raise SystemExit('安装目录禁止符号链接')
    if not dest.exists():
        with tempfile.TemporaryDirectory(prefix='b3-stage-',dir=install_parent) as tmp:
            target=Path(tmp)/'complete'
            (target/'static').mkdir(parents=True)
            for name,data in files.items():
                with (target/name).open('wb') as out:
                    out.write(data);out.flush();os.fsync(out.fileno())
            target.rename(dest)
    else:
        for name,data in files.items():
            installed=dest/name
            if installed.is_symlink() or (installed.exists() and (not installed.is_file() or
                    (installed.stat().st_size and installed.read_bytes()!=data))):
                raise SystemExit(f'同版本文件不同，未覆盖 {installed}')
        for name,data in files.items():restore_empty(dest/name,data)
    for name,data in files.items():
        if (dest/name).read_bytes()!=data:raise SystemExit(f'安装校验失败 {name}')
    print(f'B3_FILES_OK · {len(files)} 个文件逐字节验证通过')
    smoke_test(dest)
    cal=cfg/'calibration.json'
    if restore_empty(cal,files['config.example.json']):
        print('使用默认标定，轮驱动确认已关闭。请按实车重新核对 driver_verified。')
    dev=cfg/'devices.json'
    restore_empty(dev,json.dumps({'camera':'/dev/video0','uart':'/dev/ttyAMA0','port':8765},indent=2).encode())
    desktop=desktop_path()
    try:desktop.mkdir(exist_ok=True)
    except OSError:desktop=None
    modes=[('serial','工创 B3 2.3.4 · 仅串口诊断','工创B3_2.3.4_仅串口诊断.desktop'),
           ('demo','工创 B3 2.3.4 · 模拟预览','工创B3_2.3.4_模拟预览.desktop'),
           ('readonly','工创 B3 2.3.4 · 相机和遥测','工创B3_2.3.4_相机和遥测.desktop'),
           ('control','工创 B3 2.3.4 · 台架控制（需确认）','工创B3_2.3.4_台架控制.desktop')]
    for mode,title,short in modes:
        entry=desktop_entry(dest,mode,title)
        for out in (xdg_data/'applications'/f'b3-pi-234-{mode}.desktop', desktop/short if desktop else None):
            if out is None:continue
            try:
                restore_empty(out,entry.encode())
                if out.is_file() and out.read_text(encoding='utf8')==entry:
                    out.chmod(0o700 if desktop and out.parent==desktop else 0o644)
                else:print(f'保留已有图标，未覆盖：{out}')
            except OSError as e:print(f'图标写入失败 {out} {e}')
    if importlib.util.find_spec('cv2') is None:
        print('USB 相机可选依赖未装：sudo apt install python3-opencv；模拟/无相机遥测仍能用。')
    print(f'PI_APP={dest}\nPI_CONFIG={cal}\nPI_DESKTOP={desktop or "仅应用菜单"}\nPI_MENU={xdg_data/"applications"}')
    print('已安装。没有打开网页、串口、相机或控制服务。')
def busy(path):
    return bool(path and Path(path).exists() and shutil.which('fuser') and
                subprocess.run(['fuser','-s',path],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=3).returncode==0)
def launch(mode,no_browser=False):
    from dashboard import Hub,MockBoard,Camera,validated,make_server
    import wire as w
    import socket
    _,cfg,run=dirs()
    if mode=='control':
        if no_browser or not sys.stdin.isatty() or not (os.getenv('DISPLAY') or os.getenv('WAYLAND_DISPLAY')):
            raise SystemExit('真实控制只可在 Pi 的本地图形终端确认启动。')
        print('请架空车轮，确认线路/供电与 F407 v2.3 固件；无需按键授权，按下 SW1 (PD3) 停机，紧急切断动力。')
        if input('确认后输入 CONTROL：').strip()!='CONTROL':return
    if not no_browser and not (os.getenv('DISPLAY') or os.getenv('WAYLAND_DISPLAY')):
        print('当前没有图形会话。请在 Raspberry Pi OS 桌面打开相应图标。')
        return
    cfg.mkdir(parents=True,exist_ok=True);run.mkdir(parents=True,exist_ok=True,mode=0o700)
    dev=json.loads((cfg/'devices.json').read_text(encoding='utf-8-sig')) if (cfg/'devices.json').is_file() else {}
    port=dev.get('port',8765)
    if type(port) is not int or not 1024<=port<=65535:raise SystemExit('devices.json 中端口应为 1024–65535 的整数')
    with ExitStack() as stack:
        lock=stack.enter_context((run/f'{port}.lock').open('a'))
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('该端口已有本工具的一个窗口在运行；请切回原窗口，或按 Ctrl+C 停旧窗口后重新启动。')
            return
        board_error='';camera=None;board=MockBoard() if mode=='demo' else None
        if mode!='demo':
            camera=None if mode=='serial' or (mode=='control' and dev.get('control_camera') is not True) else dev.get('camera','/dev/video0')
            uart=dev.get('uart','/dev/ttyAMA0')
            if not uart and mode in ('control','serial'):raise SystemExit('devices.json 未指定串口')
            if busy(camera):print(f'相机正被程序占用，未抢占：{camera}');camera=None
            if uart:
                try:
                    if busy(uart):raise w.Fault('串口正在使用，未抢占')
                    board=stack.enter_context(w.line(uart))
                except (OSError,w.Fault) as ex:
                    print(f'未打开 UART：{ex}')
                    if mode in ('control','serial'):print('串口不可用，已切换到只读诊断')
                    board_error=str(ex)
        source=HERE/'config_demo.json' if mode=='demo' else (cfg/'calibration.json' if (cfg/'calibration.json').exists() else HERE/'config.example.json')
        state=Hub(board,validated(source),board is not None and mode in ('control','demo'),mode=='demo')
        if board_error:state.mail='未打开 UART：'+board_error
        # Binding must succeed before opening any camera.
        try:server=make_server(port,state,Camera())
        except OSError as e:raise SystemExit(f'本机端口 {port} 无法绑定，未打开浏览器或相机：{e}')
        # Rebuild the handler closure only after securing the socket: stateful camera is shared.
        camera_proxy=server.camera_source if hasattr(server,'camera_source') else None
        if camera_proxy is None:raise SystemExit('启动器需要本包匹配的 dashboard.py')
        cam=Camera(camera,mode=='demo');camera_proxy.sample=cam.sample;camera_proxy.demo=cam.demo
        th=state.spawn()
        with server:
            url=f'http://127.0.0.1:{port}'
            print(f'{url}   {mode}   退出按 Ctrl+C',flush=True)
            if not no_browser:
                timer=threading.Timer(.25,lambda:webbrowser.open(url,new=2));timer.daemon=True;timer.start()
            try:server.serve_forever()
            except KeyboardInterrupt:pass
            finally:
                state.cut.set();cam.done.set();th.join(.75)
                try:state.stop()
                except (OSError,w.Fault) as e:print(e)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(required=True,dest='action');sub.add_parser('install')
    q=sub.add_parser('launch');q.add_argument('--mode',choices=('demo','serial','readonly','control'),default='demo');q.add_argument('--no-browser',action='store_true')
    a=p.parse_args()
    if a.action=='install':install()
    else:
        try:launch(a.mode,a.no_browser)
        except (Exception,SystemExit) as error:
            print(f'上位机启动失败 {error}',file=sys.stderr,flush=True)
            if sys.stdin.isatty() and not a.no_browser:
                try:input('按回车退出')
                except EOFError:pass
            raise SystemExit(1)
