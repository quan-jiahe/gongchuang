"""Send workspace sources. Only --gate-test runs the separate camera preview."""
import argparse,hashlib,io,shlex,subprocess,zipfile
from pathlib import Path
root=Path(__file__).resolve().parent
bench=root.parent/'装车准备_离线联调/18_树莓派台架上位机'
files=[root/'b3',root/'vision.py',root/'green_demo.py',root/'race_kit.py',root/'calibrate_floor.py',root/'README.md',root/'装车调试与行车记录.md']
files.extend(root/name for name in ('green_samples.py','green50.py','green50.csv','green50_2d.py'))
files.extend(root/name for name in ('green50_rows.csv','green50_repeat.csv','green50_2d.json'))
files.extend(root/name for name in ('green50_blind.py','local_map50.py'))
files.extend(root/name for name in ('pick_camera.py','pick_test.py','pick_pairs.py'))
files.extend(root/name for name in ('black_cv.py','black_cv_weights.npz'))
files.extend(root/name for name in ('black_search.py','black_cv_v2.npz'))
files.extend(root/name for name in ('range_order.py','range_trial.py','camera_calibrate.py','ray_projection.py','pick_plan.py'))
files.extend(root/name for name in ('gate_preview.py','gate_samples.py','gate_map.py','gate_pixels.py','gate_recovery.py','gate_reference.npz','fork_preview.py'))
for folder in ('src','tests'):
    files.extend(x for x in sorted((root/folder).rglob('*')) if x.is_file() and '__pycache__' not in x.parts)
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w') as bundle:
    for path in files:
        if path.is_symlink() or not path.stat().st_size:raise ValueError(path)
        content=path.read_bytes()
        if path.suffix!='.npz':
            content=content.replace(b'\r\n',b'\n')
        if path.suffix=='.py':compile(content,str(path),'exec')
        bundle.writestr(zipfile.ZipInfo(path.relative_to(root).as_posix()),content,
                        compress_type=zipfile.ZIP_DEFLATED)
blob=buf.getvalue()
if len(blob)>1024*1024:raise ValueError('ROS workspace exceeds Pi transfer size limit')
remote="""
import hashlib,io,sys,os,zipfile,tempfile
from pathlib import Path
if b'Raspberry Pi' not in Path('/proc/device-tree/model').read_bytes():raise SystemExit('Wrong host')
data=sys.stdin.buffer.read(1024*1024)
if hashlib.sha256(data).hexdigest()!=sys.argv[1]:raise SystemExit('Transfer error')
root=Path.home()/'b3_ros2_ws'
if root.is_symlink():raise SystemExit('Invalid workspace')
root.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(data)) as bundle:
    for name in bundle.namelist():
        dst=root/name
        if dst.is_symlink() or not dst.resolve().is_relative_to(root):raise SystemExit(name)
        dst.parent.mkdir(parents=True,exist_ok=True)
        content=bundle.read(name)
        with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False) as stage:
            stage.write(content)
            stage.flush()
            os.fsync(stage.fileno())
        Path(stage.name).replace(dst)
        if dst.read_bytes()!=content:raise SystemExit(name)
print('B3_ROS_TRANSFER_OK')
print('Pi terminal: cd ~/b3_ros2_ws && bash b3 build')
"""
compile(remote,'remote','exec')
print('ROS 2 ·',len(files),'files',hashlib.sha256(blob).hexdigest(),flush=True)
parser=argparse.ArgumentParser()
parser.add_argument('--check',action='store_true')
parser.add_argument('--probe',action='store_true')
parser.add_argument('--host',help='Pi IP or hostname')
mode=parser.add_mutually_exclusive_group()
mode.add_argument('--offline',action='store_true',help='只生成树莓派离线安装包')
mode.add_argument('--recover-gate',action='store_true')
mode.add_argument('--gate-test',action='store_true')
args=parser.parse_args()
if args.offline:
    dst=root/'B3-pick-test.zip'
    dst.write_bytes(blob)
    print(dst)
    raise SystemExit(0)
if args.gate_test:
    from gate_test import preview
    if args.check:
        preview(None,None,None,check=True)
if args.check:raise SystemExit(0)

pin='192.168.77.2'
ssh=['ssh.exe','-T','-o','StrictHostKeyChecking=yes','-o','HostKeyAlias='+pin,
     '-o','UserKnownHostsFile=./pi_verified_host.txt','-o','GlobalKnownHostsFile=none',
     '-o','HostKeyAlgorithms=ssh-ed25519','-o','UpdateHostKeys=no']

def choose():
    # Check the pinned key before prompting. A listening port alone is insufficient.
    for host in ([args.host] if args.host else ['192.168.1.11',pin,'192.168.1.7','pi.local']):
        print('检查 SSH',host,flush=True)
        try:
            probe=subprocess.run(ssh+['-v','-o','BatchMode=yes','-o','PreferredAuthentications=none',
                                 '-o','ConnectTimeout=3','pi@'+host,'true'],cwd=bench,
                                 stdin=subprocess.DEVNULL,capture_output=True,timeout=7)
        except subprocess.TimeoutExpired:
            continue
        if b'is known and matches the ED25519 host key' in probe.stderr:
            print('B3_SSH_OK',host,flush=True)
            return host
        if b'Host key verification failed' in probe.stderr:
            print('主机密钥不匹配，已跳过',host)
    raise SystemExit('未找到密钥匹配的树莓派，请核对网络、Pi 地址和 SSH 服务。')

def recover(host):
    from datetime import datetime
    from gate_samples import verify
    desktop=Path.home()/'Desktop'
    destination=desktop if desktop.is_dir() else root
    target=destination/datetime.now().strftime('B3-gate-recovered-%Y%m%d-%H%M%S-%f.zip')
    staging=target.with_suffix('.zip.part')
    print('补取最近有原图的采集目录，请核对下方日期和组数。',flush=True)
    with staging.open('xb') as out:
        result=subprocess.run(ssh+['-o','ConnectTimeout=10','-o','NumberOfPasswordPrompts=2',
                              'pi@'+host,'python3 -'],input=(root/'gate_recovery.py').read_bytes(),
                              stdout=out,cwd=bench)
    if result.returncode:
        staging.unlink()
        if result.returncode==3:
            raise SystemExit('没有已保存的原图。请用 bash b3 gate-map 取图，等 SAVED 再退出。')
        raise SystemExit(f'补取失败，SSH 退出码 {result.returncode}')
    with zipfile.ZipFile(staging) as z:
        if z.testzip() or not any(p.endswith('.png') for p in z.namelist()):
            raise SystemExit(f'文件不完整，请重试。暂存文件 {staging}')
    staging.rename(target)
    print('已保存',target,flush=True)
    try:
        with zipfile.ZipFile(target) as z:
            count=sum(p.endswith('.png') for p in z.namelist())
        if verify(target)!=count:
            raise ValueError('存在未列入清单的原图')
    except (KeyError,ValueError,ImportError) as exc:
        raise SystemExit(f'已保留文件，采集完整性未确认 {exc}')

try:
    host=choose()
    if args.gate_test and not args.probe:
        preview(ssh,bench,host)
    elif args.recover_gate and not args.probe:
        recover(host)
    elif not args.probe:
        result=subprocess.run(ssh+['-o','ConnectTimeout=10','-o','NumberOfPasswordPrompts=2',
                              'pi@'+host,'python3 -c '+shlex.quote(remote)+' '+hashlib.sha256(blob).hexdigest()],
                              input=blob,cwd=bench)
        if result.returncode:
            raise SystemExit(f'{host} 传输未确认，退出码 {result.returncode}，请查看上方 SSH 提示。')
except (OSError,KeyboardInterrupt) as exc:
    raise SystemExit(f'传输中止 {exc}')
