"""Read recent pick-test traces from the pinned Pi. Local OpenSSH handles login."""
from pathlib import Path
import datetime
import shlex
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parent
BENCH=ROOT.parent/'装车准备_离线联调/18_树莓派台架上位机'
REMOTE="""
import sys,zipfile
from pathlib import Path
root=Path.home()/'b3_ros2_ws'
base=root/'records'
runs=sorted((p for p in base.glob('*-pick-*') if p.is_dir() and not p.is_symlink()),reverse=True)
if not runs:
    sys.exit('No pick runs in '+str(base))
with zipfile.ZipFile(sys.stdout.buffer,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for f in ('pick-settings.json','pick_camera.py','pick_test.py','pick_pairs.py',
              'src/b3_robot/b3_robot/pick_trial.py','src/b3_robot/b3_robot/separation.py'):
        p=root/f
        if p.is_file() and not p.is_symlink():
            z.write(p,'current/'+p.name)
    for n,p in enumerate(runs[:6]):
        print('Reading',p.name,file=sys.stderr,flush=True)
        for f in sorted(p.iterdir()):
            if f.is_file() and not f.is_symlink() and f.suffix in ('.csv','.json','.jsonl'):
                z.write(f,p.name+'/'+f.name)
        if n<3 and not (p/'frames').is_symlink():
            for j,f in enumerate(sorted((p/'frames').glob('*'))):
                if (n==0 or j%3==0) and not f.is_symlink() and f.suffix in ('.jpg','.png'):
                    z.write(f,p.name+'/frames/'+f.name,zipfile.ZIP_STORED)
"""
if __name__=='__main__':
    folder=ROOT/'records'/'pick-downloads'
    folder.mkdir(exist_ok=True,parents=True)
    dest=folder/('pick-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+'.zip')
    tmp=dest.with_suffix('.zip.part')
    print('B3 只读下载最近的自主框取记录。请在本窗口输入 Pi 密码，输入时不回显。')
    print(dest)
    args=['ssh.exe','-T','-o','StrictHostKeyChecking=yes','-o','HostKeyAlias=192.168.77.2',
          '-o','UserKnownHostsFile=./pi_verified_host.txt','-o','GlobalKnownHostsFile=none',
          '-o','HostKeyAlgorithms=ssh-ed25519','-o','UpdateHostKeys=no','-o','ConnectTimeout=6',
          'pi@192.168.1.11','python3 -B -c '+shlex.quote(REMOTE)]
    with tmp.open('xb') as out:
        result=subprocess.run(args,cwd=BENCH,stdout=out)
    if result.returncode:
        raise SystemExit(result.returncode)
    with zipfile.ZipFile(tmp) as z:
        bad=z.testzip()
        if bad: raise ValueError(bad)
    tmp.replace(dest)
    print('已下载并校验',dest)
