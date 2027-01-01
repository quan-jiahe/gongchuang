"""Install only the audited Pi desktop files. No device or actuator access."""
import argparse
import base64
import hashlib
import io
import json
from datetime import datetime
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parent
APP=ROOT/'01_Pi上位机_2.3.4_完整程序'
FP='pd8EoE8my3iCcezmU+VC8ql82ZVvZklfCMxmVOBPRMU'
ADDR='pi@192.168.77.2'
FILES=('dashboard.py','wire.py','camera.py','service.py','config.example.json','config_demo.json',
       'README.md','pi_desktop.py','install-desktop.sh','Pi桌面快速开始.md','通讯变更与验收.md',
       'static/index.html','static/app.js','static/scene.svg','static/style.css')
SHA='0a0db0e326d8836eb3ca159f09a80fc1c9238ae1ebe888a56b2774f5eff946ce'

def package():
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        for name in FILES:
            item=APP/name
            if item.is_symlink() or not item.stat().st_size or not item.resolve().is_relative_to(APP):raise ValueError(name)
            entry=zipfile.ZipInfo(name)
            entry.create_system=3
            entry.external_attr=0o100644<<16
            z.writestr(entry,item.read_bytes())
    return buf.getvalue()

REMOTE="""
import hashlib,io,os,pwd,subprocess,sys,tempfile,zipfile
from pathlib import Path
if pwd.getpwuid(os.getuid()).pw_name!='pi':raise SystemExit('Wrong remote user')
if b'Raspberry Pi' not in Path('/proc/device-tree/model').read_bytes():raise SystemExit('Not a Pi')
blob=sys.stdin.buffer.read(1024*1024)
if hashlib.sha256(blob).hexdigest()!=sys.argv[1]:raise SystemExit('Checksum mismatch')
with tempfile.TemporaryDirectory(prefix='b3-install-') as tmp:
    with zipfile.ZipFile(io.BytesIO(blob)) as z:z.extractall(tmp)
    result=subprocess.run(['bash','install-desktop.sh'],cwd=tmp,check=True,stdout=subprocess.PIPE)
    sys.stdout.buffer.write(result.stdout);sys.stdout.buffer.flush()
    if b'B3_HTTP_OK' not in result.stdout or b'B3_FILES_OK' not in result.stdout:raise SystemExit('Missing install validation')
print('PI_INSTALL_VERIFIED')
"""

# Observe the already-running local service only. Never open /dev/tty*, start
# a second server, access camera images, or transmit bench commands.
PROBE=r"""
import http.client,json,os,re,subprocess,time
from pathlib import Path
if b'Raspberry Pi' not in Path('/proc/device-tree/model').read_bytes():raise SystemExit('Not a Pi')
cfg=Path.home()/'.config/b3-pi-workbench/devices.json'
devices=json.loads(cfg.read_text(encoding='utf-8-sig')) if cfg.is_file() else {}
port=devices.get('port',8765)
if type(port)!=int or not 1024<=port<=65535:raise SystemExit('Invalid port')
uart=devices.get('uart','/dev/ttyAMA0')
real=os.path.realpath(uart) if isinstance(uart,str) else None
def command(*args):
    try:
        r=subprocess.run(args,capture_output=True,text=True,timeout=3)
        return dict(rc=r.returncode,out=(r.stdout+r.stderr).strip()[:500])
    except (OSError,subprocess.TimeoutExpired) as e:return dict(error=str(e))
def sample():
    out=dict(unix_s=time.time(),power=command('vcgencmd','get_throttled'))
    conn=http.client.HTTPConnection('127.0.0.1',port,timeout=2)
    try:
        conn.request('GET','/api/state')
        res=conn.getresponse()
        if res.status!=200:raise ValueError('HTTP '+str(res.status))
        state=json.loads(res.read(131072))
        if not isinstance(state,dict):raise ValueError('Unexpected local service')
        keys=('app_revision','up','fw','phase_label','demo','link_state','age','msg','aux_msg',
              'serial_stats','link_events','mcu','mcu_age_ms','sw1_down','camera_label')
        out['state']={k:state[k] for k in keys if k in state}
    except (ValueError,OSError,http.client.HTTPException) as e:out['web_error']=str(e)
    finally:conn.close()
    return out
info=dict(port=port,uart=uart,real=real,serial0=os.path.realpath('/dev/serial0'),
          pins=command('pinctrl','get','14-15'),consoles=Path('/proc/consoles').read_text(),
          installed=sorted(p.name for p in (Path.home()/'.local/share/b3-pi-workbench').glob('v*-desktop')))
if real and re.fullmatch(r'/dev/(ttyAMA|ttyACM|ttyUSB|ttyS)[0-9]+',real):
    info.update(getty=command('systemctl','is-active','serial-getty@'+Path(real).name+'.service'),
                in_use=command('fuser','-v',real))
info['samples']=[sample()]
if 'state' in info['samples'][0]:
    for i in range(10):
        time.sleep(1)
        info['samples'].append(sample())
print('B3_PROBE_JSON='+json.dumps(info,ensure_ascii=True),flush=True)
"""

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    p.add_argument('--diagnose',action='store_true',help='only inspect pinmux, power and current web telemetry')
    a=p.parse_args()
    key=(ROOT/'pi_verified_host.txt').read_text(encoding='ascii').split()
    if len(key)!=3 or key[:2]!=['192.168.77.2','ssh-ed25519']:
        raise SystemExit('Pi 的本地固定公钥文件不符')
    fp=base64.b64encode(hashlib.sha256(base64.b64decode(key[2],validate=True)).digest()).decode().rstrip('=')
    if fp!=FP:raise SystemExit('固定主机指纹不符，不连接')
    blob=package()
    if hashlib.sha256(blob).hexdigest()!=SHA:raise SystemExit('安装源文件校验不符，请核实修改')
    ssh=shutil.which('ssh.exe')
    if not ssh:raise SystemExit('缺少 Windows OpenSSH Client，可改用 Pi 本地安装')
    compile(REMOTE,'install','exec');compile(PROBE,'probe','exec')
    print('2.3.4 固定公钥和安装内容校验通过。'+('只读诊断，不安装、不开设备。' if a.diagnose else '仅安装，不启动设备。'),flush=True)
    if a.check:return
    if not sys.stdin.isatty():raise SystemExit('在本地交互窗口中双击安装')
    opts=['-T','-o','ConnectTimeout=8','-o','StrictHostKeyChecking=yes','-o','HostKeyAlgorithms=ssh-ed25519',
          '-o','UserKnownHostsFile=./pi_verified_host.txt','-o','NumberOfPasswordPrompts=2']
    print('如需密码，仅在 OpenSSH 提示时输入。',flush=True)
    if a.diagnose:
        remote="exec("+repr(PROBE)+")"
        data=subprocess.check_output([ssh,*opts,ADDR,'python3 -c '+shlex.quote(remote)],cwd=ROOT)
        lines=[x for x in data.splitlines() if x.startswith(b'B3_PROBE_JSON=')]
        if len(lines)!=1:raise ValueError('诊断返回格式异常')
        report=json.loads(lines[0].split(b'=',1)[1])
        folder=ROOT.parent/'reports'
        folder.mkdir(exist_ok=True)
        out=folder/('Pi串口诊断_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json')
        with out.open('x',encoding='utf8') as handle:
            json.dump(report,handle,ensure_ascii=False,indent=2)
        print('诊断已保存：',out,flush=True)
        print('未访问串口；若 web_error 非空，请在上位机运行期间复测。')
        return
    remote="exec("+repr(REMOTE)+")"
    subprocess.run([ssh,*opts,ADDR,'python3 -c '+shlex.quote(remote)+' '+SHA],cwd=ROOT,input=blob,check=True)
if __name__=='__main__':
    try:main()
    except (OSError,ValueError,subprocess.CalledProcessError,KeyboardInterrupt) as e:raise SystemExit(f'未确认完成：{e}')
