"""Native OpenSSH asks in the Windows console only. No password input handled here."""
from pathlib import Path
import io,zipfile,os,base64,hashlib,subprocess,sys,datetime,json,re,statistics,shlex
HERE=Path(__file__).resolve().parent
STAGE=HERE/'reports'/'vision'/'pi05'
HOST='192.168.77.2'
PIN='SHA256:pd8EoE8my3iCcezmU+VC8ql82ZVvZklfCMxmVOBPRMU'
MODULES=['board_probe.py','pi_bench.py','fast_obs.py']
REMOTE="""import sys,os,tempfile,zipfile,io,subprocess
from pathlib import Path
with tempfile.TemporaryDirectory(prefix='B3_observe_') as d:
    z=zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read()))
    assert z.namelist()==['board_probe.py','pi_bench.py','fast_obs.py']
    for name in z.namelist():
        (Path(d)/name).write_bytes(z.read(name))
    p=subprocess.run([sys.executable,'-B','-u','board_probe.py'],cwd=d,stdin=subprocess.DEVNULL)
    sys.exit(p.returncode)
"""
def prepare():
    r=(STAGE/'direct_pi_ed25519.pub').read_text(encoding='ascii').strip().split()
    if len(r)!=3 or r[:2]!=[HOST,'ssh-ed25519']:raise ValueError('主机记录异常，停止。')
    fp='SHA256:'+base64.b64encode(hashlib.sha256(base64.b64decode(r[2],validate=True)).digest()).decode().rstrip('=')
    if fp!=PIN:raise ValueError('指纹不一致，停止。')
    payload=io.BytesIO()
    with zipfile.ZipFile(payload,'w',zipfile.ZIP_DEFLATED) as z:
        for s in MODULES:
            data=(HERE/s).read_bytes();compile(data,s,'exec');z.writestr(s,data)
    assert not zipfile.ZipFile(payload).testzip();compile(REMOTE,'board-run','exec')
    return payload.getvalue()
def main():
    data=prepare()
    if sys.argv[1:]==['--check-only']:
        print('公钥与临时脚本包检查通过；未联网。');return 0
    who=sys.argv[1] if len(sys.argv)>1 else 'pi'
    if not re.fullmatch('[a-z_][a-z0-9_-]{0,30}',who):raise SystemExit('只可提供用户名，请勿向脚本传密码。')
    if not sys.stdin.isatty():raise SystemExit('请从本机 Windows 终端打开，不支持管道口令。')
    ssh=Path(os.environ['SystemRoot'])/'System32'/'OpenSSH'/'ssh.exe'
    options=['StrictHostKeyChecking=yes','HostKeyAlgorithms=ssh-ed25519','UserKnownHostsFile=direct_pi_ed25519.pub',
             'ForwardAgent=no','UpdateHostKeys=no','ConnectTimeout=6','ServerAliveInterval=10','NumberOfPasswordPrompts=1',
             'ClearAllForwardings=yes','ConnectionAttempts=1']
    remote='python3 -B -c '+shlex.quote(REMOTE)
    work=[str(ssh),'-T']+[x for opt in options for x in ('-o',opt)]+[who+'@'+HOST,remote]
    print('正在核验树莓派，若 OpenSSH 提示 password:，只在当前窗口输入，键入时不显示。')
    print('测试约 1–3 分钟，摄像头被占用会退出。只接收性能数字，不传相机原图。',flush=True)
    path=STAGE/('run_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.log')
    # stderr belongs to the user's Windows console; never capture authentication prompts.
    with path.open('x',encoding='utf8') as out,subprocess.Popen(work,cwd=STAGE,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        try:p.stdin.write(data);p.stdin.close()
        except BrokenPipeError:pass
        for raw in p.stdout:
            line=raw.decode('utf-8','replace').strip()
            clean=''.join(c for c in line if c.isprintable())
            print(clean,flush=True);out.write(clean+'\n');out.flush()
        rc=p.wait()
    print('成功。' if rc==0 else '未完成，不会自动重试。','报告：',path)
    return rc
if __name__=='__main__':raise SystemExit(main())
