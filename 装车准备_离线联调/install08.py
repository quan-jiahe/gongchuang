"""Owner-run OpenSSH launcher. Never read passwords; no stdin credential piping."""
import sys,subprocess,shlex,os,json,io,zipfile,datetime
from pathlib import Path
from board_login import STAGE,HOST,prepare
from guard08_build import HERE,make,sha
REMOTE="""import zipfile,io,sys,os,tempfile,shutil,traceback
from pathlib import Path
if b'Raspberry Pi 5' not in Path('/proc/device-tree/model').read_bytes():raise SystemExit('not a Pi 5')
if shutil.disk_usage(Path.home()).free<32*1024*1024:raise SystemExit('insufficient space')
with tempfile.TemporaryDirectory(prefix='b3_guard08_') as d:
    try:
        with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read(512000))) as z:
            for f in ['deploy08.py','dryrun08.py']:
                (Path(d)/f).write_bytes(z.read(f))
            sys.path.insert(0,d)
            from deploy08 import main
            main(z,'ACTION08')
    except BaseException:
        traceback.print_exc(file=sys.stdout)
        raise SystemExit(1)
"""
def payload():
    prepare();items=make();buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for name,b in items.items():z.writestr(name,b)
    if buf.tell()>500000 or zipfile.ZipFile(buf).testzip() is not None:raise ValueError('invalid payload')
    compile(REMOTE,'remote','exec')
    import deploy08
    compile(deploy08.change(items['ref/rescue_vision.py'],items['fragment.txt']),'candidate','exec')
    compile(deploy08.change(items['ref/pre_demo01.py'],items['fragment.txt']),'candidate_legacy','exec')
    return buf.getvalue()
def main():
    data=payload()
    if sys.argv[1:]==['--check-only']:
        print('原版、07 A 留档、候选语法与指纹记录通过；未联网。');return 0
    if sys.argv[1:] or not sys.stdin.isatty():raise SystemExit('请直接双击，不要把口令通过参数或管道传入。')
    print('08.1｜已核对旧版 SHA-256，仅更新直连 Pi 的 480 ARM 视觉预后处理，其他配置不改。请断开车动力，关闭相机预览。')
    print('Y = 备份后上板，USB 前后两次只读验证，失败自动还原。R = 恢复备份原版。其余退出。')
    print('不运行有串口输出的入口，不启动后台服务，不烧录。等结束后再关窗口。')
    choice=input('请选择 Y / R，再回车：').strip().upper()
    if choice not in ('Y','R'):return 0
    ssh=Path(os.environ['SystemRoot'])/'System32'/'OpenSSH'/'ssh.exe'
    opts=['StrictHostKeyChecking=yes','UserKnownHostsFile=direct_pi_ed25519.pub','HostKeyAlgorithms=ssh-ed25519',
          'KexAlgorithms=curve25519-sha256','UpdateHostKeys=no','ForwardAgent=no','ClearAllForwardings=yes','ConnectionAttempts=1',
          'ConnectTimeout=8','ServerAliveInterval=10','NumberOfPasswordPrompts=1']
    cmd=[str(ssh),'-T']+['-o'+o for o in opts]+['pi@'+HOST,'python3 -B -u -c '+shlex.quote(REMOTE.replace('ACTION08',choice))]
    folder=STAGE/('deploy08_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));folder.mkdir()
    print('只在接下来的 OpenSSH 提示中输入密码。结果目录：',folder,flush=True)
    rows=[]
    with (folder/'board.log').open('x',encoding='utf8') as log,subprocess.Popen(cmd,cwd=STAGE,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        try:p.stdin.write(data);p.stdin.close()
        except BrokenPipeError:pass
        for b in p.stdout:
            line=''.join(c for c in b.decode('utf8','replace').strip() if c.isprintable())
            print(line,flush=True);log.write(line+'\n');log.flush()
            if line.startswith('{'):
                try:rows.append(json.loads(line))
                except ValueError:pass
        rc=p.wait()
    end=rows[-1].get('stage') if rows else None
    ok=rc==0 and end in (('installed','already_installed') if choice=='Y' else ('restored','already_original'))
    (folder/'status.json').write_text(json.dumps(dict(action=choice,rc=rc,confirmed=ok,stage=end,events=rows),indent=2),encoding='utf8')
    if ok:print('提速版上板完成，未启动车辆。' if choice=='Y' else '已还原原版。')
    else:print('未确认成功，不要开车。请保留本次窗口和日志。')
    return rc or (0 if ok else 2)
if __name__=='__main__':raise SystemExit(main())