"""Local Windows launcher. User enters any credentials in OpenSSH itself. Never sees passwords."""
from pathlib import Path
import sys,shlex,io,zipfile,os,json,hashlib,subprocess,datetime,statistics
from board_login import HERE,HOST,STAGE,prepare
from heldout import DATA
from summary09 import aggregate
from model09 import derive
FILES=['paired_board.py','pi_bench.py','fast_obs.py','variants.py','model09.py','split320.py','board09.py']
REMOTE="""import sys,os,tempfile,zipfile,io,shutil
from pathlib import Path
if b'Raspberry Pi 5' not in Path('/proc/device-tree/model').read_bytes():raise SystemExit('Pi 5 not found.')
avail=int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))
if avail<950000 or shutil.disk_usage(tempfile.gettempdir()).free<32*1024*1024:raise SystemExit('Insufficient headroom, do not continue.')
print('BOARD READY',flush=True)
with tempfile.TemporaryDirectory(prefix='B3_pair_') as d:
    with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read(190000000))) as z:
        for name in ['paired_board.py','pi_bench.py','fast_obs.py','variants.py','model09.py','split320.py','board09.py']:
            (Path(d)/name).write_bytes(z.read(name))
        os.environ.update(OMP_WAIT_POLICY='PASSIVE',YOLO_CONFIG_DIR=d,YOLO_OFFLINE='true')
        os.chdir(d);sys.path.insert(0,d)
        try:
            from board09 import main
            main(z)
        except BaseException:
            import traceback
            traceback.print_exc(file=sys.stdout)
            raise SystemExit(1)
"""
def payload():
    prepare();compile(REMOTE,'launcher','exec')
    evidence=derive(DATA.parent/'runs/b3_arm_yolo26n_480')[2]
    if evidence['arm320']!='e2a6127ba0f127e0c54eb4039468d660902a00656595ae7da23cff47a72a0558':raise ValueError('320 verification failed')
    print('已校验 208 组权重字节，480 原始容器回编一致。')
    root=HERE/'reports'/'vision'
    split=json.loads((root/'split.json').read_text(encoding='utf8'))
    if split['kept']!=2560 or split['shared_clips'] or split['names_intersect']:raise ValueError('split mismatch')
    rows=[json.loads(k) for k in (root/'list.jsonl').read_text(encoding='utf8').splitlines()]
    if len(rows)!=2560 or len(set(s['hash'] for s in rows))!=len(rows):raise ValueError('validation count changed')
    val={(DATA/l).resolve() for l in (DATA/'b3_val.txt').read_text(encoding='utf-8-sig').splitlines() if l.strip()}
    if len(val)!=len(rows):raise ValueError('validation split changed')
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',zipfile.ZIP_STORED) as z:
        for name in FILES:
            b=(HERE/name).read_bytes();compile(b,name,'exec');z.writestr(name,b)
        z.writestr('set.json',json.dumps([dict(hash=r['hash']) for r in rows]))
        for j,r in enumerate(rows):
            file=(DATA/r['path']).resolve()
            if file not in val or not file.is_relative_to(DATA/'images') or file.suffix.lower()!='.jpg':raise ValueError('unexpected image')
            b=file.read_bytes()
            if hashlib.sha256(b).hexdigest()!=r['hash']:raise ValueError('validation frame changed')
            z.writestr(f'i/{j}.jpg',b)
            if j%512==511:print(f'本机核图 {j+1}/{len(rows)}',flush=True)
    if out.tell()>=185000000:raise ValueError('budget exceeded')
    print(f'已核对 {len(rows)} 张，临时数据 {out.tell()/1e6:.2f} MB。',flush=True)
    return rows,out
def main():
    check=sys.argv[1:]==['--check-only']
    if not check:
        if not sys.stdin.isatty():raise SystemExit('只能由用户本人在本机 Windows 终端启动')
        print('09｜同一树莓派、同一 ARM 权重。先跑两种尺寸各 2,560 张，再测 USB。保持镜头场景、光照和物块不动。')
        print('本次仅通过直连网线向已核验的自有 Pi 临时发送 2,560 张原验证图（约 150 MB），不传互联网。')
        print('Pi 在内存解压图，临时脚本与 320 模型退出即清理；不触碰串口、车轮或正式版。当前窗口不要中途关闭。')
        if input('同意并继续请按 Y 回车，否则直接回车退出：').strip().upper()!='Y':return 0
    rows,stream=payload()
    if check:
        z=zipfile.ZipFile(stream);assert z.testzip() is None;print('本地校验通过；未联网。');return 0
    where=STAGE/('sizes09_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));where.mkdir()
    local=where/'board.log'
    ssh=Path(os.environ['SystemRoot'])/'System32'/'OpenSSH'/'ssh.exe'
    opts=['StrictHostKeyChecking=yes','HostKeyAlgorithms=ssh-ed25519','UserKnownHostsFile=direct_pi_ed25519.pub',
          'UpdateHostKeys=no','ClearAllForwardings=yes','ForwardAgent=no','ConnectionAttempts=1',
          'ConnectTimeout=8','ServerAliveInterval=10','NumberOfPasswordPrompts=1']
    args=[str(ssh),'-T']+[x for s in opts for x in ('-o',s)]+['pi@'+HOST,'~/b3_rescue/venv/bin/python -B -u -c '+shlex.quote(REMOTE)]
    print('等待 OpenSSH。若有 password 提示，只在此处输入，不显示字符。',flush=True)
    with local.open('x',encoding='utf8') as out,subprocess.Popen(args,cwd=STAGE,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        line=p.stdout.readline()
        if line.strip()!=b'BOARD READY':
            p.stdin.close();print('未完成身份或资源复核，未传图。');rc=p.wait();(where/'ssh_exit.txt').write_text(str(rc));return rc or 1
        print('本机板已确认，开始本次对照，约 4–7 分钟。结果目录：',where,flush=True)
        try:p.stdin.write(stream.getbuffer());p.stdin.close()
        except BrokenPipeError:pass
        for s in p.stdout:
            line=''.join(c for c in s.decode('utf8','replace').strip() if c.isprintable())
            out.write(line+'\n')
            if not line.startswith('{"sample"'):print(line,flush=True);out.flush()
        status=p.wait()
    (where/'ssh_exit.txt').write_text(str(status),encoding='ascii')
    ok=aggregate(local,rows,where,status)
    print('OpenSSH 结束状态',status,'报告',where,flush=True)
    return status or (0 if ok else 2)
if __name__=='__main__':raise SystemExit(main())
