"""Local Windows launcher. User enters any credentials in OpenSSH itself. Never sees passwords."""
from pathlib import Path
import sys,shlex,io,zipfile,os,json,hashlib,subprocess,datetime,statistics
from board_login import HERE,HOST,STAGE,prepare
from heldout import DATA

FILES=['paired_board.py','pi_bench.py','fast_obs.py','variants.py','exact07.py','probe07.py']
REMOTE="""import sys,os,tempfile,zipfile,io,shutil
from pathlib import Path
if b'Raspberry Pi 5' not in Path('/proc/device-tree/model').read_bytes():raise SystemExit('Pi 5 not found.')
avail=int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))
if avail<950000 or shutil.disk_usage(tempfile.gettempdir()).free<32*1024*1024:raise SystemExit('Insufficient headroom, do not continue.')
print('BOARD READY',flush=True)
with tempfile.TemporaryDirectory(prefix='B3_pair_') as d:
    with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read(190000000))) as z:
        for name in ['paired_board.py','pi_bench.py','fast_obs.py','variants.py','exact07.py','probe07.py']:
            (Path(d)/name).write_bytes(z.read(name))
        os.environ.update(OMP_WAIT_POLICY='PASSIVE',YOLO_CONFIG_DIR=d,YOLO_OFFLINE='true')
        os.chdir(d);sys.path.insert(0,d)
        try:
            from probe07 import main
            main(z)
        except BaseException:
            import traceback
            traceback.print_exc(file=sys.stdout)
            raise SystemExit(1)
"""
def payload(full=False):
    prepare();compile(REMOTE,'launcher','exec')
    root=HERE/'reports'/'vision'
    rows=[json.loads(k) for k in (root/'list.jsonl').read_text(encoding='utf8').splitlines()]
    if len(rows)!=2560 or len(set(s['hash'] for s in rows))!=len(rows):raise ValueError('validation count changed')
    val={(DATA/l).resolve() for l in (DATA/'b3_val.txt').read_text(encoding='utf-8-sig').splitlines() if l.strip()}
    if len(val)!=len(rows):raise ValueError('validation split changed')
    auditdir=STAGE/'compare_20261213_223224_196021'
    audit=json.loads((auditdir/'06_wire_audit.json').read_text(encoding='utf8'))
    indices=set(audit['changed']) | {r['i'] for r in audit['rows']+audit['swaps']}
    if not indices or any(n not in range(2560) for n in indices):raise ValueError('invalid subset')
    ref=[json.loads(k) for k in (auditdir/'matched.jsonl').read_text(encoding='utf8').splitlines()]
    if [r['path'] for r in ref]!=[r['path'] for r in rows]:raise ValueError('validation order changed')
    if not full:rows=[rows[i] for i in sorted(indices)]
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',zipfile.ZIP_STORED) as z:
        for name in FILES:
            b=(HERE/name).read_bytes();compile(b,name,'exec');z.writestr(name,b)
        z.writestr('manifest.json',json.dumps([dict(hash=r['hash']) for r in rows]))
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
def aggregate(raw,rows,where,status):
    report={};profiles={};done=False;last={};passed=[]
    for line in raw.read_text(encoding='utf8').splitlines():
        if line.startswith('DONE |'):done=True
        if not line.startswith('{'):continue
        r=json.loads(line)
        if 'stage' in r:last=r
        if 'eligible' in r:passed=r['eligible']
        if 'validation' in r:report=r['validation']
        if 'tag' in r:profiles.setdefault(r['tag'],[]).append(r)
    ok=bool(done and status==0 and report.get('n')==len(rows) and report.get('reports')==len(rows)*6 and
            'base' in profiles and set(profiles)==set(passed) and len(passed)>1 and
            all(len(group)==3 for group in profiles.values()))
    summary=[f'07 台架对照 | 退出码 {status} | 完整结束 {done} | 最后阶段 {last.get("stage")}',
             f'样本 {len(rows)}，'+('完整验证集' if len(rows)==2560 else '06 问题样本定向回归，不等于完整验证集')+'。本次没有部署。']
    if report:
        summary.append(f'旧版快路径差异 {report["old_packet_delta"]}/{report["reports"]}；同分候选帧 {report["tie_frames"]}。')
        for name,v in report['variants'].items():
            summary.append(f'{name}：输入不同 {v["input_delta"]}，框或顺序不同 {v["box_delta_frames"]}，报文不同 {v["packet_delta"]}，危险位不同 {v["danger_delta"]}。')
    result={}
    for name,group in profiles.items():
        if len(group)!=3:continue
        median=statistics.median
        fps=median(x['fps'] for x in group)
        p50,p95=[median(x['read_begin_to_report_ms'][i] for x in group) for i in [0,1]]
        infer=median(x['infer_only_ms'][0] for x in group)
        ok &= all(x['mode']==profiles['base'][0]['mode'] and x['flags']==['0x0','0x0'] and x['frames']==180 for x in group) if 'base' in profiles else False
        result[name]=dict(fps=fps,p50=p50,p95=p95,infer=infer)
        summary.append(f'{name}：中位 {fps:.2f} FPS，读帧到组包 P50/P95 {p50:.2f}/{p95:.2f} ms，纯推理 {infer:.2f} ms；三轮 FPS '+', '.join(str(x['fps']) for x in group))
    if 'base' in result and ok:
        for name,r in result.items():
            if name!='base':summary.append(f'{name} 较原版 {100*(r["fps"]/result["base"]["fps"]-1):+.2f}%，P95 变化 {r["p95"]-result["base"]["p95"]:+.2f} ms。')
    else:summary.append('数据未齐、运行异常或相机/供电条件不一致。不能将此轮作为可比较性能结果。')
    summary.append('不含曝光或实际 UART 时间。即使通过，也不表示已校准、实车验证或切换正式版。')
    (where/'results.json').write_text(json.dumps(dict(valid=ok,done=done,rc=status,verification=report,perf=profiles,summary=result,last=last),indent=2),encoding='utf8')
    (where/'07 结果摘要.txt').write_text('\n'.join(summary),encoding='utf-8-sig')
    print('\n'.join(summary))
    return ok
def main():
    check=sys.argv[1:]==['--check-only']
    mode='Y'
    if not check:
        if not sys.stdin.isatty():raise SystemExit('只能由用户本人在本机 Windows 终端启动')
        print('Y：仅复核 06 有差异的帧，随后 3 轮 USB 测速（约 2 分钟）。')
        print('A：另选全 2,560 张验证图再测速（约 150.75 MB，3–5 分钟）。')
        print('只临时把所选验证图发往自己的直连 Pi 内存，结束释放；不回传相机图片，不打开串口，不改正式版。')
        mode=input('按 Y 或 A 回车继续，其余键退出：').strip().upper()
        if mode not in ('Y','A'):return 0
    rows,stream=payload(mode=='A')
    if check:
        z=zipfile.ZipFile(stream);assert z.testzip() is None;print('本地校验通过；未联网。');return 0
    where=STAGE/('resume07_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));where.mkdir()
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
        print('本机板已确认，开始复核与补测速。结果目录：',where,flush=True)
        try:p.stdin.write(stream.getbuffer());p.stdin.close()
        except BrokenPipeError:pass
        for s in p.stdout:
            line=''.join(c for c in s.decode('utf8','replace').strip() if c.isprintable())
            out.write(line+'\n')
            if not line.startswith('{"sample"'):print(line,flush=True);out.flush()
        status=p.wait()
    (where/'ssh_exit.txt').write_text(str(status),encoding='ascii')
    valid=aggregate(local,rows,where,status)
    print('OpenSSH 结束状态',status,'报告',where,flush=True)
    return status or (0 if valid else 2)
if __name__=='__main__':raise SystemExit(main())
