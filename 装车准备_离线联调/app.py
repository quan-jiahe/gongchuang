"""Local B3 preflight, closed-loop fixtures, passive log inspector, calibration."""
from pathlib import Path
from datetime import datetime
import argparse,hashlib,sys,subprocess,io,csv,json,unittest,statistics
from wire import report,LegacyReader
from strategy import Match
from calibrate import FILE,problems,measurement,Odometry,wrap16

BASE=Path(__file__).resolve().parent
def record_dir(prefix):
    d=BASE/'reports'/(prefix+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    d.mkdir(parents=True,exist_ok=False);return d
def csvout(file,rows):
    if not rows:return
    with file.open('x',encoding='utf-8-sig',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def config():return json.loads(FILE.read_text(encoding='utf-8-sig'))
def check_files():
    bad=[];missing_legacy=[]
    vision=BASE.parent/'板端与视觉'
    for item in json.loads((BASE/'reports'/'source.json').read_text(encoding='utf-8-sig')):
        rel=Path(item['file'].replace('\\','/'))
        f=(BASE.parent if rel.suffix=='.pdf' else vision)/rel
        # Keep the original manifest intact. If restored, legacy sources must
        # still match their original hashes, never substitute a bench image.
        if rel.parts[0] in ('f407','F407_ULTRA') and not f.exists():
            missing_legacy.append(item['file'])
            continue
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest().upper()!=item['hash']:bad.append(item['file'])
    bench=BASE/'18_树莓派台架上位机'
    for image,expected in (
        (bench/'B3_F407_台架固件_v2.3/dashboard.bin','0391b68aaf51dbc8ed59a30750914d215ce53e135526ff223051986b3eeda0b0'),
        (BASE.parent/'最新原理图.png','dcf9ec6338f4ac7874716f43545accc04f87f6281c06e26b290e11b1f694f689'),
    ):
        if not image.is_file() or hashlib.sha256(image.read_bytes()).hexdigest()!=expected:
            bad.append(str(image))
    return bad,missing_legacy
def audit():
    from fixtures import cases,runner,dumps
    from loopback import exercise
    where=record_dir('联调')
    notes=[]
    def log(s):
        print(s,flush=True);notes.append(s)
        (where/'先看结果.txt').write_text('\n'.join(notes)+'\n',encoding='utf-8-sig')
    log('工创 B3  |  上车前自检     零动力 · 只读旧工程 · 不开摄像头/串口')
    log('报告目录：'+str(where))
    bad,missing_legacy=check_files()
    log('现有源文件、模型、赛规与台架镜像：'+('哈希一致' if not bad else '变动或缺少 '+str(bad)))
    if missing_legacy:
        log('历史目标（不参与现版构建）缺少或已退役： '+', '.join(missing_legacy))
    success=not bool(bad)
    for folder,title in [('tests','新增联调'),('reference','原视觉与协议')]:
        stream=io.StringIO()
        source=BASE/folder if folder=='tests' else BASE.parent/'板端与视觉'
        suite=unittest.TestLoader().discover(str(source),pattern="test_*.py")
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
        (where/(folder+'.txt')).write_text(stream.getvalue(),encoding='utf8')
        success=success and result.wasSuccessful() and result.testsRun>0
        log(f'{title}：{result.testsRun} 项，失败 {len(result.failures)}，错误 {len(result.errors)}，跳过 {len(result.skipped)}')
    results=[]
    for key,rows in cases():
        act=runner(rows)
        good=key.startswith('team');end=act[-1]
        passed=(end.estimate==40 and end.confirmed==5 and not end.first) if good else (end.first and not end.estimate)
        passed=passed and all(q.outputs==(0,0,0) for q in act)
        results.append({'用例':key,'符合预期':passed,'结尾阶段':end.phase,'原因':end.why,'首趟仍锁定':end.first,'合成见证目标数':end.confirmed})
        success &= passed
        if key=='team1_start1':csvout(where/'首趟到后续趟逐帧.csv',[d.dict() for d in act])
    csvout(where/'20组回放.csv',results)
    log(f'规则流程与故障回放：{sum(q["符合预期"] for q in results)}/{len(results)}（8 组正例，12 组反例）')
    feedback=[]
    for team,spawn,fault in [(a,b,None) for a in (1,2) for b in range(1,5)]+[(2,3,f) for f in ('half','danger','hidden')]:
        rows,state=exercise(team,spawn,fault)
        if team==1 and spawn==1:
            (where/'闭环样例.jsonl').write_text(dumps(rows),encoding='utf8')
            csvout(where/'闭环决策.csv',[d.dict() for d in state])
        e=state[-1]
        passed=bool(e.confirmed==1 and not e.first) if not fault else bool(e.first and e.phase=='LOCK')
        success &= passed
        feedback.append(dict(team=team,spawn=spawn,fault=fault,frames=len(rows),result=e.why,expected=passed))
    csvout(where/'图像反馈.csv',feedback)
    log(f'图像反馈：{sum(q["expected"] for q in feedback)}/11，合成检测框与见证；不代表实车或现场成绩。')
    visual=json.loads((BASE/'reports'/'vision_sample.json').read_text(encoding='utf8'))
    log(f'已存本机 NCNN 480×320 抽检：{visual["images"]} 张，{visual["reports"]}。不是 Pi 实测或精度。')
    fw=(BASE/'firmware'/'build'/'diagnostic.bin')
    built=(BASE/'reports'/'cross_build.txt').read_text(encoding='utf8')
    ok=fw.is_file() and hashlib.sha256(fw.read_bytes()).hexdigest()==built.split()[-1]
    success &= ok
    log('F407 无动力诊断：'+('交叉编译产物哈希一致；本次不烧录' if ok else '缺失或哈希变化'))
    missing=problems(config())
    log(f'实车：禁止驱动。待实测/复核 {len(missing)} 项。即使填完，本包也不提供发车固件。')
    (where/'待填项.txt').write_text('\n'.join(missing),encoding='utf-8-sig')
    log('离线自检（不含缺失的旧固件）：'+('通过' if success else '未通过，请查看本次报告目录'))
    return 0 if success else 1

def replay(path,fixture):
    from fixtures import runner
    rows=[json.loads(q) for q in path.read_text(encoding='utf-8-sig').splitlines() if q.strip()]
    if not rows:raise ValueError('记录为空')
    dest=record_dir('回放')
    if fixture:
        state=runner(rows)
        csvout(dest/'模拟决策.csv',[s.dict() for s in state])
        print('仅模拟记录：',state[-1]);print(dest);return
    c=config();bad=problems(c)
    try:od=Odometry(c)
    except ValueError:od=None
    prev=None;times=[];table=[];odom=[];faults=0;last_tm=None
    for j,f in enumerate(rows):
        try:
            m,r=report(bytes.fromhex(f['hex']),f['mode'])
            now=f['ms'];age=now-f['capture_ms']
            if not (type(now)==type(f['capture_ms'])==type(f['seq'])==int and 0<=f['seq']<=65535 and now>=0):raise ValueError('时间或序号不合法')
            dt=now-prev['ms'] if prev is not None else None
            reason=[]
            if age<0 or age>=200:reason.append('图像过期')
            if dt is not None:
                if dt<=0 or dt>=160:reason.append('断流或乱序')
                if (f['seq']-prev['seq'])%65536!=1:reason.append('序号不连续')
                if f['capture_ms']<=prev['capture_ms']:reason.append('旧图像')
            if r.danger:reason.append('危险目标')
            if not f.get('confident') or len(f.get('load') or '')!=r.in_box:reason.append('载荷未知')
            if r.target==0:reason.append('无可用目标')
            tele=f.get('telemetry')
            if tele and tele['status']&~16:reason.append('板端诊断异常')
            if tele and last_tm!=tele['board_ms']:
                enc=dict(board_ms=tele['board_ms'],left=tele['left'],right=tele['right'],status=tele['status'],key=tele['keys'],x_mm='',y_mm='',yaw_rad='')
                if od is not None:
                    try:enc['x_mm'],enc['y_mm'],enc['yaw_rad']=od.step(tele['board_ms'],tele['left'],tele['right'])
                    except ValueError:reason.append('计数跳变或丢包，停止积分');od=None
                odom.append(enc);last_tm=tele['board_ms']
            times.append(age);prev=f
        except (TypeError,ValueError,KeyError) as ex:raise ValueError(f'第 {j+1} 行：{ex}') from None
        faults+=bool(reason)
        table.append(dict(seq=f['seq'],ms=now,age_ms=age,gap_ms=dt,mode=int(m),target=int(r.target),x=r.x_error,y=r.y_pos,count=r.in_box,danger=int(r.danger),note='；'.join(reason)))
    csvout(dest/'帧质量.csv',table);csvout(dest/'编码器记录.csv',odom)
    print(f'只读 {len(table)} 帧，注意 {faults} 帧，处理时延中位 {statistics.median(times):.1f} ms，最大 {max(times)} ms；该时延不含曝光与 USB 队列。')
    if any(r.get('fixture') for r in rows):print('这是合成数据，不代表实测。')
    if not bad and all('fixture' in r and not r['fixture'] for r in rows) and any(r.get('start') for r in rows):
        state=runner(rows,c);csvout(dest/'审查决策.csv',[s.dict() for s in state])
        print('仅外部复核数据允许审查决策；无驱动输出。',state[-1])
    else:print('无完整实测配置、已复核证据或开始信号，未作送达判定。')
    print(dest)

def main():
    cli=argparse.ArgumentParser(description='B3 工创 · 仅离线')
    sub=cli.add_subparsers(dest='op')
    sub.add_parser('check')
    p=sub.add_parser('replay');p.add_argument('file',type=Path);p.add_argument('--fixture',action='store_true')
    p=sub.add_parser('uart');p.add_argument('file',type=Path)
    p=sub.add_parser('measure');p.add_argument('data',type=float,nargs=5,metavar='VALUE')
    a=cli.parse_args()
    if a.op in ('check',None):return audit()
    if a.op=='replay':replay(a.file,a.fixture)
    if a.op=='uart':
        r=LegacyReader();data=bytes.fromhex(a.file.read_text(encoding='utf-8-sig'));packets=list(r.feed(data))
        print('有效的原协议报告',len(packets),'候选损坏帧',r.bad,'尾端不完整字节',len(r.buf),'无法证明送达。')
    if a.op=='measure':print(json.dumps(measurement(*a.data),ensure_ascii=False,indent=2))
    return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,KeyError,TypeError,OSError,ImportError) as e:
        print('未通过，保持无动力：',e,file=sys.stderr);raise SystemExit(2)
