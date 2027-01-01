"""Create a local-only, versioned snapshot. Does not install anything, connect to the Pi, or bundle user photos."""
from pathlib import Path
import datetime as dt,hashlib,json,zipfile,statistics as st
HERE=Path(__file__).resolve().parent
OUT=HERE/'reports'/'vision'
STAGE=OUT/'pi05'
CODE=('07 树莓派补测速与差异复核.cmd','resume07.py','probe07.py','exact07.py','variants.py','fast_obs.py','pi_bench.py','paired_board.py',
      'board_login.py','board_probe.py','heldout.py','selftest07.py','compare_post.py','wire.py','replay07.py','seal07.py','07 操作说明与06复核.txt')
def sha(x):return hashlib.sha256(x).hexdigest()
def seal(folder):
    doc=json.loads((folder/'results.json').read_text(encoding='utf8'))
    assert doc['done'] and doc['valid'] and doc['rc']==0 and (folder/'ssh_exit.txt').read_text().strip()=='0'
    data=doc['verification'];n=data['n'];perf=doc['perf']
    assert n in (69,2560) and data['reports']==6*n and all(not any(s.values()) for s in data['variants'].values())
    assert set(perf)=={'base','guard_lut','guard_split','original_lut'} and all(len(group)==3 for group in perf.values())
    records=sum(perf.values(),[])
    assert all(row['mode']==[640.,480.,120.,1.,'MJPG'] and row['frames']==180 and row['flags']==['0x0','0x0'] for row in records)
    kind='Y' if n==69 else 'A'
    note=['工创｜Pi 5 视觉离线观测试验快照 '+kind+'｜只供个人本机项目，非部署包。',
          f'来源：{folder.name}。验证图 {n} 张，{data["reports"]} 对报文，旧快流程 {data["old_packet_delta"]} 对不同；新方案输入、框和顺序、完整报文和危险位在本次样本均无差异。',
          ('这是 06 差异帧定向回归，不是全量验收。须原入口另选 A。' if kind=='Y' else '完整 2,560 张回放通过，不等于新赛场或带动力运行验收。'),
          f'镜头模式 640×480 MJPG，USB 驱动标称 120，平均实例/帧 {min(r["mean_instances"] for r in records):.2f}~{max(r["mean_instances"] for r in records):.2f}（各组统计），最高 {max(max(r["temp"]) for r in records):.2f}℃；记录节流位均 0x0。每项 3 组 × 180 个计时帧。',
          '镜头按顺序实测，不是同一批图片逐帧对播。FPS / 从发起读帧到报文完成 P50、P95（ms）各用三轮中位；未计曝光、串口与执行器。']
    for name,group in perf.items():
        med=st.median(x['fps'] for x in group)
        p50,p95=[st.median(x['read_begin_to_report_ms'][i] for x in group) for i in range(2)]
        note.append(f'{name}: {med:.3f} FPS, P50/P95 {p50:.3f}/{p95:.3f} ms，每轮 FPS '+', '.join(f'{x["fps"]:.3f}' for x in group))
    note+=['是否使用：当前仅建议把 guard_split 作为随车静态观察候选。并列分数回原算法，非并列时用 float32 框与 OpenCV NMS；未证明在所有边界条件完全等价。',
           '回退：不复制文件进 vision_final，不修改任何服务。退出本次观测后 Pi 临时脚本自动清理，正式版一直是原版。若现场出错或来源、模型、相机不同，停止本次观察，保留原版并重新校准。不要用未验证候选替代危险/停车判断。',
           '原入口：工创\\装车准备_离线联调\\07 树莓派补测速与差异复核.cmd。留档代码需配合本机 .venv-yolo、验证图清单、06 差异索引和经本人核验的公钥才能复跑，不能解压到空目录当独立程序使用。请勿直接解压覆盖正在使用的文件。',
           '此包没有用户原图、相机图、模型权重、密钥文件、口令、整车代码或 CAD。保留测试源码及本机运行报告；禁止在公网发布。']
    mathpath=OUT/'07_pc_math.json'
    if mathpath.exists():
        test=json.loads(mathpath.read_text(encoding='utf8'))
        note+=['以下为本机现有 NCNN 输出经坐标变换、填充后的数学压力回归，不是 ARM 设备全量验证。']
        for name,data in test['stats'].items():
            v=data['variants']['guard_split']
            note.append(f'{name} : {data["frames"]} 张，guard_split 输入差 {v["input_delta"]}、框顺序或坐标差 {v["box_order_delta_frames"]}、报文差 {v["packet_delta"]}/{data["reports"]}。')
    package=OUT/('07_本机视觉观测留档_'+kind+'_'+folder.name[9:]+'.zip')
    contents={'code/'+name:(HERE/name).read_bytes() for name in CODE}
    contents['先读说明.txt']=('\n'.join(note)).encode('utf-8-sig')
    for name in ('results.json','07 结果摘要.txt','ssh_exit.txt'):
        contents['measured/'+name]=(folder/name).read_bytes()
    if mathpath.exists():contents['offline/'+mathpath.name]=mathpath.read_bytes()
    manifest={name:sha(b) for name,b in contents.items()}
    contents['sha256.json']=json.dumps(manifest,ensure_ascii=False,indent=2).encode('utf8')
    with zipfile.ZipFile(package,'x',compression=zipfile.ZIP_DEFLATED) as f:
        for name,b in contents.items():f.writestr(name,b)
    with zipfile.ZipFile(package) as f:
        assert not f.testzip() and all(sha(f.read(name))==digest for name,digest in manifest.items())
    print(package.name,'verified files',len(contents),'bytes',package.stat().st_size,'sha256',sha(package.read_bytes()))
    print('\n'.join(note[2:9]))
if __name__=='__main__':
    for p in STAGE.glob('resume07_*'):
        if (p/'results.json').exists() and not list(OUT.glob('07_本机视觉观测留档_*_'+p.name[9:]+'.zip')):seal(p)
