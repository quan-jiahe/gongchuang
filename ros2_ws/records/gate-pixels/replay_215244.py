"""Re-evaluate gate-map on the 215244 original frames and archived detector output."""
import csv
import json
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from gate_map import builtin, GatePreview, paint_guidance
from gate_samples import verify

NAME='B3-gate-20261231-215244-247925.zip'
SCENES=['门已放下，空框','门已放下，绿块在门外','开门，绿块尚远',
        '开门，偏左单绿','落门后单绿','开门，前后双绿紧贴']


def run(path):
    cv2.setNumThreads(1)
    assert path.name==NAME and verify(path)==606
    target=HERE/'215244'
    target.mkdir(exist_ok=True)
    pocket=builtin()
    preview=GatePreview(pocket.observe)
    rows=[]
    overview=[]
    triggers=[]
    fps=[]
    with zipfile.ZipFile(path) as z:
        session=json.loads(z.read('session.json'))
        assert session['h2_target']==0 and len(session['takes'])==6
        for number,summary in enumerate(session['takes'],1):
            directory=summary['name']+'/'
            take=json.loads(z.read(directory+'take.json'))
            assert take['complete'] and take['mode']=='event'
            frames=take['frames']
            fps.append(take['read_fps'])
            results=[]
            for j,f in enumerate(frames):
                data=z.read(directory+f['file'])
                image=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
                stamp=f['read_ns']/1e9
                old=f['gate']
                # No stored update timestamp. Reuse recorded read and inference times.
                obs=preview.update(image,f['boxes'],stamp,stamp+f['inference_ms']/1000)
                results.append(obs)
                guide=obs.get('guidance') or {}
                aim=guide.get('aim')
                if guide.get('mode') in ('FORK','V'):
                    # Only scene 6 has a touching pair. The near cube is on the left.
                    assert number==6 and not obs['ready'] and obs['pose']=='open'
                    assert (guide['mode'],guide['fork'],guide['direction'])==('FORK','left','right')
                    assert 100<=aim[0]<=220 and 270<=aim[1]<480, (j,guide)
                else:
                    assert not aim and not guide.get('direction')
                row=dict(take=number,frame=j,dt_ms=round(f['dt_ms'],2),
                         original=old['reason'],original_ready=old['ready'],
                         **{k:obs.get(k) for k in ('pose','pocket','reason','ready','locked',
                             'bottom_y','foot_y','bright_px','green_px','rear_px','foreign_px')},
                         guidance=guide.get('mode'),fork=guide.get('fork'),direction=guide.get('direction'),
                         aim_x=aim[0] if aim else None,aim_y=aim[1] if aim else None,
                         guidance_reason=guide.get('reason'))
                rows.append(row)
                if f['dt_ms']==0:
                    name=f'{number:02d}.png'
                    (target/name).write_bytes(data)
                    triggers.append((name,row))
                    if number==6:
                        assert guide.get('mode')=='FORK'
                        view=image.copy()
                        pocket.draw(view,obs['pose'])
                        paint_guidance(view,guide)
                        ok,encoded=cv2.imencode('.png',view)
                        assert ok
                        (target/'06-guidance.png').write_bytes(encoded.tobytes())
            triggered=triggers[-1][1]
            good=sum(o['ready'] for o in results)
            if number==4:
                assert triggered['ready'] and good>0
            else:
                assert good==0
            if number==5:
                assert triggered['pose']=='down' and triggered['reason']=='GREEN INSIDE'
            if number==6:
                assert all(o['pocket']=='MULTIPLE' for o in results)
            overview.append(f"| {number} | {SCENES[number-1]} | {len(results)} | {triggered['original']} | "
                            f"{triggered['reason']} | {good} |")
    with (target/'frames.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    ready=[r['dt_ms'] for r in rows if r['ready']]
    pair=[r for r in rows if r['take']==6]
    left=[r for r in pair if r['guidance']=='FORK']
    assert left
    aim_range='，'.join(f"{axis.upper()} 为 {min(r['aim_'+axis] for r in left)} 至 "
                       f"{max(r['aim_'+axis] for r in left)}" for axis in 'xy')
    report=['# H2 0° 入框回放 · 21:52:44','',
            f'原包 `{NAME}`。6 组 606 帧，采集速度 {min(fps):.2f} 至 {max(fps):.2f} FPS。',
            '逐帧使用原始 PNG、车端已有的检测框、相机时间戳和推理耗时。未重新运行 YOLO。各组间未拍摄的空档不可用于判断运动。','',
            '| 组 | 按键时的画面 | 帧数 | 当时提示 | 新版回放提示 | 新版 READY 帧数 |',
            '|---|---|---:|---|---|---:|',*overview,'',
            f'原程序共有 {sum(r["original_ready"] for r in rows)} 帧 READY。回放只有第 4 组提示 READY，'
            f'首次在按键前 {-ready[0]/1000:.2f} 秒，末次在按键后 {ready[-1]/1000:.2f} 秒。',
            '操作者确认本次落门成功且没有压块。第 4 组后段出现大面积暗部，随后手进入画面，继续保留拦截。第 5 组只报告门内可见绿色，不代表已经通过拖离复核。','',
            '## 前后双绿的分离提示','',
            f'第 6 组 {len(pair)} 帧中，{len(left)} 帧建议用左叉向右拨靠车的绿块，'
            f'{len(pair)-len(left)} 帧未给出方向。瞄准点范围为原图像素坐标，{aim_range}。'
            '第 1 至 5 组均未提示拨动。','',
            f'按键帧的十字位于 ({triggered["aim_x"]}, {triggered["aim_y"]})。'
            '箭头表示希望绿块移动的方向。原点在 640 × 480 画面左上角，向右为 X 正向，向下为 Y 正向。','',
            '![第 6 组按键帧的左叉瞄准点和绿块拨动方向](06-guidance.png)','',
            '此包没有实车拨动结果，也没有右叉或左右并排双绿的实拍对照。回放仅验证预览输出。','',
            '本包参与调参。相邻帧来自同一摆法，不能据此推算独立抓取成功率。无 IMU 或连续倒车记录。'
            ' [逐帧数据](frames.csv)','']
    for i,(name,row) in enumerate(triggers,1):
        report += [f'## {i}　{SCENES[i-1]}','',
                   f'原始帧 {row["frame"]:04d}，提示从 `{row["original"]}` 变为 `{row["reason"]}`。','',
                   f'![{SCENES[i-1]}]({name})','']
    (target/'README.md').write_text('\n'.join(report),encoding='utf8')
    print(*overview,sep='\n')
    print('B3_GATE_FORK_LEFT',len(left),'of',len(pair),'trigger',triggered['aim_x'],triggered['aim_y'],aim_range)
    print('B3_GATE_215244_OK',len(rows),len(ready),ready[0],ready[-1])


if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Desktop'/NAME)
