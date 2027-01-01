"""Replay original camera pixels and recorded detections, with no hardware I/O."""
from pathlib import Path
import csv
import json
import sys
import zipfile

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from gate_map import builtin, GatePreview, paint_guidance
from gate_samples import verify

NAME='B3-gate-20270101-130011-846306.zip'
SCENES=['左叉旁前后贴绿','右叉旁前后贴绿','正中贴绿','居中前后两绿',
        '门外并排，尚有距离','并排接近 V 尖','接缝偏车左','接缝偏车右',
        'V 尖分开两块后','开门单绿','落门，内外各见绿','前后重叠',
        '落门，绿色和橙色邻近','右侧有黑色三棱锥']


def cue(obs):
    g=obs.get('guidance',{})
    return g.get('fork') or g.get('mode') or ('READY' if obs['ready'] else obs['pocket'])


def run(path):
    cv2.setNumThreads(1)
    assert path.name==NAME and verify(path)==1257
    out=HERE/'130011'
    out.mkdir(exist_ok=True)
    pocket=builtin()
    fps=[]
    rows=[]
    summary=[]
    samples=[]
    with zipfile.ZipFile(path) as archive:
        session=json.loads(archive.read('session.json'))
        assert session['h2_target']==0 and len(session['takes'])==len(SCENES)
        for i,take in enumerate(session['takes'],1):
            folder=take['name']+'/'
            t=json.loads(archive.read(folder+'take.json'))
            assert t['complete'] and t['mode']=='event'
            fps.append(t['read_fps'])
            # Each capture is an independent clip. Inter-clip empty frames were not saved.
            preview=GatePreview(pocket.observe)
            group=[]
            for j,f in enumerate(t['frames']):
                data=archive.read(folder+f['file'])
                image=cv2.imdecode(np.frombuffer(data,np.uint8),1)
                stamp=f['read_ns']/1e9
                obs=preview.update(image,f['boxes'],stamp,stamp+f['inference_ms']/1000)
                old=f['gate']
                g=obs.get('guidance',{})
                aim=g.get('aim',[None,None])
                row=dict(group=i,frame=j,dt_ms=round(f['dt_ms'],2),old=cue(old),new=cue(obs),
                         old_reason=old['reason'],new_reason=obs['reason'],ready=obs['ready'],
                         locked=obs['locked'],pose=obs['pose'],direction=g.get('direction'),
                         x=aim[0],y=aim[1],dx=g.get('dx'),gap_px=g.get('gap_px'),
                         overlap=g.get('overlap'),outline=g.get('outline'),at_edge=g.get('at_edge'),align=g.get('align'),
                         original_ms=f['gate_ms'])
                group.append(row)
                if i!=10:
                    assert not obs['ready'],row
                if i in (1,2,12):
                    assert (g['fork'],g['direction'])==(('right','left') if i==2 else ('left','right')),row
                elif i in (3,4):
                    assert cue(obs)=='HOLD' and 'aim' not in g,row
                elif 5<=i<=8:
                    assert cue(obs)=='V' and g['at_edge']==(i!=5),row
                    assert g['align']=={7:'left',8:'right'}.get(i),row
                    assert (abs(g['dx'])<=12 if i<=6 else g['dx']<-25 if i==7 else g['dx']>25),row
                elif i==9:
                    assert cue(obs)=='APART' and 'direction' not in g and g['gap_px']>0,row
                else:
                    assert not g,row
                if f['dt_ms']==0:
                    trigger=row
                    view=image.copy()
                    pocket.draw(view,obs['pose'])
                    paint_guidance(view,g)
                    key=f'{i:02d}'
                    (out/(key+'.png')).write_bytes(data)
                    (out/(key+'-view.png')).write_bytes(cv2.imencode('.png',view)[1].tobytes())
                    samples.append(f'### {key}　{SCENES[i-1]}\n\n[原图]({key}.png) · 第 {j} 帧 · '
                                   f'{old["reason"]} → {obs["reason"]}\n\n![预览]({key}-view.png)\n')
            rows.extend(group)
            def counts(field):
                from collections import Counter
                return '，'.join(f'{k} × {n}' for k,n in Counter(r[field] for r in group).items())
            values=[r['dx'] for r in group if r['dx'] is not None]
            metric='—'
            if values:
                metric=f"dx {trigger['dx']:+}，范围 {min(values):+} 至 {max(values):+}"
            elif trigger['x'] is not None:
                metric=f"({trigger['x']}, {trigger['y']})"
            elif trigger['gap_px']:
                metric=f"轮廓间距 {trigger['gap_px']}"
            summary.append(f'| {i} | {SCENES[i-1]} | {len(group)} | {counts("old")} | {counts("new")} | {metric} |')
    assert sum(r['ready'] for r in rows if r['group']==10)>0
    with (out/'frames.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    report=['# 2027-01-01 双绿与 V 尖实拍回放','',
            f'原包 `{NAME}`，14 组 {len(rows)} 帧。原始读取速度 {min(fps):.2f}～{max(fps):.2f} FPS。'
            '已检查原图校验值、顺序和采集时长。用原图与已保存的 YOLO 检测结果离线回放，各片段独立初始化，未保存的间隙不参与判断。'
            '没有重跑 YOLO，也没有测新版在树莓派上的帧率。','',
            '操作者确认第 9 组是 V 尖实际推开两个绿块后的画面。这是一次实车结果。第 1、2 组记录了预期用叉侧，未据此推断实际拨开。'
            '不同组之间无连续记录，无法确定转角、行程和接触力。第 11、13 组已放下门，不可据此推断落门前净空。','',
            'left / right 表示选用的叉，均建议用内侧拨靠车块。OVERLAP 表示叉尖与物块在画面上有重叠，不能确认机械接触。'
            'V 的 dx 正值偏车右。偏差超过 12 px 时只显示对缝方向，暂不显示向外分离的箭头。12 px 是预览初值，尚未验证机械容差。'
            'APART 仅表示两个轮廓在门尖两侧已经分开。仅第 10 组出现单绿 READY。','',
            '| 组 | 画面 | 帧数 | 车端记录 | 新版回放 | 触发点或偏差（px） |',
            '|---|---|---:|---|---|---|',*summary,'',
            '同一摆法下相邻帧高度相关，本包参与了调参。帧数反映提示稳定性，不能换算成独立成功率。'
            ' [逐帧结果](frames.csv) · [重放脚本](../replay_130011.py)','',*samples]
    (out/'README.md').write_text('\n'.join(report),encoding='utf8')
    print(*summary,sep='\n')
    print('B3_GATE_130011_OK',len(rows))


if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Desktop'/NAME)
