"""Offline green-adhesion calibration. No GPIO, serial, camera or ROS access."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src' / 'b3_robot'))
from b3_robot.green_check import analyze, blank_config


def _json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def _save(path, obj):
    text = json.dumps(obj, allow_nan=False, indent=2, ensure_ascii=False)
    with path.open('x', encoding='utf8') as stream:
        stream.write(text + '\n')
    print('已创建', path)


def image(path):
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.shape != (480, 640, 3):
        raise ValueError('需使用未绘制检测框的 640×480 BGR 相机原图')
    return img


def sample(img, roi):
    import cv2
    import numpy as np
    x, y, r, b = roi
    if not 0 <= x < r <= 640 or not 0 <= y < b <= 480:
        raise ValueError('选取物块内部，坐标应在原图范围内')
    pixels = cv2.cvtColor(img[y:b, x:r], cv2.COLOR_BGR2HSV).reshape(-1, 3)
    return {f'p{q}': np.percentile(pixels, q, axis=0).tolist() for q in (5, 50, 95)}


def fit(csv_path, config):
    """Aggregate complete, manually verified singles by matching pose and station."""
    grouped = {}
    with csv_path.open(encoding='utf-8-sig', newline='') as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            h1, h2, slot = float(row['h1']), float(row['h2']), row['slot'].strip()
            if not (120 <= h1 <= 210 and 0 <= h2 <= 90 and slot):
                raise ValueError(f'第 {line} 行姿态或拍摄点有误')
            box = dict(kind='green', confidence=1., xyxy=[float(row[k]) for k in ('x1','y1','x2','y2')])
            img = image(csv_path.parent / row['image'])
            obs = analyze(img, [box], {**config, 'references': None}, h1, h2)[0]
            if 'area_px' not in obs or obs['reason'] != 'uncalibrated':
                raise ValueError(f'第 {line} 行无法标定，请核对 HSV、open_px、min_pixels 和完整单件框。{obs}')
            grouped.setdefault((h1,h2,slot), []).append(obs)
    if not grouped:
        raise ValueError('没有可用的单件样本')
    refs = []
    for (h1,h2,slot), group in grouped.items():
        medians = {k: statistics.median(obs[k] for obs in group) for k in ('u','v','area_px')}
        areas = [obs['area_px'] for obs in group]
        refs.append(dict(h1=h1, h2=h2, slot=slot, samples=len(group), **medians,
                         area_range=[min(areas),max(areas)]))
    return {**config, 'references': refs}


def inspect(args):
    import cv2
    img = image(args.image)
    data = _json(args.boxes)
    boxes = data['boxes'] if isinstance(data, dict) else data
    labeled=[dict(b,kind='green' if b['kind']==args.kind else 'other') for b in boxes]
    results = analyze(img, labeled, _json(args.config), args.h1, args.h2)
    print(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))
    if args.out is None:
        return
    colors = {'single': (60,200,40), 'suspect': (10,75,245), 'unknown': (30,200,245)}
    for box, obs in zip(boxes, results):
        if obs is None:
            continue
        x, y, r, b = map(int, box['xyxy'])
        if 'bounds' in obs:
            a, t, c, d = obs['bounds']
            cv2.rectangle(img, (a,t), (c,d), (220,180,45), 1)
        color = colors[obs['state']]
        cv2.rectangle(img, (x,y), (r,b), color, 2)
        text = f"{obs['state']} {obs['reason']} {obs.get('area_px','?')} px"
        cv2.putText(img, text, (x, max(14,y-5)), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
    if args.out.suffix.lower() != '.png':
        raise ValueError('叠加图输出请用新的 .png 文件名')
    with args.out.open('xb') as stream:
        stream.write(cv2.imencode('.png', img)[1].tobytes())


def demo():
    """Artificial colors, pose and thresholds, never saved to a hardware profile."""
    import numpy as np
    c = dict(hsv_low=[55,125,100], hsv_high=[65,255,255], open_px=1, min_pixels=15,
             pad_px=20, min_confidence=.5, area_ratio=[.7,1.3], aspect=[1,1.35],
             min_fill=.8, canny=[20,80], max_seam=.02, reference_radius_px=120,
             references=[dict(u=110,v=240,h1=120,h2=90,area_px=1600)])
    b = dict(xyxy=[90,200,130,240],kind='green',confidence=.8)
    print('离线合成图，仅检查算法分支。示例参数不写入任何实车文件。')
    for name, width, profile, h2, expect in (
        ('未标定',40,blank_config(),90,'unknown'),
        ('单绿候选',40,c,90,'single'),
        ('两绿并排，检测框只覆盖第一块',80,c,90,'suspect'),
        ('姿态无匹配标定',40,c,10,'unknown'),
    ):
        frame = np.zeros((480,640,3), np.uint8)
        frame[200:240,90:90+width,1] = 255
        obs = analyze(frame,[b],profile,120,h2)[0]
        print(name, obs['state'], obs['reason'], obs.get('area_px','—'))
        if obs['state'] != expect:
            raise ValueError(f'期望 {expect}，实得 {obs}')
    print('B3_GREEN_DEMO_OK')


def main():
    parser = argparse.ArgumentParser(description='空参数模板、离线合成演练与相机原图标定。已有文件不会被覆盖。')
    commands = parser.add_subparsers(dest='cmd')
    commands.add_parser('demo', help='离线合成自检，默认入口')
    init = commands.add_parser('init',help='生成全部留空的实测配置')
    init.add_argument('path',type=Path)
    sel = commands.add_parser('sample',help='统计所选区域内部像素的 OpenCV HSV 分位数')
    sel.add_argument('image',type=Path)
    sel.add_argument('--xyxy',type=int,nargs=4,required=True)
    fit_cmd = commands.add_parser('fit',help='从手工验过的同类单件原图计算参考面积',
        description='每行 image,h1,h2,slot,x1,y1,x2,y2。image 相对 CSV，slot 表示固定距离、方位和朝向的拍摄点。先填 hsv_low、hsv_high、open_px（正奇数，1 表示关闭）、min_pixels。')
    fit_cmd.add_argument('csv',type=Path)
    fit_cmd.add_argument('--config',type=Path,required=True)
    fit_cmd.add_argument('--out',type=Path,required=True)
    check = commands.add_parser('inspect',help='查看同帧原图与检测框 JSON 的诊断结果',
        description='boxes 为数组或带 boxes 的 JSON 对象。每个框含 kind、xyxy、confidence。area_ratio、aspect、canny 为上下界数组。max_seam 为内部边缘占比。')
    check.add_argument('image',type=Path)
    check.add_argument('--kind',choices=['green','black','orange'],default='green')
    check.add_argument('--boxes',type=Path,required=True)
    check.add_argument('--config',type=Path,required=True)
    check.add_argument('--h1',type=float,required=True)
    check.add_argument('--h2',type=float,required=True)
    check.add_argument('--out',type=Path,help='可选诊断图 .png')
    args = parser.parse_args()
    try:
        if args.cmd == 'init':
            _save(args.path,blank_config())
        elif args.cmd == 'sample':
            print(json.dumps(sample(image(args.image),args.xyxy), allow_nan=False))
        elif args.cmd == 'fit':
            _save(args.out, fit(args.csv,_json(args.config)))
        elif args.cmd == 'inspect':
            inspect(args)
        else:
            demo()
    except (ImportError, ValueError, TypeError, OSError, KeyError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
