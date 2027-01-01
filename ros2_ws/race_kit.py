"""Camera-only diagnostics. Does not import the actuator stack."""
import argparse
import json
from pathlib import Path
import sys
import time
import os
sys.path.insert(0,str(Path(__file__).resolve().parent/'src/b3_robot'))
from b3_robot.race import blank_profile, DOWN, FRONT
from b3_robot.green_check import blank_config
from b3_robot.race_view import View, problems, load
from b3_robot.full_view import MultiView, blank_full
from b3_robot.danger import detect


def snapshot(image, data, path):
    import cv2
    base=Path(path)
    base.parent.mkdir(parents=True,exist_ok=True)
    with base.with_suffix('.png').open('xb') as f:
        f.write(cv2.imencode('.png',image)[1].tobytes())
    with base.with_suffix('.json').open('x',encoding='utf8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False,allow_nan=False)
    print('B3_SNAPSHOT_OK',base.with_suffix('.png'),base.with_suffix('.json'))


def main():
    parser=argparse.ArgumentParser()
    commands=parser.add_subparsers(dest='cmd',required=True)
    for action in ('race-init','race-check','race-camera','finish-init','finish-check','finish-camera'):
        commands.add_parser(action)
    shot=commands.add_parser('race-snap')
    shot.add_argument('h1',type=int,choices=[120,210])
    shot.add_argument('h2',type=int,choices=[FRONT,DOWN])
    shot.add_argument('label')
    for name in ('race-inspect','finish-inspect','danger-inspect'):
        commands.add_parser(name).add_argument('image',type=Path)
    a=parser.parse_args()
    full=a.cmd.startswith('finish-')
    if a.cmd=='danger-inspect':
        from green_demo import image
        boxes=load(a.image.with_suffix('.json'))['boxes']
        result=detect(image(a.image),boxes,load('finish.json')['danger'])
        print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
        if not result['valid']:
            raise SystemExit('浅蓝检测待标定')
        return
    if a.cmd.endswith('-init'):
        profile=blank_profile()
        profile['motion']['turn_pwm']=30
        files=[('race.json',profile),('green.json',blank_config())]
        if full:
            files.extend([('finish.json',blank_full()),('black.json',blank_config()),
                          ('orange.json',blank_config())])
        for path,cfg in files:
            if Path(path).exists():
                print('保留',path)
                continue
            with open(path,'x',encoding='utf8') as f:
                json.dump(cfg,f,indent=2)
                f.write('\n')
            print('已创建空模板',path)
        return
    if a.cmd=='race-snap':
        if not a.label.replace('_','').replace('-','').isalnum():
            parser.error('名称限文字、数字、下划线和短横线')
        import vision
        base=Path('shots')/f'{a.h1}_{a.h2}_{a.label}_{time.time_ns()}'
        def capture(img, data):
            data.update(reported_h1=a.h1,reported_h2=a.h2,label=a.label)
            snapshot(img,data,base)
        vision.main(capture=capture)
        return
    if problems():
        raise SystemExit('待实测，未连接底盘\n'+'\n'.join(problems()))
    view=MultiView() if full else View()
    if a.cmd.endswith('-inspect'):
        from green_demo import image
        boxes=load(a.image.with_suffix('.json'))['boxes']
        result=view.observe(image(a.image),boxes)
        print(json.dumps(dict(race=result,boxes=boxes),indent=2,ensure_ascii=False,allow_nan=False))
    elif a.cmd.endswith('-camera'):
        import vision
        print('只开视觉，Q 退出。不要与原识别窗口同时使用。')
        vision.main(view=view)
    else:
        print('B3_FINISH_PROFILE_OK' if full else 'B3_RACE_PROFILE_OK',view.digest,'仅表示参数结构和模板检查通过')


if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,KeyError,TypeError) as exc:
        raise SystemExit(f'采集或配置错误 {exc}') from exc
    except KeyboardInterrupt:
        pass
