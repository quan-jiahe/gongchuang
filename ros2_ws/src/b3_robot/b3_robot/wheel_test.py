"""Exclusive, finite F407 wheel pulses. No web server or continuous drive."""
import json
import os
from pathlib import Path
import sys
import time

SIDES = ('left', 'right')
PWM, MS = 12, 250


def infer(rows, index):
    values = [r['delta'][index] for r in rows]
    if any(abs(r['delta'][1-index]) >= 4 for r in rows):
        return None, '另一通道也在计数，请检查左右通道及轮子是否架空'
    if any(abs(x) < 4 for x in values):
        return None, '计数不足，请检查车轮是否起转、编码器供电和接线'
    if values[0] * values[1] >= 0:
        return None, '正反转同号，请检查实际转向和编码器 A/B 相'
    return (1 if values[0] > 0 else -1), '正反转异号'


def run(hub, wait, log=print):
    """wait polls the ROS executor while Hub owns serial transactions."""
    result = {}

    def sample():
        wait()
        hub.poll()
        d = hub.state()
        if not d['up'] or d['link_state'] != 'ready':
            raise RuntimeError(d['msg'])
        if d['sw1_down'] or d['phase'] in (1, 5):
            raise RuntimeError('SW1 停机或板端中止')
        if d['age'] > 120 or None in d['raw']:
            raise RuntimeError('编码器采样过期')
        return d

    def settle():
        start = stable = hub.mono()
        last = None
        while True:
            d = sample()
            if d['phase'] not in (0, 4):
                raise RuntimeError('底盘未空闲')
            now = hub.mono()
            if last != d['raw']:
                last, stable = d['raw'], now
            if now-start > 3:
                raise RuntimeError('两轮未停稳或编码器静止时仍在跳动')
            if now-start >= 1 and now-stable >= .4:
                return

    try:
        if not hub.config['driver_verified']:
            raise RuntimeError('driver_verified 未确认，禁止轮测')
        signs = [hub.config['encoder'][side]['forward_ph_sign'] for side in SIDES]
        if any(s not in (1, -1) for s in signs):
            raise RuntimeError('缺少网页前进方向配置')
        sample()
        if hub.phase != 0:
            raise RuntimeError('板端未处于空闲状态，已请求停止，请核对后重新运行')
        log('模拟轮测' if hub.demo else '实车轮测，SW1 或 Ctrl+C 取消全部剩余动作')
        settle()
        for i, side in enumerate(SIDES):
            rows = []
            for direction in (1, -1):
                ph = signs[i] * direction
                name = ('左轮', '右轮')[i] + ('前进' if direction == 1 else '后退')
                log(f'{name}  PH={ph:+d}  PWM={PWM}%  {MS} ms')
                sample()
                ticket = hub.permit()['ticket']
                hub.action(dict(ticket=ticket, kind='jog', side=side, pwm=PWM,
                                direction='positive' if ph > 0 else 'negative', ms=MS))
                deadline = hub.mono() + .45
                while True:
                    sample()
                    if hub.mono() > deadline:
                        raise RuntimeError('点动采样超时')
                    if hub.keep(dict(ticket=ticket))['done']:
                        break
                r = hub.last
                if (hub.phase != 4 or not r or not r['valid'] or hub.last_ticket != ticket
                        or r['samples'] < 2):
                    raise RuntimeError('未取得有效完成回执和连续采样')
                rows.append(dict(direction=direction, ph=ph, delta=r['delta'],
                                 samples=r['samples'], duration_ms=r['duration_ms']))
                l, right = r['delta']
                log(f'  Δ左={l:+d}  Δ右={right:+d}  采样={r["samples"]}')
                settle()
            sign, note = infer(rows, i)
            configured = hub.config['encoder'][side]['forward_count_sign']
            result[side] = dict(rows=rows, forward_count_sign=sign,
                                configured=configured, note=note)
            if sign is not None:
                note += f'，建议 forward_count_sign={sign:+d}'
                if configured is not None:
                    note += '，与现配置一致' if configured == sign else '，与现配置相反'
            log(f'{side}: {note}')
        return result
    finally:
        hub.stop()


def main():
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Int32MultiArray, String
    from std_srvs.srv import Trigger
    from contextlib import ExitStack
    sys.path.insert(0, os.environ['B3_APP'])
    from service import Hub, MockBoard, validated
    import wire

    mode = os.environ.get('B3_MODE', 'wheels-demo')
    if mode not in ('wheels', 'wheels-demo'):
        raise SystemExit('请使用 bash b3 wheels 或 bash b3 wheels-demo')
    demo = mode == 'wheels-demo'
    config = validated(Path(os.environ['B3_APP'])/'config_demo.json' if demo else os.environ['B3_CAL'])
    rclpy.init()
    node = Node('b3_wheel_test')
    enc = node.create_publisher(Int32MultiArray, '/b3/encoders', 1)
    report = node.create_publisher(String, '/b3/wheel_report', 1)
    try:
        with ExitStack() as stack:
            board = MockBoard() if demo else stack.enter_context(wire.line('/dev/ttyAMA0'))
            hub = Hub(board, config, True, demo)
            cancelled = False

            def stop(request, response):
                nonlocal cancelled
                cancelled = True
                response.message = hub.stop()['text']
                response.success = True
                return response

            node.create_service(Trigger, '/b3/stop', stop)

            def wait():
                rclpy.spin_once(node, timeout_sec=.03)
                if cancelled or not rclpy.ok():
                    raise RuntimeError('收到停止请求')
                if None not in hub.raw:
                    enc.publish(Int32MultiArray(data=hub.raw))

            data = dict(mode=mode, started_unix=time.time(), pwm=PWM, pulse_ms=MS,
                        wheels=run(hub, wait))
            path = Path('/ws') / ('wheel-demo.json' if demo else 'wheel-result.json')
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf8')
            report.publish(String(data=json.dumps(data, ensure_ascii=False)))
            print('报告已保存', path.name, '。未修改标定。')
            if any(v['forward_count_sign'] is None for v in data['wheels'].values()):
                raise SystemExit('B3_WHEELS_CHECK_REQUIRED')
            print('B3_WHEELS_OK')
    except KeyboardInterrupt:
        raise SystemExit('轮测已取消')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
