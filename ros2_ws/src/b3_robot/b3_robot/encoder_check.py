"""Observe the read-only ROS base. No actuator clients, UART access or config writes."""
import json
import time
from pathlib import Path


def stats(values):
    deltas = [((b-a+32768) % 65536)-32768 for a,b in zip(values,values[1:])]
    pos = sum(x for x in deltas if x > 0)
    neg = sum(x for x in deltas if x < 0)
    return dict(pos=pos, neg=neg, net=pos+neg, changes=sum(x!=0 for x in deltas))


def assess(pair, index):
    own = [row[index] for row in pair]
    other = [row[1-index] for row in pair]
    if any(d['pos']-d['neg'] >= 4 for d in other):
        return None, '另一侧也在计数，核对通道和另一轮是否静止'
    if not any(d['changes'] for d in own):
        return None, '采样未见计数变化，请检查供电、共地和 A/B 波形'
    if any(min(d['pos'], -d['neg']) >= 2 and
           abs(d['net']) < .8*(d['pos']-d['neg']) for d in own):
        return None, '单向转动中出现明显正负抵消，请检查 A/B 两相信号及干扰'
    a,b = [d['net'] for d in own]
    if min(abs(a),abs(b)) < 4:
        return None, '计数不足，不能判断方向'
    if a*b >= 0:
        return None, '两次同号，请核对手转方向和 A/B 相'
    return (1 if a>0 else -1), '正反转异号'


def phases(start,end):
    a,b,both=[(end[i]-start[i])&65535 for i in range(3)]
    return dict(A=a,B=b,both=both,A_level=end[3]>>1,B_level=end[3]&1,
                soft=((end[4]-start[4]+32768)%65536)-32768,reg=start[5]|end[5])


def main():
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String, Int32MultiArray
    rclpy.init()
    node = Node('b3_encoder_check')
    samples = []
    last_status = 0.
    fault = ''
    edges = None

    def status(msg):
        nonlocal last_status, fault, edges
        data = json.loads(msg.data)
        edges = data.get('edges')
        last_status = time.monotonic()
        if (data['mode']!='readonly' or not data['up'] or data['sw1_down']
                or data['active'] or data['age'] is None or data['age']>200):
            fault = '非只读模式、SW1 按下或串口状态异常，本次不采信'

    def counts(msg):
        if len(msg.data)==2:
            samples.append((time.monotonic(), *msg.data))

    node.create_subscription(String, '/b3/status', status, 1)
    node.create_subscription(Int32MultiArray, '/b3/encoders', counts, 1)

    def spin():
        rclpy.spin_once(node, timeout_sec=.05)
        if fault or not rclpy.ok():
            raise SystemExit(fault or '检测已中止')

    def capture(seconds):
        samples.clear()
        start = time.monotonic()
        while time.monotonic()-start < seconds:
            spin()
            now = time.monotonic()
            if now-last_status>.45 or now-(samples[-1][0] if samples else start)>.45:
                raise SystemExit('ROS 采样中断，请检查 readonly 终端')
        if len(samples)<seconds*5:
            raise SystemExit('有效样本不足')
        return [stats([row[i] for row in samples]) for i in (1,2)]

    try:
        print('只读检测。断开电机驱动动力，保留编码器与 F407 供电。不要强拧减速箱。')
        deadline = time.monotonic()+6
        while not samples or not last_status:
            spin()
            if time.monotonic()>deadline:
                raise SystemExit('未收到状态或计数，请检查 bash b3 readonly')
        report = dict(started_unix=time.time(), wheels={})
        for index, side in enumerate(('left','right')):
            pair = []
            for direction in ('前进','后退'):
                name = ('左轮','右轮')[index]+direction
                input(f'{name}：先保持静止，按回车准备，看到 GO 后再转动 ')
                # Flush queued DDS samples after waiting for operator input.
                until = time.monotonic()+.6
                while time.monotonic()<until:
                    spin()
                if any(d['changes'] for d in capture(1)):
                    raise SystemExit('静止时计数已变化，请先排查抖动或手部碰触')
                initial = edges
                print('GO  '+name+'，8 秒内缓慢单向转一整圈，转完停住，另一轮不动')
                row = capture(8)
                pair.append(row)
                print('结束')
                until=time.monotonic()+.35
                while time.monotonic()<until:
                    spin()
                if initial and edges and time.monotonic()-last_status<.25:
                    for d,first,last in zip(row,initial,edges):
                        d['pins']=phases(first,last)
                else:
                    print('没有引脚诊断数据，请确认 F407 2.3.4 和新版 ROS 只读节点')
                for label,d in zip(('左','右'),row):
                    print(f"  {label}  正累加 {d['pos']:+d}  负累加 {d['neg']:+d}  净变化 {d['net']:+d}  变化样本 {d['changes']}")
                    if 'pins' in d:
                        v=d['pins']
                        print(f"    GPIO  A={v['A']}  B={v['B']}  同时变化={v['both']}  结束电平={v['A_level']}{v['B_level']}")
                        print(f"    SOFT={v['soft']:+d}  TIM={d['net']:+d}  REG={v['reg']}")
            sign,note = assess(pair,index)
            report['wheels'][side] = dict(forward=pair[0], reverse=pair[1],
                                          forward_count_sign=sign, note=note)
            print(side, note, f'forward_count_sign={sign:+d}' if sign else '')
        Path('/ws/encoder-check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
        print('已保存 encoder-check.json，未修改标定')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__=='__main__':
    main()
