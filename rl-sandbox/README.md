# 工创 B3 · 智能救援强化学习沙盘

这是**训练比赛决策**的沙盘，不训练 YOLO，也不连接电机。高层使用半马尔可夫 Q-learning，从「最快、单位时间得分、优先黑块、优先伤员、优先绿块」中选策略；低层用确定性搜索绕障、到物块背面并推入对应半区。支持只跑首趟和完整回合。规划器保护赛规，不会让随机神经网络直接发电机命令。

## Windows 快速开始

需要 Python 3.10+；推荐使用工创原有的 Python 3.12。**主训练、测试、评估和回放只需要 Python 标准库，无需下载数据、安装软件包或另建 CUDA 环境。** 解压 ZIP 后，在与 strategy.py 同级的目录打开 PowerShell：

    $py = Join-Path $HOME 'Desktop\工创\.venv-yolo\Scripts\python.exe'
    # 如果上面的路径不存在，改为 $py = 'python'
    & $py -B -m unittest -v
    & $py -B strategy.py train --episodes 60
    & $py -B strategy.py eval --episodes 10 --replay runs\b3-replay.html
    & $py -B strategy.py eval --episodes 10 --policy fastest
    Start-Process .\runs\b3-replay.html

可直接使用随包的样例策略，无需先训练：

    & $py -B strategy.py eval --episodes 5 --model examples\b3-strategy.json --replay runs\b3-replay.html

训练生成 runs/strategy.json 和 runs/strategy.training.json。评估默认使用独立的固定种子，报告真实仿真计分、塑形奖励、首趟成功率、违规结束、各类转运和策略选择次数。比较时固定 seed 和 episodes；也可用 --policy random 随机挑目标优先级。基线都有同一个低层规划器，不能把它们的分数当作学习增益。样例在持出种子上的分数见 examples/，不是实车成绩。

可选：train.py 是纯 NumPy 的逐动作 Double DQN 实验。已有 NumPy 方可运行，例如：
    
    & $py -B train.py train --steps 60000 --model runs\primitive.npz
    & $py -B train.py eval --model runs\primitive.npz --episodes 5

逐动作 DQN 的短程实验尚未在完整场景拿分，不是默认方案，不建议直接上车。

## 场景、奖惩与明确的简化

- 3 m × 3 m，20×20 格、每格 15 cm、每步 0.2 秒、正式回合 180 秒。随机红蓝和四起点；8 普通、4 核心、4 伤员、4 危险块，障碍、减速带和巡逻对手。场地图坐标和规则查阅附件页 4–9、14–16。当前地图是可重复的示意布局，**不是按 PDF 图 1 或 CAD 毫米级还原**。
- 得分：绿/黑/伤员正确归区 +5/+10/+15；首趟只允许单绿进入自家物资半区；伤员不得混运，其余单次最多 3 件。错误半区 -10 并返中；正常物资推出场外按面值扣并返中；送到对方区给对方加分。用一格表示整件归区，暂不模拟反弹。
- 危险块进任一安全区或出界、首趟或载荷规则违规终止。文本对本车进入对方区一处写终止、另一处写每次 -5；此版保守地扣 5 后立即结束。连续与对手相顶超过 10 秒模拟裁判分离，保留已得分与时钟；停运 15 秒结束。赛题未给离开发车区的确切秒数，暂以 10 秒为示例，并以离开起始格近似。
- **塑形奖励不等于比赛得分**：每步小成本；推进合法目标有进度奖励；碰挡、涉险扣奖励。高层只挑能规划的单件目标，优先可靠合规，未学习多件推送。沙盘核心模拟连推数量与裁判判定；小车只可前推，不抓取或搬上车。对手是移动脚本，未模拟主动争抢，得分仅统计误送等事件。减速带当前用阻力惩罚近似；没有刚体摩擦、轮滑、碰撞冲量、实际围栏坡度或推斗几何。
- 未模拟需要裁判人工判断的主动攻击，也不移出对方已得分物资；危险块围栏进入按网格阈值近似。赛前按赛场摆位、围栏边界和裁判口径修订。

## 上车前

策略使用全图位姿和多个目标坐标，**这些是仿真真值，现有串口没有提供，不能把权重直接刷进 F407**。参见 SIM_TO_REAL.md。原视觉模型、F407 固件、CAD 和数据集未修改，也不在此包。

## 文件

arena.py：场景、计分、移动、规则与低层规划；strategy.py：主训练入口；test_arena.py：裁判规则回归；replay.py：离线 HTML 回放生成器；train.py：实验 DQN；examples/：样例策略及复现实验报告。

