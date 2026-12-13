# B3 智能救援 · MuJoCo 3D 强化学习沙盘

**用车轮驱动、接触推物的 3D 仿真，不是格子地图，不训练 YOLO，不控制实车。** 地面、四个车轮、前推框、减速带、斜沿、墙、20 个目标和对手都进入同一物理引擎。默认使用真实总装的尺寸化碰撞代理；本机发现私有 SolidWorks 导出后，显示时把实际三角网格装回各自刚体。训练不加载约 63 万个仅供显示的三角面，使用同一套碰撞几何和动力学。

## 从 Windows 开始

先把 ZIP **完整解压**，找到同时包含 `b3` 和 `tools` 两个文件夹的项目目录。

- 双击 **view.cmd**：打开完整赛场。窗口初始化需要几秒；按 C 切换镜头，按 P 暂停，R 重开。
- 双击 **train.cmd**：开始 32,768 步单绿块 PPO 热身，模型和日志写入当前目录的 `runs\warmup-随机编号`。这是独立的无画面训练，结束后保留终端供查看。
- 两个入口均**不会调用 PowerShell 脚本**。不需要运行 setup.ps1，不要改系统脚本策略。已下载旧版本请把新版的 view.cmd、train.cmd、tools/start.cmd 和 tools/launch.py 一起更新。

优先使用本项目 `.venv`；若不可用，检查当前用户桌面 `B3_MuJoCo_RL\.venv`。复用桌面环境只使用其解释器和依赖，代码和训练输出仍在当前项目中。两者均不可用时，启动器查找 64 位 Python 3.11–3.13（推荐 3.12），用 venv 和 pip 在当前项目创建或补齐 .venv。首次安装需要联网、磁盘空间和可写目录，可能需要几分钟；不向全局 Python 或其他项目安装依赖。找不到 Python 可将环境变量 B3_PYTHON 设为 python.exe 的完整路径。界面需要 OpenGL；摄像头是沙盘虚拟相机。

**可选自检**：在当前目录打开 CMD 或 PowerShell，下面两行无需图形窗口。第一行显示实际使用的解释器、项目位置和已读取的私有装配组件数，第二行做 256 步 CPU 临时训练并回读评估，结束后清理临时权重。

~~~bat
.\view.cmd --doctor
.\train.cmd --smoke
~~~

下面是可选 PowerShell 命令，先把 `$py` 设为上面输出的 Python 路径。只有准备好私有 CAD 网格才用 --require-cad。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
if (!(Test-Path $py)) { $py = "$HOME\Desktop\B3_MuJoCo_RL\.venv\Scripts\python.exe" }
& $py -m b3 doctor
& $py -m b3 view --stage solo --camera follow --require-cad
& $py -m b3 view --stage match --team red --spawn 1 --camera free
~~~

| 操作 | 命令或按键 |
|---|---|
| 视角 | C 循环切换 free / orbit / top / follow / camera / detail（近看总装）。free 下鼠标拖拽旋转、滚轮缩放 |
| 暂停和重开 | P 暂停；R 按原随机种子重开。关闭窗口退出 |
| 手动驾驶 | `& $py -m b3 view --manual --camera free`；W/S 增减速度，A/D 增减转向，X 全归零，G 改变前框角度。仅仿真，不接串口 |
| 规则检查 | `& $py -m unittest discover -s tests -v` |
| 记录动作 | `& $py -m b3 record --stage solo --file demo.npz` |
| 回放 | `& $py -m b3 replay --file demo.npz --camera follow`，使用同版 MuJoCo；跨平台浮点误差可能导致轨迹分叉 |
| 截图 | `& $py -m b3 render --stage match --camera top --file field.png`；Linux 无窗口环境先设 MUJOCO_GL=egl |

view / eval / record 不指定 --policy 时为**脚本基线**，不是训练完成的模型。默认整场可见两辆车。加 --no-opponent 可单车测试，--team red/blue、--spawn 1..4 对应抽签。默认队色和出发位置由种子决定；有对手时从对角出发。--seed 可重现初始条件；--randomize 扰动左右驱动增益和摩擦。--seconds 用于缩短训练回合，最长 180。

## PPO：先跑通，再提难度

双击 **train.cmd** 启动单绿块热身。推荐按以下顺序，每阶段用独立输出目录，防止覆盖检查点。完整场地初始阵列紧凑，随机策略或示例驾驶很可能违规；先让模型学会推进和靠近。

~~~powershell
# 继续使用上面选定的 $py
& $py -m b3 train --stage solo --steps 32768 --workers 2 --run runs\s1
& $py -m b3 eval --stage solo --policy runs\s1\policy.zip --episodes 10 --seconds 15
& $py -m b3 train --stage approach --policy runs\s1\policy.zip --randomize --steps 131072 --workers 4 --run runs\s2
& $py -m b3 train --stage match --policy runs\s2\policy.zip --randomize --steps 524288 --workers 4 --run runs\s3
& $py -m b3 eval --stage match --policy runs\s3\policy.zip --episodes 8
& $py -m b3 view --stage match --policy runs\s3\policy.zip --camera free
~~~

训练按 256 × workers 的整批采样，步数可能向上取整。每 8192 步左右保存 checkpoint；正常结束或 Ctrl+C 保存 policy.zip。续训使用 --policy 指向自己可信的检查点，并将 --run 指向一个新文件夹。策略文件反序列化存在风险，不要载入陌生来源。监控文件 *.monitor.csv 里 **score 是裁判分，r 是训练回报**。物理仿真主要用 CPU；小 MLP 默认 CPU，可加 --device cuda 测试 GPU，不保证加速。没有随附已训练可参赛的权重。

## 图纸、尺寸和近似

依据所给 17 页《B3 智能救援赛项竞赛规程与评分》，PDF 文件第 4–7、8–9、14–16 页。图 1 场内 3000 × 3000 mm，原点居中，+Y 红方。红区在上，左物资右伤员；蓝区在下，左伤员右物资。四角出发区 300 × 300。安全区外 660 × 360，内 600 × 300，隔板宽 20。三角形紫色迎坡水平宽 30 由内外差得到。图 3 减速带 300 × 60 × 10，彼此净距 50，每角两方向各三根。初赛中心阵由图 1 放大图转录：40 mm 格距，6 列 × 4 行，四角各一个横置橘色 80 × 40 × 40；中间两行各 4 绿，左右交错布置浅蓝和黑，另两行按原图方向放三棱锥。黑块按棱长 40 的正四面体，绿/浅蓝为边长 40 立方体。图中文字提及图 6，原件中独立目标布局图在文件第 5 页图 1 下方。

**未指定或待标定：** 围栏取 15 mm 厚和 55 mm 高，紫色迎坡默认高 10 mm，隔板高 28 mm，安全区后/侧壁高 30 mm，首条减速带距出发区 50 mm；--lip-mm、--wall-mm 可调整。质量估计整车 1.295 kg，绿/蓝 30 g，橘 53 g，黑 14 g。惯性、摩擦、滑移、舵机角限、扭矩和相机均是实验初值。动力学 500 Hz，控制 20 Hz，左右后轮限速、限力矩，前轮低摩擦自由轴近似全向轮，非逐滚子建模。前框为单转轴，未加入抓取、粘接或吸附。完整迁移前必须实测轮速、轮胎压力、制动、坡高、底盘质心与推框行程。

## SolidWorks 私有模型

源为 D 盘「工创赛」中的 **总.SLDASM**，不是把互不对齐的打印 STL 叠在一起。读入原装配的组件 Transform2，按总装坐标导出 34 个零件、636076 个三角面。5 个舵盘引用被抑制，导出时 SolidWorks 返回错误位 2；已取得的网格并不表示全部引用均无问题。前轮直径约 69.9 mm、后轮约 85.0 mm，轮距约 206.5/212.6，轴距约 92.5。元件轴向来自原始装配，约 1.95 mm 轮底差做了俯仰校正。SW −X 对应车头，−Y 对应左。推框根据原有抬起的姿态设置转轴近似；碰撞由分开的前叉、横梁和推框近似，不使用整车凸包。桌面的新版 130 mm 底盘、深拱件和 V3 树莓派上层与旧总装不同，**未擅自拼成一个新版整车**。

私有桌面目录 **B3_Private_CAD** 放 assembly.tsv 和 partNNN.stl，保持和仓库分离。程序启动显示实际载入组件数，--require-cad 禁止无网格运行；--cad 可指定私有目录，--cad off 只看碰撞代理。换电脑可自行复制私有文件夹。要重新导出同一装配，用 Windows PowerShell 5.1、已安装并授权的 SolidWorks 2026，先关闭已有 SW 会话，指定一个不存在的新目录：

~~~powershell
.\tools\export_solidworks.ps1 -Assembly 'D:\...\总.SLDASM' -OutDir 'D:\B3_Private_CAD_new'
& $py -m b3 doctor --cad 'D:\B3_Private_CAD_new' --require-cad
~~~

原坐标系、零件名与上述总装绑定，变更机构后需同步修改 b3/cad.py 的坐标与 b3/scene.py 的碰撞代理。仓库不带 CAD、原始赛题、用户数据、照片、训练产物或登录信息。

## 分数与限制

- 独立 Judge 判分，首趟只接受 1 绿完全进入本队物资区，随后绿/黑合计 ≤3；橘必须单件。绿 +5、黑 +10、橘 +15；错区含部分进入 −10 并回中。普通目标出界按面值扣并回中；送进对面算给对方；车进对方区或压栏按进入沿扣 5。分数最低零。不得主动攻击。
- 危险块碰安全区外沿或出台、第一次错误转运、超量、混运伤员、停止 15 s 或失控会结束。正文与计分条款有“无效/本轮结束”差异，取严格终止。连续接触对手超过 10 s 双方放回出发区，计时继续。默认 180 s，救援目标清空提前结束。发车离区时限原文未定秒数，--start-limit 可在现场填入，默认关闭。
- 数值裁判近似：目标顶点投影完全落区、低速贴地保持 0.2 s 视为有效；入账后移出仿真防重复计分。用推进接触、目标正在运动持续 0.15 s 和同时落区识别批次，不是完整多物体跟踪。危险块投影触边按保守判罚。对手是规则基线，不是对称双智能体裁判；未判断主观恶意、官方裁判介入和复杂归责。新赛题参数以现场为准。
- 训练回报将净得分变化放大 3 倍，扣对方分增量；加入距离、对齐势差，按步扣时耗、控制波动、碰撞和危险接触。违规终止 −30；有分并清场 +5。以上不是官方成绩。
- 117 维特权仿真状态含全场目标相对位置、半区、车体速度、对手、首趟状态、时钟和上一动作。动作是左右轮目标及框角度。**不能直接将模型烧录上车**：现有 Pi 5→F407 的 11 字节报告只有单目标、X_err/Y_pos、InBox、Danger，不能提供完整状态、交付确认和阶段切换。先做观测蒸馏/定位、带序号和超时的状态估计、回放及影子评估，再逐级验证原固件停止保护和越栏确认。程序不连接电机、串口或网络遥控。

