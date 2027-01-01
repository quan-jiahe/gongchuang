# B3 小车 ROS 2 开发入口

近场取图用 `bash b3 gate-map`，详见[空框与单绿参考](装车调试与行车记录.md#gate-map)。`bash b3 vision gate` 仅预览，不保存照片。

**[装车调试与行车记录](装车调试与行车记录.md)**　从断动力烧录、10 秒只读联测到分项标定、首趟与连续运输，含回放和 MP4 导出。

主工作区为 ros2_ws。运行环境为树莓派 5B、Debian 13 arm64、普通用户 Podman 和 ROS 2 Jazzy。镜像选用 [ROS 官方镜像清单](https://github.com/docker-library/official-images/blob/master/library/ros) 中的 jazzy-ros-base。工作站只负责编辑和传输。Pi 端保留已安装的 2.3.4 驱动和 YOLO 虚拟环境。F407 新固件 2.3.7，协议 2.3，能力 007F。接线见[总文档](<../00 从这里开始.md>)。

<a id="demo08"></a>
## Demo 08 · 一次发车，连续运输与危险块复核

**先跑无车测试。** Windows 双击 [03 Demo08 无车测试](<03 Demo08 无车测试.cmd>)，会先跑 Demo 07 的按键、串口模拟、图像和首趟回归，再跑多趟和危险块测试。入口测试用模拟 ROS 执行器、延迟图像和模拟板核对标定不一致时拒绝发车，以及两趟后的停止服务和日志。无需先跑 Demo 01–06。Pi 已更新源码时，可在 `~/b3_ros2_ws` 执行 `bash b3 finish-demo`，只跑无相机的场景回放。两者均不驱动车轮，测试参数只在测试目录中使用。

- `B3_FINISH_CHECKS_OK` 核对首趟限制、时钟、错区、丢件和重复计分。`B3_FINISH_DRIVER_OK` 核对真实调度代码配合模拟 F407 连续运输。`B3_FINISH_OK` 是场景回放结束标记，Windows 的总标记是 `B3_DEMO08_ALL_OK`。
- 红、蓝各一局，输入合成的目标、载荷与落点观测，每次只提供能单件取放的场景。两局分别交付 8 绿、4 黑、4 橘，估分各 140。另在直冲、原地拨散、带货途中插入危险块，分别检查绕行后能继续交付。OpenCV 测试使用合成像素和给定的检测框，其中一项从已有一绿的相机画面走到第二件确认。
- 这组测试没有真实 YOLO 推理、接触力学、遮挡统计、对手抢件或减速带冲击。脚本给出的时间和分数只用于验证分支，不能预估实车成绩。旧训练沙盘的物理真值没有参与决策。

### 连续运输怎么决定下一步

按[竞赛规程](<../B3智能救援赛项竞赛规程与评分.pdf>)印刷页 7–8、13–14 和车队确认的冲散口径实现。[连续任务](src/b3_robot/b3_robot/continuous.py)复用 Demo 07 首趟和底盘，唯一发车时钟为 180 秒，换趟、复核、避让均不重置。

1. SW3 切换红蓝（默认红），SW4 确认，松开再按 SW4 发车，SW1 停机。起始朝向仍按适合左转 45° 的场地摆放。开局左转、目标 50% PWM 直冲、原地左转 360°、退回、抬框验空。冲散只执行一次。发现危险时放弃受阻的冲散动作，脱离后直接寻找可运目标。
2. 首趟只允许一件绿色普通物资。落框前、落框后、抬头后和开门前复核物块类别、位置和入口。未确认首件完整交付时，继续只选单绿。后续同样每趟一件，绿和黑送物资区，橘色伤员单独送伤员区。规程允许后续最多三件物资混运，本版暂未启用多件同框。
3. 同时可取时，以 5、10、15 分分别乘以标定成功率，再按预计用时、转向大小、通道余量和此前失败次数排序。持续跟踪仍可行的目标。完成一趟后更新用时估计。转完一圈仍没看见目标或安全区时，仅在可见前方通道空闲时短移换视角。丢件、夹带会开框退出，重新找目标。
4. [落区复核](src/b3_robot/b3_robot/trip_zone.py)只认本队双块色板、黑隔板和紫沿。按未镜像正视图，左为物资、右为伤员。排除双方区内已有物块，选正确半区的可用空隙。开门前连续记录三类的数量及归一化横坐标，推送时守住原空位。压线时只允许本趟一件在通道中继续越沿。退车后，空框、旧件对应、仅目标类别在指定空位新增一件且整个轮廓入区，连续不同帧相符才记一次。视角变化导致旧件少了、疑似弹出或错半区都不加分。核验后转身再找下一件，无需再按启动键。
5. 临近结束，预计赶不及交付的目标不再开新趟。`DONE` 结合 `finish_reason` 区分已观察齐全、已完成启用类别或余时不足。`TIME` 为到达 180 秒。`UNCONFIRMED` 表示持续失去观测或无法确认动作等。规程有静止 15 秒结束条款，代码跟踪连续无动作指令时间，缺编码器时不能据此识别实际堵转。裁判结束或发生失控时用 SW1 停机，程序不会自动二次发车。

### 危险块的双重检测

[同帧处理](src/b3_robot/b3_robot/full_view.py)在预览文字和画框前处理原图。[危险块检测](src/b3_robot/b3_robot/danger.py)保留检测器实际返回的低置信度 danger 框，同时独立提取浅蓝 HSV 连通区域。任一路即可触发。只有大面积纯颜色候选与已确认的蓝队色板边界一致且不压 V 框时才视为背景，YOLO 报警继续保留。检测无效或画面超时不能当作空场。

- 根据地面投影、前进通道、转动扫掠半径、框口和两翼检查危险。斜向切入和投放区域也会检查颜色检测漏在 YOLO 之外的候选。近处可见的对方安全区会阻止正面驶入。
- 发现冲突立即撤销相关动作。瞬时误报消失后要等足够多的新画面。风险持续时按位置避让，外侧受阻且载荷仍可确认时保留货物，短距离换线再找本队安全区。怀疑危险块在框内则放开、撤离、重选。投放中断不估分。转动范围持续不清时不盲目连续倒车。
- 前置单目相机看不到车后和遮挡物，无法判断所有被撞物块之后的运动轨迹。没有整场定位、边界全覆盖或对手预测。规程规定危险块进入安全区、停在其围栏上或被推出界均结束本轮。50% 冲散与 360° 拨散仍须先用实物测试刹停距离、翼外盲区与碰撞后果。

### 从无车回放到实车

先用 [01 发送 ROS 2 到树莓派](<01 发送ROS2到树莓派.cmd>) 更新源码，Pi 保留原来的实测配置。以下是无动力步骤。已有 Demo 07 的四姿态、单绿与地面标定可沿用。

```bash
cd ~/b3_ros2_ws
bash b3 finish-demo
bash b3 finish-init
```

`finish-init` 只创建缺少的 `race.json`、`green.json`、`finish.json`、`black.json`、`orange.json`。`floor.json` 仍按 [Demo 07 标定流程](#demo07) 从实测地面点生成。首版默认只启用绿块。黑色三棱锥和橘色伤员分别采集四姿态的颜色、大小、朝向和单件形状参考，分别填好 `black.json` 和 `orange.json` 后，在 `finish.json` 的 `items` 内启用对应类别。用 `green-demo fit` 分别指定每个类别的单件 CSV 和配置，输出到新文件，检查后将 references 写到对应配置。`green-demo inspect` 可通过 `--kind black` 或 `--kind orange` 指定同类检测框。

| finish.json 待实测参数 | 如何取值 |
|---|---|
| `danger.hsv_low / hsv_high`、`min_pixels / max_pixels`、`min_fill / max_aspect`、`min_confidence` | 用危险块、蓝队色板、反光、阴影和边缘遮挡原图分开测。OpenCV HSV 的 H 为 0–179。面积单位是像素。低置信和形状异常保留为疑点。 |
| `danger.front_m / swing_m / pad_m` | 测直行响应和滑行距离、车体含前框转动扫过的半径、危险块半宽及投影余量，单位为米。前向预警距离需覆盖实际最高测试速度下的延迟和刹停行程。 |
| `danger.near_y_0 / near_y_90` | H2 两个视角各自近场警戒行，图像左上角为原点。 |
| `danger.hold_s / clear_frames / retreat_s / divert_deg` | 确认持续险情的时间、解除所需不同帧数、受阻后退时长和避让角。发现风险的首帧就撤销冲突动作。 |
| `items.类别.seconds / chance / slot_px` | 每类的基础取放及返区时间、成功率和投放线处所需空位宽度。依据多次单趟记录估算。 |
| `seconds_per_m / reserve_s / review_s / reposition_s / position_tol` | 每米接近时间、收尾余量、落区复核与换位前的等待时间、短移时长、旧件横坐标容差。横坐标按所属半区宽度归一化。 |

先用 `bash b3 race-snap 120 90 danger` 等命令拍摄。下面的文件名换成 `shots` 中的实拍原图，保留同名 JSON。`danger-inspect` 只需上表第一行参数，可单独看两路证据。`finish-inspect` 需要全套启用类别的标定。

```bash
bash b3 danger-inspect shots/实际照片.png
bash b3 finish-check
bash b3 finish-inspect shots/实际照片.png
bash b3 build
```

**下列入口可驱动实车，暂未实车验收。** 使用支持三键菜单的 F407 2.3.7。退出台架和其他串口、相机程序。H1 120° 放平，H2 90° 前视。两终端都进入 `~/b3_ros2_ws`，先运行 `bash b3 finish-camera`，再运行 `bash b3 finish`。校零并连续确认空框后显示 READY。SW3 切换红蓝（默认红），SW4 确认，松开再按 SW4 发车。改参数后重新启动两端。旧 `race-camera` 和 `race` 保留首趟测试用途，不能混用。

`/b3/race_state` 和 `finish-*.csv` 记录类别、余时、已确认件数、估分、险情和干预次数。CSV 另存对应帧的危险来源。`/b3/stop`、SW1 和 F407 心跳失效撤输出继续有效。实测先核对贴合蓝色板的危险块、并排物块、误入另一半区、连续两件同色和弹出情形，再做低速带载测试。

<a id="demo07"></a>
## Demo 07 · 三键菜单启动与首趟单绿

当前测试固定从**适合左转 45° 的起始摆向**发车。选队只改变要找的安全区。先按图摆正车身，H1 放平 120°，H2 前视 90°。按键分工如下。

| 按键 | 功能 |
|---|---|
| SW1 / PD3 | 一级复位红队，二级返回，运行中立即撤输出，松开不恢复。重跑需重新启动程序。 |
| SW2 / PD4 | 保留，不参与菜单 |
| SW3 / PD5 | 切换红蓝，返回一级 |
| SW4 / PD6 | 第一次进入确认页，松开后再按启动。按住上电、组合键都不发车。 |

[执行流程](src/b3_robot/b3_robot/race.py)从左转 45° 开始，双轮目标 50% 直冲物块堆，停车后原地左转 360° 拨散。用去零偏的 +Z 角速度积分，从每次转向开始时独立累计。退回后抬框、验空并重新识别，前视选独立绿块，低头跟进，确认由入口到框内，落框复核，抬头找本队物资区，放开短推，后退观察。只验证首趟，确认一件后结束。

### 1. 无车先测

Windows 双击 [02 Demo07 无车测试](<02 Demo07 无车测试.cmd>)。只跑本机合成图像、按键、驱动和任务测试。也可以从本目录执行 `..\.venv-yolo\Scripts\python.exe -B tests/check_race.py`。树莓派已收到新源码时可执行以下命令，均不启动电机。

```bash
cd ~/b3_ros2_ws
bash b3 race-demo
bash b3 green-demo
bash b3 race-init
```

`B3_RACE_OK` 表示红蓝各跑通一次合成观测流程，附加模拟 F407 的执行器联动。`B3_GREEN_DEMO_OK` 验证单绿、并排粘连、无姿态标定等合成图像分支。无车测试里的时间、像素、速度和阈值只存在于测试用例。`race-init` 只创建不存在的 `race.json` 和 `green.json`，待实测值全部为 `null`。

### 2. 上板读按键

1. 在 Windows 退出台架与其他串口程序，断开驱动和舵机动力。按 [F407 烧录说明](../装车准备_离线联调/18_树莓派台架上位机/B3_F407_台架固件_v2.3/F407烧录与恢复.md) 写入 2.3.7 并验写。旧固件没有三键菜单查询，不能只看 2.3 协议号。
2. 双击 [01 发送 ROS2 到树莓派](<01 发送ROS2到树莓派.cmd>)，不会启动小车或覆盖实测 JSON。Pi 保留 2.3.4 上位机驱动与原来的 YOLO 环境。在 Pi 终端执行下面命令。
3. `race-buttons` 只读串口，先全松，再逐个按 SW3 切蓝、SW4 确认、SW4 模拟启动（每次完全松开）。此处启动为模拟事件。旧台架网页、ROS 底盘和本程序不能同时使用串口。

```bash
cd ~/b3_ros2_ws
bash b3 build
bash b3 race-buttons
```

### 3. 单项动作和开局联测

下列命令会使实车运动。**每次仅运行一项**，在空旷测试区移除外接线、清空车前与转动范围，能随时断动力。静止约 5 秒校零，出现 READY 后SW3 切换红蓝（默认红），SW4 确认，松开再按 SW4 发车。SW1 或 Ctrl+C 结束。采集 `race-*.csv` 中的累计角、角速度、左右 PWM 和指令时刻。

| 选择一条命令 | 测什么 |
|---|---|
| `bash b3 race-trial turn 30` | 以 30% 试转 45°，先测转向正负和停转余量。 |
| `bash b3 race-trial spin 30` | 以 30% 试转整圈。观察能否原地转动、停稳后的累计角和实际车头方向。 |
| `bash b3 race-trial rush` | 双轮目标 50%，视觉到堆即收力。单测默认上限 2 秒，可用 `bash b3 race-trial rush 2` 指定上限（正数，最多 5 秒）。 |
| `bash b3 race-trial opening` | 仅用下述开局五项标定，完成左转、直冲、左旋一周后停机，不会继续找物块。 |

**20° 近堆单测。** 用户确认接近物块的参考图对应 H2 20°，90° 为水平前视。先将 H1 放平、手动调 H2 到 20°，退出其他相机程序，断开车轮动力。终端 A 执行 `bash b3 vision 20`。命令只选图像参数，不控制或测量舵机角度。看见 B3_PILE_V2 和预览 H2:20 后核对参考位置。640×480 下检测区为 (152,168) 至 (440,300)，V 尖前方 y=288 的短线至少一半被有效框跨过才显示 TIP 1。还要求两框有横向间隔、总覆盖 ≥55%、三列各 ≥30%、近端 ≥40%。按参考图两橙框坐标估算 PILE 62.6%、NEAR 56.2%。单测使用 `bash b3 race-trial rush`，连续三帧 HIT 收力。先确认近堆稳定达标且空场、减速带、远处物块均不触发。静态图不能确定行驶中的惯性余量。

**90° 前视。** 完整开局及比赛仍用 90° 参数，不接收 20° 单测结果。H2 手动恢复前视 90°。先不开驱动，终端 A 执行 `bash b3 vision`。用实物堆在目标收力位置检查画面，框内 PILE 是物块检测框的合并覆盖率，NEAR 是下三分之一的覆盖率，HIT 表示当前帧达标。检查只有地面、减速带和 V 型框时无 HIT。若机架遮挡导致到位也无 HIT，先保留目标位置截图调整区域。确认后保持相机运行，在前方有停车余量的场地用终端 B 单测 rush。单测不作危险块避让，勿混放危险块，SW1 可停机。

90° 暂定取画面横向 10%–90%、纵向 45%–80%。绿、橙、黑的 YOLO 框去重叠，至少两个有横向间隔的有效框，总覆盖 ≥60%，左中右各 ≥35%，近端 ≥50%。连续 3 个不同时间戳达标才撤输出。阈值待实测，框覆盖率是近似量，不能证明实际接触。原图不画标记，记录中查 pile 和 pile_hits。单测成功输出 RUSH_END TRIAL_END，开局和比赛到堆后进入 SETTLE 再转圈。RUSH_TIMEOUT 表示未到堆已到上限，RUSH_NO_VIEW 表示视觉不可用，两者都不转圈。连续比赛另保留危险物检查和缺帧暂停。


在 `race.json` 的 `motion` 填入开局五项。`turn_pwm` 为实测转向 PWM，`rush_s` 为直冲最长时间，`brake_s` 可从停令后多转的角度除以收力前角速度估算，`turn_error_deg` 为允许的停稳角误差，`rest_dps` 为静止角速度容差。用地面参考线和录像复核。单项左转默认不补偿。用同场地、同 PWM 的已完成 turn 记录，执行 `bash b3 race-trial turn 30 记录目录名`（仅目录名，不含 records/）。按停令后余转角除以停令时角速度估算 brake_s。实测时用当前角速度乘以 brake_s 提前收力，提前量最多 22.5°。核对 CUTOFF 和 SETTLED，重复验证后再填写 race.json。直冲由画面判定，后退按时间控制，车轮打滑会改变实际行程。NAV 由固件要求从 20% 起步，每次心跳最多增加 4 个百分点。50% 是直冲目标，原地转速单独标定。

### 4. 只采集图像和标定

先通过台架调好实际姿态，退出占用 USB 相机的预览和识别程序。`race-snap` 自行打开现有 480 检测器，保存一张未画框的 640×480 原图及同名候选框 JSON 后退出。参数只是拍摄标签，不会调整舵机。每组都拍空框和完整单绿，再拍并排、前后遮挡、异色贴靠和落区。建议从下面四张空框开始。

```bash
bash b3 race-snap 120 90 empty
bash b3 race-snap 210 90 empty
bash b3 race-snap 210 0 empty
bash b3 race-snap 120 0 empty
```

- `shots/` 文件名含姿态、标签和时间。`bash b3 green-demo sample 图片路径 --xyxy x1 y1 x2 y2` 可读目标内部的 HSV 分位。替换为原图矩形像素。先填 `green.json` 的 `hsv_low/high`、`open_px`（正奇数）及 `min_pixels`。`singles.csv` 表头为 `image,h1,h2,slot,x1,y1,x2,y2`，每行是人工核实的完整单绿框。图片路径相对于 CSV，同一姿态、距离、位置和朝向使用同一 slot。
- `bash b3 green-demo fit singles.csv --config green.json --out green-fit.json` 用每组底边中心与面积中位数拟合。核对后将输出的 `references` 填回 `green.json`。再按独立录像填写置信度、扩区、面积比与形状范围、填充率、Canny、接缝占比和参考半径。`watershed_peak_ratio` 为可选分割诊断，未填时关闭。单图查看用 `bash b3 green-demo inspect 图片路径 --boxes 同名JSON --h1 120 --h2 90 --config green.json`，替换实际姿态。
- `bash b3 race-floor points.csv` 生成 `floor.json`，会更新该文件。CSV 表头 `pose,u,v,forward_m,left_m,split`，分别采集 H2 90 和 0，坐标以同一车身原点前正左正，单位米。每个角度至少 6 个分散的 fit 点和 3 个独立 check 点。覆盖两视角交接位置和框内外。不能把看不见的底边当作地面点。
- `race.json → poses` 按四组姿态填 `template` 空框图片路径、`patches` 固定车体或门边特征矩形数组、`pocket` 框内保守矩形和 `wings` 两翼及易夹带区矩形数组。矩形均为 `[左,上,右,下]`。选能区分姿态且不会被正常物块挡住的特征。姿态不唯一时不判单绿。
- `vision` 的 `pose_error` 是模板特征允许平均像素差，`foreground_delta/max_residual_px` 是空框残差像素阈值与允许数量，`margin_px` 是框内余量。`switch_m/mouth_m/center_m` 分别为低头切换位置、入口纵向参考、横向容差，`track_m` 为相邻观测允许位置差，`sweep_m` 是含前叉、旁件半宽与投影误差的通道半宽，`coast_m` 为延迟与滑行余量。`turn_deg` 为对准角度容差，`frames/max_age_s` 为独立帧数和数据时效。
- `zone` 中 red、blue、black、purple 每种填一组或多组 OpenCV HSV 范围，格式 `[[[低H,低S,低V],[高H,高S,高V]],…]`。将 min_area、divider_fraction、lip_fraction、level_px、align_px、release_y、inset_px 依次填为实拍确定的色板最小像素面积、黑隔板及紫沿覆盖比例、左右紫沿高度差、对中容差、释放时紫沿内边行号和入区像素余量。按无镜像画面，正对红蓝各自安全区时物资侧均在左半。
- `motion` 其余字段为找物扫描 `scan_pwm`、运输 `carry_pwm`、冲散后退 `reverse_s`、投放短推 `push_s`、交付退回 `exit_s`。全部待实测。`bash b3 race-check` 检查参数文件、参考和模板。`bash b3 race-inspect shots/实际照片.png` 可对单帧离线重算。

### 5. 有车首趟联测

标定通过后先把车体摆在指定的左转起点，H1 放平、H2 前视，空框。终端一运行 `bash b3 race-camera`，终端二运行 `bash b3 race`。两者均在 `~/b3_ros2_ws` 中启动。不要同时开 `bash b3 control`。等 READY 后选队并按 SW4。修改配置需重启两端。`/b3/detections` 传同帧视觉，`/b3/race_state` 发布动作状态，`/b3/stop` 提供停止服务。

状态机只在绿块由外到内、没有第二件或异色残留、落框复核仍为单绿时运输。遇到夹带会放开、退回重找。到区后先看目标侧是否空，短推后退回，必须空框并连续观察到本队物资侧新增完整绿块。`DONE` 是视觉估计，最终以实际落点和裁判为准。尚未验证真实冲击、遮挡、翼外拖带和各姿态，未接入对手预测、全场避障或任意四角自动摆向。首轮仅在无人、无对手、无危险块的独立测试区验证。

## Demo 06 全场对抗

[逐局回放](match06.html) · [裁判记录](match06.json) · [沙盘入口](mujoco_demo06.py) · [策略](src/b3_robot/b3_robot/match.py)

在 Windows 工程根目录重跑。默认种子 606，红蓝各独立打乱 1–4 号出发区，确保全部覆盖。每个组合分别用新策略和原沙盘脚本在相同种子下运行。想测另一批初始条件可在第一行追加 `--seed 607`，会更新本地报告。

```powershell
& .\仿真文件夹\.venv\Scripts\python.exe -B .\ros2_ws\mujoco_demo06.py
& .\仿真文件夹\.venv\Scripts\python.exe -B .\ros2_ws\check_match06.py
```

原 Rescue 的 match 模式，180 秒上限，每秒 20 步。四个角各有两个方向、每方向三根减速带，全场 24 根。8 个绿色普通物资、4 个黑色核心物资、4 个橙色伤员、4 个浅蓝危险块。对手从对角启动，保留原脚本。地面摩擦与驱动增益随机化。策略先越障，再从多个角度选择首趟绿块，接近、收拢、后退脱离，载货绕行后对准半区。后续允许选择黑块和伤员。策略使用物体与对手位置真值，非视觉闭环，不加载或训练 PPO。没有修改训练环境和裁判。

JSON 第一组是 Demo 06，第二组是对照。exit_s 表示首次进入 |x| < 0.75 m 的时刻，bump_steps 是接触减速带的物理控制帧数，不能当作越过的根数。rival_travel 记录对手距起点最远距离。danger_steps、contact_steps 分别记录我车接触危险块和对手的帧数。other 是原环境的对方区域计分。原裁判不区分每块物资的推动者，不能据此推断完整的双方胜负。回放使用位置采样绘制，车身与物块外形为示意。

### 种子 606 的全场结果

| 队伍 | 1 号 | 2 号 | 3 号 | 4 号 |
|---|---:|---:|---:|---:|
| 红队 | 0 | 30 | 0 | 0 |
| 蓝队 | 0 | 35 | 0 | 45 |

8 局均通过出发段，7 局跑满 180 秒。4 局完成首趟，3 局保住正分，合计 110 分。蓝 3 在 46.6 秒首趟违规。红 1、3、4 长时间搜索，蓝 1 送达后又被扣到 0 分。沙盘基线同组 8 局合计 0 分，7 局首趟违规。此组种子也用于调试，不能外推胜率。回放事件按钮从事件前约 2 秒播放。优先改进密集区单块分离与对方区域绕行，另换种子复测。

## Demo 05 MuJoCo 复测

[红队偏置起点视频](MuJoCo-Demo05.mp4) · [适配器](mujoco_demo05.py) · [对照数据](mujoco05-results.json) · [CAD 复测](mujoco05-cad.json)

在 Windows 工程根目录执行以下命令。前两行重跑，第三行使用 FFmpeg 生成视频。

```powershell
& .\仿真文件夹\.venv\Scripts\python.exe -B .\ros2_ws\mujoco_demo05.py
& .\仿真文件夹\.venv\Scripts\python.exe -B .\ros2_ws\mujoco_demo05.py --cad
& .\仿真文件夹\.venv\Scripts\python.exe -B .\ros2_ws\mujoco_demo05.py --video
```

使用原训练环境 Rescue、W05/V07R20、10 mm 围栏坡唇和原裁判，20 Hz 物理环境动作，每两步更新一次策略。红蓝队各用种子 0–9。成功要求裁判 cleared、送达 1 件、5 分。默认二维距离以车体前方 13 cm 为参照转换后，solo 和 approach 各 0/20。适配后以车体原点到围栏外缘为参照，预备、开门、推送终点依次为 30、12、2.3 cm，转向差速系数改为 5.5。solo 20/20，偏置 approach 20/20，摩擦与驱动增益随机化 approach 20/20，平均用时依次为 5.98、7.30、7.31 秒。48 组 CAD 网格复跑相同种子，逐局得分和用时一致。种子 0–3 参与过调参。

本测试用仿真真值换算相对位置，前门按模型 0–45° 行程映射，推斗内容由几何范围估计。没有挂接物块、修改裁判、加载或训练 PPO。单块场景得分就终止，未测退开、视觉误差、出发区、对手或完整比赛。仿真调参仅作用于此适配器。

## Demo 05 首趟自动转运

直接打开 [首趟回放](mission-demo.html)。默认综合干扰场景，可跳到「退开重收」「向前推送」「复核落点」。Windows 在 ros2_ws 运行 `& ..\.venv-yolo\Scripts\python.exe -B -X utf8 tests/check_mission.py --html`，Pi 传输后运行 `bash b3 mission-demo`。两者都只需 Python 3.10+，生成当前目录下的 mission-demo.html，不访问串口或摄像头。看到 B3_MISSION_SIM_OK 表示预期成功与预期未确认用例都通过。

[首趟决策](src/b3_robot/b3_robot/mission.py) 继承 Demo 04 的近场停靠结果。H2 0° 看推斗，H1 210° 打开收拢地面绿块，120° 放平，连续三帧确认仅有一块绿色普通物资。H2 转到 90°，先对准围栏前 32 cm 的预备点，再正对物资半区。低头开门、推送、退开 18 cm。连续三帧观察到绿块整体越过围栏且完全位于本队物资半区，才记模拟 5 分。漏收或滑脱最多重收两次。空斗、压线、送错区都不能证明成功。

[无车测试](tests/check_mission.py) 包括红队、蓝队、漏收、滑脱、地标和落点遮挡、综合干扰、压线。额外校验混入其他类别、两块同收、错队、错区和间断观测。七场景中前六项预期成功，压线预期 UNCONFIRMED。只验证首趟，尚无多趟调度。

**实车前必须核对的模型假设**　仿真使用 3 m 平面中的局部示例布局，绿块边长 8 cm，物资区 40×48 cm，帧间隔 0.1 s。收拢后绿块沿地面跟随推斗，推送时假定有效前伸由 7 cm 增至 12.5 cm。未求解围栏碰撞、摩擦、门体干涉或弹跳。H1 开合逻辑须实测。运输中的相对位置、推斗内容、舵机到位和落区观测由模拟器提供，不能直接当作车上传感器读数。下一步实测空斗与单块画面、两姿态投影、围栏法线、门体越障行程和退开后落点可见性。Intent 使用每帧米和弧度，仅供虚拟底盘。

## 无车联调

Windows 在 ros2_ws 双击 [视觉回放](visual-demo.html)，可切换七个场景或拖动进度。在该目录运行以下 PowerShell 命令可重算。Pi 传输源码后运行 `bash b3 motion-demo`、`bash b3 visual-demo`，不接串口。

```powershell
$py = '..\.venv-yolo\Scripts\python.exe'
& $py -B -X utf8 tests/check_motion.py
& $py -B -X utf8 tests/check_visual.py --html
```

## Demo 02

更新 F407 2.3.7 和 ROS 源码后，先断电机及舵机动力，退出其他串口服务，水平静置，运行 `bash b3 motion imu`。应输出接近 1 g 的 Z 轴及 B3_IMU_OK。先核对抬头时陀螺仪 Y 正负，再测越障。

实车每次只选一个动作，在空旷场地确认周围无人，备好断动力开关。运行 `bash b3 motion straight`、`bash b3 motion left`、`bash b3 motion right` 或 `bash b3 motion uturn`，按提示确认后保持静止 5 秒，自动执行约 0.7 秒直行、左转 90°、右转 90° 或左转 180°。SW1 或 Ctrl+C 取消。检查 motion.csv，航向正确不能证明轮子前进。

`bash b3 motion bump` 仅供出发区减速带。NAV 从 20% 起步，俯仰达到 2° 后每约 90 ms 加 2 个百分点，最高 70%。峰值回落 1.4° 后降至基准 20% 并继续纠偏约 0.28 秒。未抬头且无响应时基准加至 30% 后退出，3 秒未越顶退出。参数为仿真假设，六轴无法可靠区分匀速、堵转和空转。普通台架 DUAL 仍为原范围。独占串口，ROS 发布 /b3/accel_mps2（传感器坐标，含重力）、/b3/yaw_rad、/b3/yaw_rate_rad_s。

## Demo 03 与 04

单目标流程复用 /b3/detections。先按投影选择绿块，连续帧优先关联最近位置，短暂遮挡时远处缓行，持续丢失时转向搜索。其他色块在通行走廊内才触发绕行。90° 看前方，预计 45 cm 内切到 0°，在前门中心前约 18 cm 复核。仿真只测试合成框与运动模型，未验证真实检测、地面摩擦、边界、舵机和拾取。

实车在水平场地按 640×480 取点。CSV 表头为 `pose,u,v,forward_m,left_m,split`。pose 填 90 或 0，u、v 是地面标记像素，前门中心地面投影为原点，向前和向左为正，单位米。每个姿态至少 6 个分散的 fit 点、3 个区域内不同的 check 点。用上方 Python 运行 `& $py -B calibrate_floor.py points.csv`，核对误差后将生成的 floor.json 放入 Pi 的 ~/b3_ros2_ws。自动传输不覆盖实测标定。

启动 `bash b3 readonly` 与 `bash b3 vision` 后，在其他终端运行 `bash b3 visual-shadow 90` 和 `bash b3 ros2 topic echo /b3/visual_advice`。姿态须与实际一致，切换后重启 shadow 并改为 0。此节点仅发建议，无串口和执行器接口。仿真 HOLD 表示到达复核位置，尚未拾取。

## Demo 01

当前开发主线为[视觉导航与陀螺仪航向控制](<../01 实车软件接手.md>)。已有 Jazzy 环境和 Pi 2.3.4 驱动时，退出所有旧串口服务，重新发送 ROS 工作区即可。无需再安装、构建或刷板。先断开电机及舵机动力，保持树莓派、F407 与 IMU 供电。找平整场地，用地面标记给出起始朝向和左右直角。留足线缆余量。

```bash
cd ~/b3_ros2_ws
bash b3 heading-demo
bash b3 heading
```

第一条测试使用模拟时钟，不映射串口。第二条在独立 ROS 2 节点中仅查询 INFO、STATUS、板时钟和 GYRO，不发动作指令。它独占串口，不启动网页。按终端提示**手动转动车身**，不要转车轮或云台。前 5 秒静止校零，再静止 10 秒测漂移，接着每段 8 秒依次右转 90°、回原方向、左转 90°、回原方向。每段尽量用 3–5 秒转动，余下时间静止。SW1 或 Ctrl+C 中止。

原始 IMU −X 朝前，默认航向轴 +Z，右转 Z 角速度为负。可用 bash b3 heading-axis 离线检查上次 CSV 的三轴积分，不写文件。输出相对起始方向的连续航向，右负左正。另一终端可在测量期间用 `bash b3 ros2 topic echo /b3/yaw_rad` 查看弧度，另有 /b3/yaw_rate_rad_s 弧度每秒，均为 std_msgs/msg/Float64。终端与 CSV 使用度和度每秒。

完成标记 B3_HEADING_DONE 仅表示采样结束。检查本轮 heading.json 的 hz、max_gap_ms、bias_dps、static_drift_10s_deg、right_deg、left_deg 和 return_deg。heading.csv 保留各采样时刻、XYZ 角速度和积分结果。中止后旧 JSON 不更新。建议首轮验收目标为有效频率至少 40 Hz、10 秒静止漂移不超过 2°、两次转角及两次回正绝对误差均不超过 5°，连续复测三轮。该目标尚待实车验证，手动转角误差也包含在结果中。当前不提供绝对朝向、位移或自主行驶。

## 首次安装

1. 先退出 Pi 的四个独立上位机和两个 YOLO 窗口。确认 Pi 2.3.4 程序文件完整。Windows 双击 [01 发送ROS2到树莓派.cmd](<01 发送ROS2到树莓派.cmd>)。脚本依次尝试网线 192.168.77.2、Wi-Fi 192.168.1.7 和 pi.local，均核对原树莓派的 SSH 主机密钥，不修改网络设置。B3_SSH_OK 表示密钥匹配，在 OpenSSH 提示中输入密码。看到 B3_ROS_TRANSFER_OK 表示已将源码传至树莓派的 ~/b3_ros2_ws。再次传输会更新同名源码，开发修改请先在 Windows 工作区保存。
2. 在树莓派桌面终端执行以下命令。不要给整个脚本加 sudo。安装缺失的系统软件时会调用 sudo apt-get。脚本先检查本地 ARM64 镜像，再尝试 Docker Hub、Google 缓存和 ECR Public。各站缓存情况会变化。构建和自检不映射串口或相机。

```bash
cd ~/b3_ros2_ws
bash b3 install
```

3. 检查 B3_CORE_OK、B3_DDS_OK 和 B3_ROS_READY。若镜像已下载，后续改完代码重传后执行 `bash b3 build`。若镜像拉取失败，先检查 Pi 的网络和镜像源。若无 dialout 权限，核对 `id` 与 `ls -l /dev/ttyAMA0`。不要将整个容器改成特权模式。
4. 启动无硬件模拟。终端保持运行。在 Pi 浏览器打开 http://127.0.0.1:8765 。Ctrl+C 结束。不要同时启动独立的 2.3.4 图标。

```bash
cd ~/b3_ros2_ws
bash b3 demo
```

在 Pi 第二个终端测试。下面的动作示例仅在模拟模式使用。调用 arm 后 5 秒内发出一次动作，服务成功表示指令已接收，可从状态查看执行结果。

```bash
cd ~/b3_ros2_ws
bash b3 ros2 node list
bash b3 ros2 topic list
bash b3 ros2 topic echo /b3/status --once
bash b3 ros2 service call /b3/arm std_srvs/srv/Trigger '{}' && bash b3 ros2 service call /b3/look_down std_srvs/srv/Trigger '{}'
bash b3 ros2 service call /b3/stop std_srvs/srv/Trigger '{}'
```

## 镜像下载超时与离线安装

若日志停在 registry-1.docker.io 超时，Podman 已装好，无需反复安装系统依赖。树莓派可以临时指定自己信任的 Docker Hub 代理站，优先尝试该站。第三方代理可返回不同版本的镜像，只使用可信来源。以下以 DaoCloud 地址示例，是否可用取决于当前网络。

```bash
cd ~/b3_ros2_ws
B3_MIRROR=docker.m.daocloud.io bash b3 install
```

如所有站均不可达，在能连接官方仓库的另一台 Linux 电脑上执行以下命令，保留镜像的完整名称。

```bash
podman pull --platform=linux/arm64 docker.io/library/ros:jazzy-ros-base
podman save --format docker-archive -o b3-jazzy-arm64.tar docker.io/library/ros:jazzy-ros-base
sha256sum b3-jazzy-arm64.tar
```

用 U 盘将 tar 传到 Pi 的家目录，运行 `sha256sum ~/b3-jazzy-arm64.tar`，对比原电脑的结果。确认一致后执行下列命令。不要使用 sudo，以免容器镜像进入另一用户的存储目录。

```bash
cd ~/b3_ros2_ws
bash b3 import ~/b3-jazzy-arm64.tar
```

导入成功后会自动构建。若归档使用其他名称，可将该镜像的完整名称作为最后一个参数。看到 B3_IMAGE_OK 仅代表镜像平台检查通过，仍需检查 B3_ROS_READY。

## 实车接入

- 先断开执行器动力，退出 demo，执行 `bash b3 readonly`。只有 b3_base 打开 /dev/ttyAMA0。先检查 online 为 true、无固件不匹配、SW1 状态变化、手转两轮计数。检查后 Ctrl+C。
- 运行 `bash b3 control`，架空车轮、支撑前门、确认无干涉后输入 CONTROL。启动不产生动作。网页和 ROS 共享同一 Hub，调试时只选一个操作来源。网页保留原有操作方式。ROS 需要单次 arm。SW1 按下、网页停止或 ROS stop 都能停机。软件停机不能取代物理断电。
- 同一 Pi 另一终端 `cd ~/b3_ros2_ws && bash b3 vision` 使用原小车识别 480 的环境和模型。它独占 USB 摄像头，向用户私有 Unix 套接字发框，不改模型和原图标。普通图标不会发 ROS 数据。相机未启动时 vision_online 为 false。用 Q 或 Esc 退出。
- `bash b3 shell` 进入运行容器，域号 47，仅本机发现。仅在可信单用户环境运行，ROS 本机参与者可以调用控制服务。不要对外转发控制接口。
- 需要单独排障时先退出 ROS，旧版台架仍可独立使用。启动脚本不改 F407、不写标定、不设置开机自动运行。

## 单轮点动和编码器方向判定

网页的前进、后退、左转、右转已经实车确认正确。沿用每侧 forward_ph_sign。编码器计数的正负须独立测试。

1. 退出当前的 demo、readonly、control 和独立上位机。重传工作区后在 Pi 运行 `cd ~/b3_ros2_ws && bash b3 build`。不需要重刷固件或重新下载镜像。
2. `bash b3 wheels-demo` 可先模拟演练。模拟计数方向只用于测试程序。
3. 架空两个驱动轮，固定车体，清空轮子周围，手离开轮子。执行 `bash b3 wheels`，确认后输入 `WHEELS`。独立 ROS 2 节点 b3_wheel_test 临时占用串口，不开网页。依次观察左前、左后、右前、右后，每次 12% PWM、250 ms。每次之间至少停 1 秒，两轮计数须稳定 0.4 秒。SW1、Ctrl+C 或 /b3/stop 均可取消后续测试。异常时立即切断动力。
4. 终端显示各次的左右计数增量，完整报告在 `~/b3_ros2_ws/wheel-result.json`。未完成的测试不更新报告，核对 started_unix。模拟报告单独存为 wheel-demo.json。运行时发布 /b3/encoders，完成时发布 /b3/wheel_report。
5. 主轮正反两次增量绝对值都至少为 4、符号相反，且另一侧每次净增量绝对值都小于 4，才给出 forward_count_sign。前进计数为负也可以正常。建议值不自动写入配置。若实际轮子与点动顺序不一致，先检查通道。此测试无法确定每圈计数、实际转速或轮距。

## 只读手转检查

已确认实车四次点动方向均正确。12% PWM 点动 250 ms 时左轮前进、后退分别为 0、−1，右轮前进、后退分别为 −1、0。每次有 6 个采样，暂不填写编码器方向。接线按[原理图核对表](<../02 接线核对.md>)。

双相诊断需刷 F407 2.3.4，重传 ROS 工程后执行 bash b3 build。断开电机驱动动力，保持 F407 和编码器供电。先在一个 Pi 终端用 `cd ~/b3_ros2_ws && bash b3 readonly`，另一个终端用 `cd ~/b3_ros2_ws && bash b3 encoders`。按回车后静止等待 GO，依次用 8 秒缓慢手转左轮前进、左轮后退、右轮前进、右轮后退，每次一整圈。不可强行反驱减速箱。报告在 ~/b3_ros2_ws/encoder-check.json。

该脚本只订阅 ROS 计数和状态。正累加和负累加是采样间的计数变化，不能观测两次采样之间的全部边沿。若仍只有 0 或 ±1，用示波器或逻辑分析仪检查 U3、U4 的 A/B 两路信号。不要凭净计数推定故障相或更换 A/B 线序。

## 节点与接口

| 名称 | 类型 | 数据或语义 |
|---|---|---|
| /b3/online | std_msgs/Bool | F407 是否通过握手且采样有效，模拟时为模拟板 |
| /b3/status | std_msgs/String | JSON，模式、授权、通信、SW1、累计计数、计数速率、RPM、舵机指令参考。未标定转速为空 |
| /b3/encoders | std_msgs/Int32MultiArray | 左、右原始计数，16 位回绕 |
| /b3/imu/data_raw | sensor_msgs/Imu | imu_link 陀螺仪，rad/s。无姿态或线加速度观测 |
| /b3/detections | std_msgs/String | JSON，单调秒 stamp、width、height、boxes。每个框含 kind、confidence、原图像素 xyxy。沿用 green、black、orange、danger |
| /b3/vision_online | std_msgs/Bool | 距最近有效帧小于 0.5 秒。无框与断流分开处理 |
| /b3/arm、/b3/stop | std_srvs/Trigger | 申请单次动作、撤销授权并停止。只读模式不提供控制服务 |
| /b3/gate_flat、/b3/gate_open | std_srvs/Trigger | H1 放平 120°、全开 210°，保留板端硬限位 |
| /b3/look_down、/b3/look_forward | std_srvs/Trigger | H2 低头看框 0°、正前方 90° |
| /b3/drive_pwm | geometry_msgs/Vector3Stamped | x 左轮、y 右轮、z 必须为 0。百分比整数，0 或 ±4 至 ±20，支持单轮或两轮等幅，实车约 10% 起转 |

车轮消息使用当前系统时间戳，建议 25 Hz。允许相同方向和占空比续动。零命令立即停止。换方向或变速须先停止并重新 arm。消息最大年龄 120 ms，40 ms 定时器检查超时，F407 独立执行 150 ms 心跳保护。重新握手不续动。禁止把百分比解释为 m/s。

## 后续开发约定

- b3_base 是串口唯一所有者，网页只共用它的状态和命令入口。b3_perception 负责视觉消息。新算法在 src 下建 ROS 2 包，通过话题和服务接入，在 launch 中组合。禁止另开串口或直接操作 PWM。
- 导航不依赖编码器。先验证相对航向和直行纠偏，再做视觉标定、单目标闭环、全场任务与强化学习迁移。编码器接口保留用于独立排障，不参与当前导航估计。
- 硬件无关检查在 Linux 工作区根执行 `python3 -B tests/check.py` 与 `python3 -B tests/test_vision.py`。ROS 2 节点和 DDS 收发检查由 build 在隔离域 48 执行。构建期间需保证本机 8765 空闲。


### F407 2.3.4 双相诊断

只读节点通过 0x18、0x19、0x1A 获取左右轮 A/B 跳变、两位一起变化的次数、软件正交计数和寄存器异常位。兼容旧握手。诊断不调换线序、不开上拉、不改变电机方向。主循环轮询可能漏掉快速变化，仅供慢速手转。SOFT 和 TIM 比较绝对值，方向定义可能相反。REG 为 0 表示本次检查项正常，位值 1 为使能或编码模式，2 为捕获配置，4 为引脚复用，8 为预分频或重装值。两相均变化且 SOFT 明显累加、TIM 接近零时优先查定时器输入路径。两相之一无跳变时查该输入链路。两位同时变化多时需更慢复测或用逻辑分析仪。按厂家图，每电机转每相 11 PPR，四倍频理论每车轮转 44 × 实际总减速比，暂不写入标定。
