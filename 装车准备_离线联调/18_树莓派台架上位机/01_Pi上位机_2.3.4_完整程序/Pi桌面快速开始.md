# Pi 2.3.4 安装和启动

配套 F407 **2.3.3**，协议 2.3。已装该固件无需重刷。先断开轮驱动和舵机动力，退出旧程序及占用相机、串口的服务。

- Windows：连接工程预设 Pi（pi@192.168.77.2），上一级双击「02 双击仅安装到树莓派.cmd」。核对预置主机公钥和安装内容 SHA256，临时打包传输，不留 ZIP。仅在 OpenSSH 提示时输入密码。`--check` 只校验不联网。
- 手动：复制完整 Pi 文件夹到 Pi 普通用户可读的路径，在其中执行 `bash install-desktop.sh`，不要 sudo。安装不会刷写或启动设备。
- 只用带 **2.3.4** 的图标，每次只开一个。关浏览器不会退出服务，去对应终端按 Ctrl+C。浏览器访问本机 http://127.0.0.1:8765 。

| 入口 | 用途 |
|---|---|
| 模拟预览 | 模拟相机和按键，没有真实设备。 |
| 仅串口诊断 | 只读 INFO、STATUS 和辅助遥测，不启动相机、不发控制。先用此模式。 |
| 相机和遥测 | 只读，对照 USB 相机负载；OpenCV 可选。 |
| 台架控制 | 本地图形终端输入 CONTROL；默认不启相机，握手后可直接测试。SW1（PD3）按下停机，不再按住授权。 |

程序目录 `~/.local/share/b3-pi-workbench/v2.3.4-desktop/`；配置目录 `~/.config/b3-pi-workbench/`。保留实测标定文件，不用演示配置上车。`devices.json` 默认 uart=/dev/ttyAMA0、camera=/dev/video0、port=8765。`calibration.json` 缺少 driver_verified 按 false 处理。修改配置后重新启动。

## SD 卡文件为空或本机连接被拒绝

重新运行 Windows 的「02 双击仅安装到树莓派.cmd」。安装器逐字节核对程序，再用已安装程序在临时本机端口启动模拟服务，检查首页、脚本、样式和状态接口后退出。确认输出包含 `B3_FILES_OK`、`B3_HTTP_OK` 和 `PI_INSTALL_VERIFIED`。桌面打开 2.3.4 模拟预览，保持终端运行。浏览器关闭后仍可访问终端打印的网址。

重装可补齐本版本缺失或零字节的文件。非空配置保留。标定文件丢失或为空会重建默认值，编码器实测参数需要重新核对，默认不开放轮驱动。只有确认实车驱动接线与原车一致后才可将 `driver_verified` 设为 true。若文件反复变空，请停止写入并检查 SD 卡和供电。

## Pi 桌面终端命令

```bash
cd ~/.local/share/b3-pi-workbench/v2.3.4-desktop
python3 pi_desktop.py launch --mode serial
```

在另一个终端核对串口。Pi 5 此板排针是 `/dev/ttyAMA0`；现场 `/dev/serial0` 指向 ttyAMA10，不选它。

```bash
curl -fsS http://127.0.0.1:8765/serial-diagnostics.json | python3 -m json.tool
```

应显示 app_revision 2.3.4、fw 2.3、ready，按下/松开 SW1 时 sw1_down 跟随。重复取样比较错误计数。第一窗口 Ctrl+C 后在同一目录执行：

```bash
python3 pi_desktop.py launch --mode control
```

在提示处输入大写 `CONTROL` 一次。先断动力验证：按下 SW1 禁止启动，持续操作时按下 SW1 或松开网页按钮应撤输出，松开 SW1 不续动。需要现场看护、独立断电手段；停止输出不能证明已刹停。按 [台架测试](README.md) 逐路接动力。

若需要控制时看画面，可在 `devices.json` 增加顶层 `"control_camera": true` 并重启。桌面卡顿时先用默认无相机模式，另测 `free -h`、`vmstat 1 5`、`vcgencmd get_throttled` 和 `journalctl -k -b | grep -Ei 'out of memory|oom-kill|under.?voltage|throttl'`。没有可用内存、交换、内核日志和供电数据，不能认定是内存不足。
