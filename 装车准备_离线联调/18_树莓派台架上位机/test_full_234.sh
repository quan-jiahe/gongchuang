#!/bin/bash
set -eu
t=$(mktemp -d)
fw=B3_F407_台架固件_v2.3/source
python3 -B "$fw/test_servo_pwm.py"
cc -Wall -Wextra -Werror -std=c11 -I "$fw" "$fw/ips200.c" "$fw/test_ips200.c" -o "$t/test_ips200"
"$t/test_ips200"
for test in control_host controls_v2; do
    cc -Wall -Wextra -Werror -std=c11 -I "$fw" "$fw/control.c" "01_Pi上位机_2.3.4_完整程序/tests/$test.c" -o "$t/$test"
    "$t/$test"
done
export HOME="$t/Pi 测试用户" XDG_DATA_HOME="$t/Pi 测试用户/数据 空格" XDG_CONFIG_HOME="$t/Pi 测试用户/现有 配置" XDG_RUNTIME_DIR="$t/Pi 测试用户/本地 运行" B3_INSTALL_TEST=1
old="$XDG_DATA_HOME/b3-pi-workbench/v2.1.1-desktop"
new="$XDG_DATA_HOME/b3-pi-workbench/v2.3.4-desktop"
cfg="$XDG_CONFIG_HOME/b3-pi-workbench"
mkdir -p "$old" "$cfg" "$XDG_RUNTIME_DIR" "$XDG_DATA_HOME/applications"
mkdir -p "$HOME/Desktop"
printf 'keep old application marker\n' > "$old/installed-version.txt"
printf 'keep previous launcher\n' > "$XDG_DATA_HOME/applications/b3-pi-211-demo.desktop"
src='01_Pi上位机_2.3.4_完整程序'
cp "$src/config.example.json" "$cfg/calibration.json"
printf '{"camera":null,"uart":null,"port":18769}\n' > "$cfg/devices.json"
oldhash=$(sha256sum "$old/installed-version.txt" "$XDG_DATA_HOME/applications/b3-pi-211-demo.desktop" "$cfg/calibration.json" "$cfg/devices.json")
bash "$src/install-desktop.sh"
for file in pi_desktop.py dashboard.py service.py static/index.html; do
    : > "$new/$file"
done
bash "$src/install-desktop.sh" > "$t/repair.log"
grep -q B3_HTTP_OK "$t/repair.log"
for file in pi_desktop.py dashboard.py service.py static/index.html; do
    cmp "$src/$file" "$new/$file"
done
mkdir -p "$t/empty/b3-pi-workbench"
: > "$t/empty/b3-pi-workbench/calibration.json"
: > "$t/empty/b3-pi-workbench/devices.json"
XDG_CONFIG_HOME="$t/empty" bash "$src/install-desktop.sh" > "$t/config.log"
cmp "$src/config.example.json" "$t/empty/b3-pi-workbench/calibration.json"
grep -q ttyAMA0 "$t/empty/b3-pi-workbench/devices.json"
echo 'PASS: restore four empty SD files, check installed HTTP, recover zero-byte configuration' 
test "$oldhash" = "$(sha256sum "$old/installed-version.txt" "$XDG_DATA_HOME/applications/b3-pi-211-demo.desktop" "$cfg/calibration.json" "$cfg/devices.json")"
test -x "$HOME/Desktop/工创B3_2.3.4_模拟预览.desktop"
grep -F "$new/pi_desktop.py" "$XDG_DATA_HOME/applications/b3-pi-234-demo.desktop" >/dev/null
if python3 -B "$new/pi_desktop.py" launch --mode control --no-browser 2>&1 | grep -q '真实控制只可'; then true; else exit 1; fi
python3 -B "$new/pi_desktop.py" launch --mode demo --no-browser > "$t/ui.log" 2>&1 &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true' EXIT
python3 - <<'PY'
import urllib.request,time,json
base='http://127.0.0.1:18769'
def obj(path):return json.load(urllib.request.urlopen(base+path,timeout=.3))
for _ in range(100):
    try:
        d=obj('/api/state')
        if d['demo'] and d['up']:break
    except OSError:pass
    time.sleep(.025)
else:raise SystemExit('Pi launcher cannot serve simulation')
assert d['app_revision']=='2.3.4' and d['fw'].startswith('2.3')
assert d['sensors']['encoder']['left'] and d['sensors']['encoder']['right']
assert urllib.request.urlopen(base+'/api/frame').headers.get_content_type()=='image/svg+xml'
diag=obj('/serial-diagnostics.json')
assert diag['link_state']=='ready' and diag['serial_stats']['status_ok']>0
assert 'link_events' in diag and 'ticket' not in diag
assert all(urllib.request.urlopen(base+p).status==200 for p in ('/','/app.js','/style.css'))
PY
python3 -B "$new/pi_desktop.py" launch --mode demo --no-browser | grep -q '一个窗口'
kill -TERM "$pid"; wait "$pid" || true
python3 -B "$src/tests/test_logic.py"
python3 -B "$src/tests/verify_uart.py"
python3 -B "$src/tests/test_link.py"
python3 -B "$src/tests/verify_link_faults.py"
printf '%s\n' 'PASS: installed from exact synchronized folder, distinct 2.3.4 XDG icons, old configuration unchanged, official local launcher plus simulation frames/diagnostics, safe duplicates and no-device startup, PTY regression.'
# EOF
