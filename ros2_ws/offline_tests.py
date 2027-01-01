"""Windows offline test entry points. Keep cmd.exe out of test dispatch."""
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
FIRST = (
    'tests/test_race_button.py',
    'tests/test_race_driver.py',
    'tests/test_green_check.py',
    'tests/test_race_zone.py',
    'tests/test_race_view.py',
    'tests/test_gate_loop.py',
    'tests/test_fork_preview.py',
    'green_demo.py',
    'tests/check_race.py',
)
CONTINUOUS = (
    'tests/test_finish_view.py',
    'tests/test_finish_node.py',
    'tests/test_recording.py',
    'tests/check_finish.py',
)


def main(demo):
    if demo == '08':
        print('Demo 08 仅离线，先回归首趟，再测连续运输和危险块检测', flush=True)
    print('Demo 07 仅离线测试，无串口、相机或网络访问', flush=True)
    for stage, scripts in (('07', FIRST), ('08', CONTINUOUS)):
        for script in scripts:
            result = subprocess.run(
                [sys.executable, '-B', '-X', 'utf8', script], cwd=ROOT
            )
            if result.returncode:
                print(f'测试失败 {script}，退出码 {result.returncode}', flush=True)
                return result.returncode
        print(f'B3_DEMO{stage}_ALL_OK', flush=True)
        if stage == demo:
            return 0


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in ('07', '08'):
        raise SystemExit('请选择 Demo 07 或 08')
    raise SystemExit(main(sys.argv[1]))
