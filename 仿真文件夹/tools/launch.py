"""Portable Windows entry point. No PowerShell scripts, policy changes or global pip."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".venv"


def probe(mode):
    """Check an isolated venv rather than trusting a stale python.exe."""
    from importlib.metadata import version
    if sys.prefix == sys.base_prefix or not (3, 11) <= sys.version_info[:2] <= (3, 13) or sys.maxsize <= 2**32:
        return 1
    import mujoco.viewer
    import gymnasium
    import numpy
    from PIL import Image
    if mode == "train":
        from importlib.util import find_spec
        if find_spec("torch") is None or find_spec("stable_baselines3") is None:
            return 1
    expected = {"mujoco": "3.17.0", "gymnasium": "1.4.0", "stable-baselines3": "2.9.2"}
    if any(version(k) != v for k, v in expected.items()):
        return 1
    for name, start, end in (("numpy", (1, 26), (3, 0)), ("torch", (2, 8), (3, 0)), ("Pillow", (10, 0), (999, 0))):
        major_minor = tuple(map(int, version(name).split(".")[:2]))
        if not start <= major_minor < end:
            return 1
    return 0


def ready(exe, mode):
    if not exe.is_file():
        return False
    try:
        return subprocess.call([exe, "-I", __file__, "probe", mode],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0
    except OSError:
        return False


def choose(mode):
    exe = LOCAL / "Scripts" / "python.exe"
    if ready(exe, mode):
        return exe
    raise RuntimeError("Local .venv is missing or incompatible. See 00 仿真与训练交接.md. Nothing was downloaded.")


def main(mode, flag):
    if mode == "probe":
        return probe(flag)
    if (mode, flag) not in {("view", ""), ("train", ""), ("view", "--doctor"), ("view", "--smoke"), ("train", "--smoke"), ("train", "--doctor")}:
        print("Usage: view.cmd [--doctor|--smoke]   or   train.cmd [--doctor|--smoke]")
        return 2
    # A redirected Windows console can otherwise mix GBK launcher and UTF-8 child output.
    if not sys.stdout.isatty():
        for stream in (sys.stdout, sys.stderr):
            stream.reconfigure(encoding='utf-8', errors='replace')
        os.environ['PYTHONIOENCODING'] = 'utf-8'
    os.chdir(ROOT)
    exe = choose(mode)
    print("[B3] Python:", exe)
    print("[B3] 项目目录:", ROOT)
    base = [exe, "-u", "-m", "b3"]
    if mode == "view" or flag == "--doctor":
        run = ["doctor"] if flag == "--doctor" else ["view", "--preview"]
        if flag == "--smoke":
            run.append("--ui-check")
        return subprocess.call(base + run + ["--stage", "match", "--camera", "free",
                                             "--team", "red", "--spawn", "1"])
    train = base + ["train", "--stage", "solo", "--workers", "2", "--preview",
                    "--device", "cuda", "--camera", "follow"]
    if flag:
        with tempfile.TemporaryDirectory(prefix="b3-check-") as dest:
            subprocess.run(train + ["--steps", "1024", "--ui-check", "--run", dest], check=True)
            return subprocess.call(base + ["eval", "--stage", "solo", "--episodes", "1",
                                           "--seconds", "1", "--policy", Path(dest) / "policy.zip"])
    out = Path("runs") / ("warmup-" + uuid.uuid4().hex[:10])
    print("[B3] 双进程采样 | CUDA 训练 | 更新策略预览 | 保存位置:", out)
    return subprocess.call(train + ["--steps", "32768", "--run", out])


if __name__ == "__main__":
    try:
        sys.exit(main(*sys.argv[1:]))
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print("[B3] Failed:", exc)
        print("Check available disk space, network for first install, or retry in a fresh folder.")
        sys.exit(1)
