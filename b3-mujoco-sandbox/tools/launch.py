"""Portable Windows entry point. No PowerShell scripts, policy changes or global pip."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".venv"
DESKTOP = Path.home() / "Desktop" / "B3_MuJoCo_RL" / ".venv"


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
        from stable_baselines3 import PPO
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
    for env in dict.fromkeys((LOCAL, DESKTOP)):
        exe = env / "Scripts" / "python.exe"
        if ready(exe, mode):
            return exe
    # Never change the Desktop fallback, an unrelated directory or global Python.
    exe = LOCAL / "Scripts" / "python.exe"
    if LOCAL.resolve() != LOCAL or (LOCAL.exists() and not (LOCAL / "pyvenv.cfg").is_file()):
        raise RuntimeError("Existing .venv is not a normal local virtual environment. Use a clean folder.")
    print("[B3] Preparing a private .venv. First install requires network access and may take several minutes.")
    if not exe.is_file():
        subprocess.run([sys.executable, "-I", "-m", "venv", LOCAL], check=True)
    verify = "import pathlib,sys;sys.exit(sys.prefix==sys.base_prefix or pathlib.Path(sys.prefix).resolve()!=pathlib.Path(sys.argv[1]).resolve())"
    subprocess.run([exe, "-I", "-c", verify, LOCAL], check=True)
    subprocess.run([exe, "-I", "-m", "pip", "--isolated", "--require-virtualenv", "install",
                    "--disable-pip-version-check", "-r", ROOT / "requirements.txt"], check=True)
    if not ready(exe, mode):
        raise RuntimeError("Dependency check failed. Check the Python version and the .venv installation.")
    return exe


def main(mode, flag):
    if mode == "probe":
        return probe(flag)
    if (mode, flag) not in {("view", ""), ("train", ""), ("view", "--doctor"), ("train", "--smoke")}:
        print("Usage: view.cmd [--doctor]   or   train.cmd [--smoke]")
        return 2
    os.chdir(ROOT)
    exe = choose(mode)
    print("[B3] Python:", exe)
    print("[B3] Project:", ROOT)
    base = [exe, "-u", "-m", "b3"]
    if mode == "view":
        return subprocess.call(base + ["doctor" if flag else "view", "--stage", "match",
                                       "--camera", "free", "--team", "red", "--spawn", "1"])
    if flag:
        with tempfile.TemporaryDirectory(prefix="b3-check-") as dest:
            subprocess.run(base + ["train", "--stage", "solo", "--steps", "256",
                                    "--workers", "1", "--run", dest], check=True)
            return subprocess.call(base + ["eval", "--stage", "solo", "--episodes", "1",
                                           "--seconds", "1", "--policy", Path(dest) / "policy.zip"])
    out = Path("runs") / ("warmup-" + uuid.uuid4().hex[:10])
    print("[B3] Saving to", out)
    return subprocess.call(base + ["train", "--stage", "solo", "--steps", "32768",
                                   "--workers", "2", "--run", out])


if __name__ == "__main__":
    try:
        sys.exit(main(*sys.argv[1:]))
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print("[B3] Failed:", exc)
        print("Check available disk space, network for first install, or retry in a fresh folder.")
        sys.exit(1)
