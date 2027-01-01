#!/bin/sh
set -eu
cd "$(dirname -- "$0")"
command -v python3 >/dev/null || { printf '%s\n' '请先安装 Raspberry Pi OS 的 Python 3。' >&2; exit 1; }
exec python3 -B pi_desktop.py install
