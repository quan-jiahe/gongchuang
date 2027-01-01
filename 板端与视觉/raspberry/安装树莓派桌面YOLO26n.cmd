@echo off
setlocal
chcp 65001 >nul
title YOLO26n COCO 80
pushd "%~dp0" || exit /b 2
set "PYTHONUTF8=1"
"%~dp0..\..\.venv-yolo\Scripts\python.exe" -B install_coco.py
set "RC=%ERRORLEVEL%"
popd
pause
exit /b %RC%
