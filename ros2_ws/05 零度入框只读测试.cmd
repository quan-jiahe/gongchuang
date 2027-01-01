@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
pushd "%~dp0"
title B3 Gate Test - VIEW ONLY
echo 请先关闭其他相机预览。手动确认云台 0 度、前门全开 210 度。
echo 仅相机预览，不控制车轮或舵机。请保持此窗口打开。
echo 在 VNC 画面按回车保存单帧，空格保存前后多帧，看到 SAVED 后按 Q 打包。
"..\.venv-yolo\Scripts\python.exe" -B -X utf8 deploy.py --host 192.168.1.11 --gate-test %*
set "RC=%ERRORLEVEL%"
popd
if not "%~1"=="--check" pause
exit /b %RC%
