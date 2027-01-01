@echo off
setlocal
chcp 65001 >nul
title B3 SSH - Read pick logs
pushd "%~dp0"
"..\.venv-yolo\Scripts\python.exe" -B -X utf8 fetch_pick.py
if errorlevel 1 pause
popd
