@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
set "f=%~f1"
pushd "%~dp0" || exit /b 2
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PY=%CD%\..\.venv-yolo\Scripts\python.exe"
if defined f (
 "%PY%" -B -X utf8 app.py replay "%f%"
) else (
 "%PY%" -B -X utf8 app.py replay inputs\team1_start1.jsonl --fixture
)
set "rc=%errorlevel%"
popd
if "%~2"=="" pause
exit /b %rc%
