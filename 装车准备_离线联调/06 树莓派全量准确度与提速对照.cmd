@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
pushd "%~dp0" || exit /b 2
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PY=%CD%\..\.venv-yolo\Scripts\python.exe"
if "%~1"=="" (
 "%PY%" -B -X utf8 -u paired_login.py
) else (
 "%PY%" -B -X utf8 -u paired_login.py "%~1"
)
set "rc=%errorlevel%"
popd
if not "%~1"=="--check-only" pause
exit /b %rc%
