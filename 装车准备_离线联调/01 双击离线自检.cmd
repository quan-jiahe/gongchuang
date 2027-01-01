@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
pushd "%~dp0" || exit /b 2
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PY=%CD%\..\.venv-yolo\Scripts\python.exe"
if not exist "%PY%" (
  echo Missing: 工创\.venv-yolo\Scripts\python.exe
  popd
  if "%~1"=="" pause
  exit /b 2
)
"%PY%" -B -X utf8 -u app.py check
set "rc=%errorlevel%"
popd
if "%~1"=="" pause
exit /b %rc%
