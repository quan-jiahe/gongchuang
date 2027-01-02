@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0"
"..\.venv-yolo\Scripts\python.exe" -B -X utf8 deploy.py --recover-gate %*
set "RC=%ERRORLEVEL%"
popd
if not "%~1"=="--check" pause
exit /b %RC%
