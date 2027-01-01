@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
"%~dp0..\.venv-yolo\Scripts\python.exe" -B -X utf8 "%~dp0offline_tests.py" 08
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo B3_DEMO08_CHECK_REQUIRED
if not "%~1"=="--check" pause
exit /b %RC%
