@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PY=%~dp0..\..\.venv-yolo\Scripts\python.exe"
echo M07 / 传感器框架自检。仅离线测试，不连接设备。
if exist "%PY%" (
 "%PY%" -B -X utf8 -m unittest discover -s tests -p test_m07.py -v
) else (
 py -3.11 -B -X utf8 -m unittest discover -s tests -p test_m07.py -v
)
set "RC=%ERRORLEVEL%"
if "%RC%"=="0" echo 自检结束。仍需实测标定，不等于实车通过。
if not "%RC%"=="0" echo 自检未通过，请保留窗口中的报错。
if not "%~1"=="--check" pause
exit /b %RC%
