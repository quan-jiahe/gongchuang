@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
pushd "%~dp0"
set "B3PY=%~dp0..\..\.venv-yolo\Scripts\python.exe"
if exist "%B3PY%" goto known
where py >nul 2>nul
if errorlevel 1 goto fallback
py -3 -B pi_deploy_only.py %*
goto end
:known
"%B3PY%" -B pi_deploy_only.py %*
goto end
:fallback
python -B pi_deploy_only.py %*
:end
set "RC=%ERRORLEVEL%"
popd
if /I not "%~1"=="--check" if /I not "%~2"=="--check" pause
exit /b %RC%
