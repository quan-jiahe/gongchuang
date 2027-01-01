@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0"
call "02 双击仅安装到树莓派.cmd" --diagnose %*
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
