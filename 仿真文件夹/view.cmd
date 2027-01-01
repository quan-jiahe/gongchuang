@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || (echo Cannot enter the project folder. & pause & exit /b 1)
call tools\start.cmd view "%~1"
set "rc=%errorlevel%"
popd
if not "%rc%"=="0" echo B3 failed. See the message above and README.md.
if not "%rc%"=="0" if "%~1"=="" pause
exit /b %rc%
