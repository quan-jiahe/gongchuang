@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  powershell.exe -NoProfile -File "%~dp0setup.ps1"
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m b3 view --stage match --camera free --team red --spawn 1
if not errorlevel 1 exit /b 0
:failed
echo See README.md for setup and diagnostics.
pause
exit /b 1

