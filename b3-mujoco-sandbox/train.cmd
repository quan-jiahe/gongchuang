@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  powershell.exe -NoProfile -File "%~dp0setup.ps1"
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m b3 train --stage solo --steps 32768 --workers 2 --run runs\warmup-%RANDOM%
if not errorlevel 1 goto done
:failed
echo See README.md for setup and diagnostics.
:done
pause

