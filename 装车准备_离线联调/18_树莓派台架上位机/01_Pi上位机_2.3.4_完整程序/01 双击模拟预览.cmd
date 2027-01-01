@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
pushd "%~dp0"
if exist "..\..\..\.venv-yolo\Scripts\python.exe" (
  "..\..\..\.venv-yolo\Scripts\python.exe" -B preview.py
  goto end
)
where py >nul 2>nul
if errorlevel 1 goto python
py -3 -B preview.py
goto end
:python
python -B preview.py
:end
popd
pause
