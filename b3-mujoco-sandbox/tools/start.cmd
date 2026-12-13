@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYLAUNCHER_ALLOW_INSTALL="
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=false"
set "NoDefaultCurrentDirectoryInExePath=1"
set "B3_HOST="
echo [B3] Checking Python environment...
call :try "%CD%\.venv\Scripts\python.exe"
call :try "%USERPROFILE%\Desktop\B3_MuJoCo_RL\.venv\Scripts\python.exe"
if defined B3_PYTHON call :try "%B3_PYTHON%"
for %%v in (3.12 3.11 3.13) do call :try py.exe -%%v
for %%v in (312 311 313) do call :try "%LOCALAPPDATA%\Programs\Python\Python%%v\python.exe"
call :try "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
call :try python.exe
if not defined B3_HOST (
    echo Need Python 3.11, 3.12 or 3.13 x64. Install Python or set B3_PYTHON to its full python.exe path.
    exit /b 1
)
"%B3_HOST%" %B3_VER% -I -u tools\launch.py "%~1" "%~2"
exit /b %errorlevel%

:try
if defined B3_HOST exit /b 0
if not "%~1"=="py.exe" if not "%~1"=="python.exe" if not exist "%~1" exit /b 1
"%~1" %~2 -I -c "import sys; sys.exit(not ((3,11) <= sys.version_info[:2] <= (3,13) and sys.maxsize > 2**32))" >nul 2>&1
if errorlevel 1 exit /b 1
set "B3_HOST=%~1"
set "B3_VER=%~2"
exit /b 0
