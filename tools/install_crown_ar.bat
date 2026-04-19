@echo off
setlocal

cd /d "%~dp0\.."

if not exist ".venv-crown-ar\Scripts\python.exe" (
  echo [1/3] Creating local virtual environment...
  py -3.14 -m venv .venv-crown-ar
  if errorlevel 1 (
    echo Failed to create the virtual environment.
    pause
    exit /b 1
  )
)

echo [2/3] Upgrading pip...
".venv-crown-ar\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 (
  echo Failed while upgrading pip.
  pause
  exit /b 1
)

echo [3/3] Installing AR dependencies...
".venv-crown-ar\Scripts\python.exe" -m pip install -r "tools\requirements-crown-ar.txt"
if errorlevel 1 (
  echo Failed while installing dependencies.
  pause
  exit /b 1
)

echo.
echo Setup complete. You can now double-click tools\run_crown_ar.bat
pause
