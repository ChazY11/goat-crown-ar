@echo off
setlocal

cd /d "%~dp0\.."

if not exist ".venv-crown-ar\Scripts\python.exe" (
  echo Environment not found. Running first-time setup...
  call "tools\install_crown_ar.bat"
  if errorlevel 1 exit /b 1
)

echo Starting Gesture Crown AR...
".venv-crown-ar\Scripts\python.exe" "tools\crown_ar.py"
if errorlevel 1 (
  echo.
  echo The AR app exited with an error.
  pause
)
