@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install-desktop.ps1"
if errorlevel 1 (
  echo Desktop installation failed. See the message above.
  pause
  exit /b 1
)
endlocal
