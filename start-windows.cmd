@echo off
setlocal
cd /d "%~dp0"
set "SF_PY=%~dp0.venv\Scripts\python.exe"
if exist "%~dp0.venv39\Scripts\python.exe" set "SF_PY=%~dp0.venv39\Scripts\python.exe"
if not exist "%SF_PY%" (
  echo Python environment not found. Run the installer first.
  pause
  exit /b 1
)
where node.exe >nul 2>nul || (echo Node.js was not found. Install Node.js LTS and try again. & pause & exit /b 1)
start "SenseForge capture - close to stop" cmd /k ""%SF_PY%" "%~dp0daemon\senseforge_daemon.py" --backend realsense --no-start"
start "SenseForge web - close to stop" cmd /k "cd /d "%~dp0" && npm.cmd run dev -- --host 127.0.0.1 --strictPort"
powershell -NoProfile -Command "$ok=$false; for($i=0;$i -lt 40;$i++){try{$r=Invoke-WebRequest -UseBasicParsing -TimeoutSec 1 http://127.0.0.1:5173/; if($r.StatusCode -eq 200){$ok=$true; break}}catch{}; Start-Sleep -Milliseconds 500}; if($ok){Start-Process 'http://127.0.0.1:5173/'}else{Write-Host 'Could not open SenseForge. Check the web window for errors.'; Read-Host 'Press Enter'}"
endlocal
