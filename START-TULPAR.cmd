@echo off
setlocal
if exist "%~dp0START-TULPAR.local.cmd" call "%~dp0START-TULPAR.local.cmd"
if not defined WEBOTS_HOME set "WEBOTS_HOME=C:\Program Files\Webots"
set "TULPAR_WEBOTS=%WEBOTS_HOME%\msys64\mingw64\bin\webotsw.exe"
if not exist "%TULPAR_WEBOTS%" set "TULPAR_WEBOTS=%WEBOTS_HOME%\msys64\mingw64\bin\webots.exe"
if not exist "%TULPAR_WEBOTS%" (
  echo Webots was not found under "%WEBOTS_HOME%".
  pause
  exit /b 1
)
rem Keep evaluation and scripted playback out of the interactive launcher.
pushd "%~dp0"
python -B -m tools.preflight --quick
if errorlevel 1 (
  echo The full check is available in CHECK-TULPAR.cmd. Press K in the classroom for typed input.
  pause
)
popd
set "TULPAR_EVALUATION="
set "TULPAR_AUTO_DEMO=0"
if not defined TULPAR_LLM_BACKEND set "TULPAR_LLM_BACKEND=ollama"
if /I "%TULPAR_LLM_BACKEND%"=="ollama" if not defined TULPAR_OLLAMA_URL (
  where ollama.exe >nul 2>&1
  if not errorlevel 1 (
    set "OLLAMA_HOST=127.0.0.1:11434"
    set "OLLAMA_NO_CLOUD=1"
    powershell.exe -NoProfile -WindowStyle Hidden -Command "try { Invoke-RestMethod 'http://127.0.0.1:11434/api/version' -TimeoutSec 2 -ErrorAction Stop | Out-Null } catch { Start-Process -FilePath 'ollama.exe' -ArgumentList 'serve' -WindowStyle Hidden }"
  )
)
set "TULPAR_WORLD=tulpar_demo.wbt"
if /I "%~1"=="aktobe" set "TULPAR_WORLD=tulpar_aktobe.wbt"
rem Load weights while Webots opens the room. Direct launches use the controller fallback.
set "TULPAR_LAUNCH_PRELOAD="
if /I "%~1"=="aktobe" if /I "%TULPAR_LLM_BACKEND%"=="ollama" (
  where pythonw.exe >nul 2>&1
  if not errorlevel 1 (
    start "" /D "%~dp0" pythonw.exe -B -m core.preload
    if not errorlevel 1 set "TULPAR_LAUNCH_PRELOAD=1"
  )
)
start "" /D "%WEBOTS_HOME%" "%TULPAR_WEBOTS%" --mode=realtime "%~dp0worlds\%TULPAR_WORLD%"
