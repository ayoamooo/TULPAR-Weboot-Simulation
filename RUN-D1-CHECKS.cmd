@echo off
setlocal
cd /d "%~dp0"
if exist "%~dp0START-TULPAR.local.cmd" call "%~dp0START-TULPAR.local.cmd"
set "WEBOTS_HOME=C:\Program Files\Webots"
set "TULPAR_AUTO_DEMO=0"
set "TULPAR_EVALUATION=%~1"
if not defined TULPAR_EVALUATION set "TULPAR_EVALUATION=pilot"
python -c "import os, vosk, webrtcvad, win32com.client; from core.evaluation import select_runs; print('Planned runs:', len(select_runs(os.environ['TULPAR_EVALUATION'])))"
if errorlevel 1 (
  echo Check the run ID and install dependencies using python -m pip install -e ".[voice,evaluation]"
  exit /b 1
)
"%WEBOTS_HOME%\msys64\mingw64\bin\webots.exe" --batch --minimize --mode=realtime --stdout --stderr "%~dp0worlds\tulpar_demo.wbt"
exit /b %errorlevel%
