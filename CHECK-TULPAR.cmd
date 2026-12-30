@echo off
setlocal
pushd "%~dp0"
if exist "START-TULPAR.local.cmd" call "START-TULPAR.local.cmd"
python -B -m tools.preflight
set "result=%errorlevel%"
popd
if /I not "%~1"=="--no-pause" pause
exit /b %result%
