@echo off
rem Lime AI / StoreGuard: set this PC up to run the store 24/7.
rem Double-click it; Windows asks for administrator rights. Safe to run again.
rem
rem   setup-store-pc.bat          always on + starts by itself after a restart + tuned
rem   setup-store-pc.bat nolock   the same, without locking the screen after the automatic sign-in
rem   setup-store-pc.bat undo     turn all of it back off
rem
rem What it changes: scripts\windows\setup-store-pc.ps1 (README, section 4.6).
setlocal
cd /d "%~dp0"
set "SELF=%~f0"
set "MODE=%~1"
if "%MODE%"=="" set "MODE=setup"

rem fltmc only works with administrator rights.
fltmc >nul 2>&1
if errorlevel 1 (
    echo Asking Windows for administrator rights...
    rem cmd /c ""<this file>" <mode>": works with ( ) ' & in the folder name.
    powershell -NoProfile -Command "$q = [char]34; Start-Process -FilePath $env:ComSpec -ArgumentList ('/c ' + $q + $q + $env:SELF + $q + ' ' + $env:MODE + $q) -Verb RunAs"
    if errorlevel 1 pause
    exit /b
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows\setup-store-pc.ps1" -Mode %MODE%
echo.
pause
