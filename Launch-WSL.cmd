@echo off
setlocal
if not exist "%~dp0wolfai-launcher" (
  echo Extract the complete WolfAI ZIP before running this.
  pause
  exit /b 2
)
echo Starting WolfAI in your default WSL2 distribution.
echo Copy the localhost URL it prints into your Windows browser.
echo Keep this window open while you play.
wsl.exe --cd "%~dp0." --exec bash -c "./wolfai-launcher --no-open"
if errorlevel 1 pause
