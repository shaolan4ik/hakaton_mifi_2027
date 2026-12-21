@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Run-MarketScreener.ps1" %*
exit /b %errorlevel%
