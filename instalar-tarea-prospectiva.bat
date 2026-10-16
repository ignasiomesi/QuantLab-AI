@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0backend\scripts\install_prospective_task.ps1" %*
exit /b %ERRORLEVEL%
