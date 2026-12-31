@echo off
setlocal
title KVMem Fly Mode (Chinese)
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows\start-skydive.ps1" -Language zh-CN %*
set "skydive_exit=%errorlevel%"
if not "%skydive_exit%"=="0" (
    echo.
    echo KVMem Fly Mode could not start. Read the message above for details.
    pause
)
exit /b %skydive_exit%
