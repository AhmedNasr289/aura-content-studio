@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    powershell -ExecutionPolicy Bypass -File "%~dp0launch_studio.ps1"
) else (
    echo [AURA Content Studio] First-time setup detected — running install.ps1...
    powershell -ExecutionPolicy Bypass -File "%~dp0install.ps1"
)
endlocal
