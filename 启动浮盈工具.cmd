@echo off
cd /d "%~dp0"
setlocal
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" -B mt5_video_overlay_editor.py
if errorlevel 1 pause
