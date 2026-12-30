@echo off
cd /d "%~dp0.."
where python >nul 2>nul
if not errorlevel 1 (
  start "" /B python -u alesha\server.py
) else (
  start "" /B py -3 -u alesha\server.py
)
