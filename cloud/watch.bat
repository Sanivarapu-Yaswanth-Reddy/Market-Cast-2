@echo off
REM Prints the state of the latest Vertex AI jobs every 3 minutes until you close the window (Ctrl+C).
REM Read-only: it never starts, stops or changes a job.
cd /d "%~dp0.."
:loop
echo.
echo ===== %date% %time% =====
call "%~dp0..\CLOUD.bat" status
timeout /t 180 /nobreak >nul
goto loop
