@echo off
cd /d "%~dp0"
title QRF seed repeats - leave this window open
echo Started %date% %time%
echo Quick check first, about 2 minutes...
.venv\Scripts\python.exe src\s29_fair_models.py --quick > overnight_check.txt 2>&1
if errorlevel 1 (
  echo The quick check failed. See overnight_check.txt
  type overnight_check.txt
  pause
  exit /b 1
)
echo Quick check passed. Starting the full run. Closing this window stops it; running this file again continues where it left off.
.venv\Scripts\python.exe src\s29_fair_models.py
echo Finished %date% %time%
pause
