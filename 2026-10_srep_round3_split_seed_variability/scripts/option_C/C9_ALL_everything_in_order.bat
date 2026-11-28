@echo off
setlocal
rem Round 3, option C, stage ALL. P0 -> P1 -> P2 -> P3 -> P4, stops at a failed gate.
rem Activate the alzheimers conda env first, then run this file.
rem Add --dry-run to see what would run without training anything.
cd /d "%~dp0..\.."
rem Keep the laptop awake on mains power for the length of the queue.
powercfg /change standby-timeout-ac 0 >nul 2>&1
powercfg /change hibernate-timeout-ac 0 >nul 2>&1
python run_stage.py --option C --stage ALL %*
set RC=%ERRORLEVEL%
echo.
echo Finished with exit code %RC%. 0 = everything OK. The full log is in console_logs\.
pause
endlocal & exit /b %RC%
