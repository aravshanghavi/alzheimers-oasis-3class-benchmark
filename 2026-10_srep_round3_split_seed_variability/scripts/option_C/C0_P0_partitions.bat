@echo off
setlocal
rem Round 3, option C, stage P0. Freeze and audit partitions. CPU, a few minutes.
rem Activate the alzheimers conda env first, then run this file.
rem Add --dry-run to see what would run without training anything.
cd /d "%~dp0..\.."
python run_stage.py --option C --stage P0 %*
set RC=%ERRORLEVEL%
echo.
echo Finished with exit code %RC%. 0 = everything OK. The full log is in console_logs\.
pause
endlocal & exit /b %RC%
