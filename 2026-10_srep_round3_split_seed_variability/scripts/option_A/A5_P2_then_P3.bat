@echo off
setlocal
rem Round 3, option A: P2 (repeated partitions) then P3 (init seeds), back to back.
rem No key press between the two stages. Activate the alzheimers conda env first.
rem Add --dry-run to check both stages without training anything.
rem P3 runs even if some P2 runs failed (P3 does not depend on P2); rerunning this
rem file later retries only what is missing in either stage.
cd /d "%~dp0..\.."
rem Keep the laptop awake on mains power for the length of the queue.
powercfg /change standby-timeout-ac 0 >nul 2>&1
powercfg /change hibernate-timeout-ac 0 >nul 2>&1
python run_stage.py --option A --stage P2 %*
set RC2=%ERRORLEVEL%
python run_stage.py --option A --stage P3 %*
set RC3=%ERRORLEVEL%
set RC=%RC3%
if not "%RC2%"=="0" set RC=%RC2%
echo.
echo P2 exit code %RC2%, P3 exit code %RC3%. 0 = everything OK. Logs are in console_logs\.
pause
endlocal & exit /b %RC%
