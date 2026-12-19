@echo off
setlocal

cd /d "%~dp0"

set "EXE=build\gemm_naive_fp32.exe"
set "OUT=experiments\raw_results\k1_automated_run.txt"

if not exist "%EXE%" (
    echo ERROR: K1 executable not found: %EXE%
    exit /b 1
)

echo K1 AUTOMATED VALIDATION > "%OUT%"
echo Date: %DATE% %TIME% >> "%OUT%"
echo. >> "%OUT%"

call :run 256 256 256
call :run 257 259 263
call :run 128 512 256
call :run 1024 1024 1024
call :run 1 1 1
call :run 1 1024 512
call :run 1024 1 512

echo.
echo Validation run complete.
echo Results saved to %OUT%
type "%OUT%"
exit /b

:run
echo ---------------------------------------- >> "%OUT%"
echo Testing M=%1 N=%2 K=%3
echo ----------------------------------------
echo Testing M=%1 N=%2 K=%3 >> "%OUT%"
"%EXE%" %1 %2 %3 100 >> "%OUT%" 2>&1
if errorlevel 1 (
    echo ERROR: Test failed for %1 %2 %3
    echo RUNNER_ERROR >> "%OUT%"
)
echo. >> "%OUT%"
exit /b