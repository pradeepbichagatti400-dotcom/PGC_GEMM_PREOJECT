```bat
@echo off
setlocal EnableDelayedExpansion

cd /d "%~dp0"

set "INPUT=experiments\configs\workloads.csv"
set "OUTPUT=experiments\raw_results\k1_repeated_trials.txt"
set "TRIALS=5"
set "ITERATIONS=100"

if not exist "%INPUT%" (
    echo ERROR: Workload CSV not found.
    exit /b 1
)

if not exist "build\gemm_naive_fp32.exe" (
    echo ERROR: K1 executable not found.
    exit /b 1
)

if exist "%OUTPUT%" (
    echo ERROR: Output already exists. Rename or back it up first.
    exit /b 1
)

set /a TOTAL=0
set /a PASSED=0
set /a FAILED=0

echo K1 REPEATED BENCHMARK
echo Trials per workload: %TRIALS%
echo Iterations per trial: %ITERATIONS%
echo Started: %DATE% %TIME%
echo. > "%OUTPUT%"

for /f "usebackq skip=1 tokens=1-4 delims=," %%A in ("%INPUT%") do (
    if not "%%A"=="" (
        for /L %%T in (1,1,%TRIALS%) do (
            call :RUN_TRIAL %%A %%B %%C %%D %%T
        )
    )
)

echo.
echo ==============================
echo TOTAL TRIALS: !TOTAL!
echo PASSED:       !PASSED!
echo FAILED:       !FAILED!
echo ==============================

echo.>> "%OUTPUT%"
echo TOTAL TRIALS: !TOTAL!>> "%OUTPUT%"
echo PASSED: !PASSED!>> "%OUTPUT%"
echo FAILED: !FAILED!>> "%OUTPUT%"

if not "!FAILED!"=="0" exit /b 1
exit /b 0

:RUN_TRIAL
set "ID=%~1"
set "M=%~2"
set "N=%~3"
set "K=%~4"
set "TRIAL=%~5"
set "TEMPFILE=%TEMP%\k1_trial_%RANDOM%_%RANDOM%.txt"

set /a TOTAL+=1

echo Running !ID! - Trial !TRIAL! of %TRIALS% ...

build\gemm_naive_fp32.exe !M! !N! !K! %ITERATIONS% > "!TEMPFILE!" 2>&1
set "RC=!ERRORLEVEL!"

type "!TEMPFILE!" >> "%OUTPUT%"

findstr /C:"Correctness: PASS" "!TEMPFILE!" >nul

if "!RC!"=="0" (
    if not errorlevel 1 (
        set /a PASSED+=1
        echo STATUS: PASS
        echo STATUS: PASS>> "%OUTPUT%"
    ) else (
        set /a FAILED+=1
        echo STATUS: FAIL - correctness not confirmed
        echo STATUS: FAIL - correctness not confirmed>> "%OUTPUT%"
    )
) else (
    set /a FAILED+=1
    echo STATUS: FAIL - executable error
    echo STATUS: FAIL - executable error>> "%OUTPUT%"
)

echo.>> "%OUTPUT%"
del "!TEMPFILE!" >nul 2>&1
exit /b
```