
@echo off
setlocal EnableDelayedExpansion

set "CSV=experiments\configs\workloads.csv"
set "EXE=build\gemm_optimized_tiled_fp32.exe"
set "OUT=experiments\raw_results\k3_repeated_trials.txt"
set "TEMPFILE=%TEMP%\k3_trial_result.txt"

if not exist "%CSV%" (
    echo ERROR: Workload CSV not found.
    exit /b 1
)

if not exist "%EXE%" (
    echo ERROR: K3 executable not found.
    exit /b 1
)

echo K3 OFFICIAL REPEATED BENCHMARK > "%OUT%"
echo Date: %DATE% %TIME% >> "%OUT%"
echo Trials per workload: 5 >> "%OUT%"
echo GPU iterations per trial: 100 >> "%OUT%"

set /a RUNS=0
set /a PASS=0
set /a FAIL=0

for /L %%T in (1,1,5) do (
    echo.
    echo ==========================================
    echo STARTING TRIAL %%T OF 5
    echo ==========================================

    echo. >> "%OUT%"
    echo ========================================== >> "%OUT%"
    echo TRIAL %%T OF 5 >> "%OUT%"
    echo ========================================== >> "%OUT%"

    for /f "usebackq skip=1 tokens=1-5 delims=," %%A in ("%CSV%") do (
        set /a RUNS+=1

        echo Running Trial %%T - %%A: M=%%B N=%%C K=%%D

        "%EXE%" %%B %%C %%D 100 > "%TEMPFILE%" 2>&1
        set "RC=!errorlevel!"

        echo. >> "%OUT%"
        echo ===== Trial %%T - %%A: M=%%B N=%%C K=%%D ===== >> "%OUT%"
        type "%TEMPFILE%" >> "%OUT%"

        if not "!RC!"=="0" (
            echo FAILED: Trial %%T - %%A execution error
            set /a FAIL+=1
        ) else (
            findstr /X /C:"Correctness: PASS" "%TEMPFILE%" >nul
            if errorlevel 1 (
                echo FAILED: Trial %%T - %%A correctness error
                set /a FAIL+=1
            ) else (
                echo PASSED: Trial %%T - %%A
                set /a PASS+=1
            )
        )
    )
)

echo.
echo ==========================================
echo K3 REPEATED BENCHMARK SUMMARY
echo ==========================================
echo Total executions: !RUNS!
echo Passed: !PASS!
echo Failed: !FAIL!

echo. >> "%OUT%"
echo ========================================== >> "%OUT%"
echo K3 REPEATED BENCHMARK SUMMARY >> "%OUT%"
echo Total executions: !RUNS! >> "%OUT%"
echo Passed: !PASS! >> "%OUT%"
echo Failed: !FAIL! >> "%OUT%"

del "%TEMPFILE%" 2>nul

if not "!RUNS!"=="80" exit /b 1
if not "!FAIL!"=="0" exit /b 1

echo.
echo All 80 K3 benchmark executions passed.
echo Results saved to %OUT%

endlocal
