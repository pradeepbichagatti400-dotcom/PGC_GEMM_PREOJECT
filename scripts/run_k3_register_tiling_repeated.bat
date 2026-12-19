
@echo off
setlocal EnableDelayedExpansion

set "EXE=build\gemm_k3_register_tiling_fp32.exe"
set "CONFIG=experiments\configs\workloads.csv"
set "OUT=experiments\raw_results\k3_register_tiling_repeated_trials.txt"
set "TEMP_RESULT=%TEMP%\k3_register_tiling_trial_result.txt"

set /a TOTAL=0
set /a PASSED=0
set /a FAILED=0

if not exist "%EXE%" (
    echo ERROR: K3 register-tiling executable not found.
    exit /b 1
)

if not exist "%CONFIG%" (
    echo ERROR: Workload configuration not found.
    exit /b 1
)

if exist "%OUT%" del "%OUT%"

echo ==========================================
echo K3 REGISTER-TILING REPEATED BENCHMARK
echo ==========================================
echo Trials: 5
echo Workloads per trial: 16
echo Total executions: 80
echo.

for /L %%t in (1,1,5) do (

    echo ==========================================
    echo TRIAL %%t
    echo ==========================================

    for /f "skip=1 tokens=1-5 delims=," %%a in (%CONFIG%) do (

        set "ID=%%a"
        set "M=%%b"
        set "N=%%c"
        set "K=%%d"

        echo.
        echo Trial %%t - !ID!: M=!M! N=!N! K=!K!

        echo ===== Trial %%t - !ID!: M=!M! N=!N! K=!K! ===== >> "%OUT%"

        "%EXE%" !M! !N! !K! 100 > "%TEMP_RESULT%" 2>&1

        type "%TEMP_RESULT%"
        type "%TEMP_RESULT%" >> "%OUT%"

        findstr /C:"Correctness: PASS" "%TEMP_RESULT%" >nul

        if !errorlevel! equ 0 (
            echo Result: PASS
            set /a PASSED+=1
        ) else (
            echo Result: FAIL
            set /a FAILED+=1
        )

        set /a TOTAL+=1
    )
)

del "%TEMP_RESULT%" 2>nul

echo.
echo ==========================================
echo K3 REGISTER-TILING REPEATED BENCHMARK SUMMARY
echo ==========================================
echo Total executions: !TOTAL!
echo Passed: !PASSED!
echo Failed: !FAILED!

echo.
if !TOTAL! equ 80 if !PASSED! equ 80 (
    echo All 80 benchmark executions passed.
) else (
    echo WARNING: Some benchmark executions failed.
)

echo Results saved to %OUT%

endlocal
