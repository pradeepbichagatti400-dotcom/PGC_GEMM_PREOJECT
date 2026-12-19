
@echo off
setlocal EnableExtensions EnableDelayedExpansion

set "REGISTER=build\gemm_k3_register_tiling_fp32.exe"
set "VECTORIZED=build\gemm_k3_vectorized_b_load_fp32.exe"
set "OUT=experiments\raw_results\k3_register_vs_vectorized_paired_stability_trials.txt"
set "TEMP_RESULT=%TEMP%\k3_register_vs_vectorized_result.txt"

if not exist "%REGISTER%" (
    echo ERROR: Register tiling executable not found.
    exit /b 1
)

if not exist "%VECTORIZED%" (
    echo ERROR: Vectorized B-load executable not found.
    exit /b 1
)

if exist "%OUT%" del "%OUT%"

for %%W in (W01 W02 W05 W08) do (

    if "%%W"=="W01" (
        set "M=128"
        set "N=128"
        set "K=128"
    )

    if "%%W"=="W02" (
        set "M=256"
        set "N=256"
        set "K=256"
    )

    if "%%W"=="W05" (
        set "M=128"
        set "N=128"
        set "K=64"
    )

    if "%%W"=="W08" (
        set "M=512"
        set "N=64"
        set "K=512"
    )

    echo Running %%W...

    for /L %%T in (1,1,30) do (

        set /a ORDER=%%T %% 2

        if !ORDER! equ 1 (
            call :RUN_ONE REGISTER "%REGISTER%" !M! !N! !K! %%W %%T
            if errorlevel 1 exit /b 1

            call :RUN_ONE VECTORIZED "%VECTORIZED%" !M! !N! !K! %%W %%T
            if errorlevel 1 exit /b 1
        ) else (
            call :RUN_ONE VECTORIZED "%VECTORIZED%" !M! !N! !K! %%W %%T
            if errorlevel 1 exit /b 1

            call :RUN_ONE REGISTER "%REGISTER%" !M! !N! !K! %%W %%T
            if errorlevel 1 exit /b 1
        )
    )
)

del "%TEMP_RESULT%" 2>nul

echo.
echo ==========================================
echo K3 REGISTER VS VECTORIZED B-LOAD
echo PAIRED STABILITY BENCHMARK COMPLETED
echo ==========================================
echo Workloads: 4
echo Paired trials per workload: 30
echo Total paired trials: 120
echo Total executions: 240
echo Correctness: All passed
echo Results: %OUT%
echo ==========================================

exit /b 0

:RUN_ONE
>>"%OUT%" echo ===== %~6 %~1 Trial %~7 =====

"%~2" %~3 %~4 %~5 100 > "%TEMP_RESULT%" 2>&1

findstr /C:"Correctness: PASS" "%TEMP_RESULT%" >nul

if errorlevel 1 (
    type "%TEMP_RESULT%" >> "%OUT%"
    >>"%OUT%" echo BENCHMARK FAILED
    echo ERROR: A benchmark execution failed.
    echo Check: %OUT%
    exit /b 1
)

type "%TEMP_RESULT%" >> "%OUT%"
exit /b 0
