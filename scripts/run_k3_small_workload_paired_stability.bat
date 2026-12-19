
@echo off
setlocal EnableDelayedExpansion

set "CONTROL=build\gemm_optimized_tiled_fp32.exe"
set "REGISTER=build\gemm_k3_register_tiling_fp32.exe"
set "OUT=experiments\raw_results\k3_small_workload_paired_stability_trials.txt"
set "TEMP_RESULT=%TEMP%\k3_paired_stability_result.txt"

if not exist "%CONTROL%" exit /b 1
if not exist "%REGISTER%" exit /b 1

if exist "%OUT%" del "%OUT%"

for %%W in (W01 W05) do (

    if "%%W"=="W01" (
        set "M=128"
        set "N=128"
        set "K=128"
    )

    if "%%W"=="W05" (
        set "M=128"
        set "N=128"
        set "K=64"
    )

    for /L %%T in (1,1,30) do (

        set /a ORDER=%%T %% 2

        if !ORDER! equ 1 (
            call :RUN_ONE CONTROL "%CONTROL%" !M! !N! !K! %%W %%T
            if errorlevel 1 exit /b 1

            call :RUN_ONE REGISTER "%REGISTER%" !M! !N! !K! %%W %%T
            if errorlevel 1 exit /b 1
        ) else (
            call :RUN_ONE REGISTER "%REGISTER%" !M! !N! !K! %%W %%T
            if errorlevel 1 exit /b 1

            call :RUN_ONE CONTROL "%CONTROL%" !M! !N! !K! %%W %%T
            if errorlevel 1 exit /b 1
        )
    )
)

del "%TEMP_RESULT%" 2>nul

echo ==========================================
echo K3 PAIRED STABILITY BENCHMARK COMPLETED
echo Workloads: 2
echo Paired trials per workload: 30
echo Total executions: 120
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
    echo ERROR: A benchmark execution failed. Check the raw results file.
    exit /b 1
)

type "%TEMP_RESULT%" >> "%OUT%"
exit /b 0
