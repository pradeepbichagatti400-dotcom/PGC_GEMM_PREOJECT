@echo off
setlocal EnableDelayedExpansion

set "CONTROL=build\gemm_optimized_tiled_fp32.exe"
set "REGISTER=build\gemm_k3_register_tiling_fp32.exe"
set "OUT=experiments\raw_results\k3_small_workload_stability_trials.txt"
set "TEMP_RESULT=%TEMP%\k3_small_workload_result.txt"

if not exist "%CONTROL%" (
    echo ERROR: K3 control executable not found.
    exit /b 1
)

if not exist "%REGISTER%" (
    echo ERROR: K3 register-tiling executable not found.
    exit /b 1
)

if exist "%OUT%" del "%OUT%"

echo K3 SMALL-WORKLOAD STABILITY TEST
echo Trials per kernel: 20
echo Workloads: W01 and W05
echo GPU iterations per execution: 100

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

    for %%V in (CONTROL REGISTER) do (

        if "%%V"=="CONTROL" (
            set "EXE=%CONTROL%"
        ) else (
            set "EXE=%REGISTER%"
        )

        for /L %%T in (1,1,20) do (

            echo Running %%W - %%V - Trial %%T

            echo ===== %%W %%V Trial %%T ===== >> "%OUT%"

            "!EXE!" !M! !N! !K! 100 > "%TEMP_RESULT%" 2>&1

            type "%TEMP_RESULT%"
            type "%TEMP_RESULT%" >> "%OUT%"

            findstr /C:"Correctness: PASS" "%TEMP_RESULT%" >nul

            if errorlevel 1 (
                echo ERROR: Benchmark failed.
                echo Check output file: %OUT%
                exit /b 1
            )
        )
    )
)

del "%TEMP_RESULT%" 2>nul

echo.
echo Stability benchmark completed.
echo Results saved to %OUT%

endlocal