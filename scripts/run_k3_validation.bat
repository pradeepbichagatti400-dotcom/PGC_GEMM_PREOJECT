
@echo off
setlocal EnableDelayedExpansion

set "CSV=experiments\configs\workloads.csv"
set "EXE=build\gemm_optimized_tiled_fp32.exe"
set "OUT=experiments\raw_results\k3_validation.txt"
set "TEMPFILE=%TEMP%\k3_current_result.txt"

if not exist "%CSV%" (
    echo ERROR: Workload CSV not found.
    exit /b 1
)

if not exist "%EXE%" (
    echo ERROR: K3 executable not found.
    exit /b 1
)

if not exist "experiments\raw_results" mkdir experiments\raw_results

echo K3 AUTOMATED WORKLOAD VALIDATION > "%OUT%"
echo Date: %DATE% %TIME% >> "%OUT%"

set /a COUNT=0
set /a PASS=0
set /a FAIL=0

for /f "usebackq skip=1 tokens=1-5 delims=," %%A in ("%CSV%") do (
    set /a COUNT+=1

    echo.
    echo Running %%A: M=%%B N=%%C K=%%D

    "%EXE%" %%B %%C %%D 100 > "%TEMPFILE%" 2>&1
    set "RC=!errorlevel!"

    echo. >> "%OUT%"
    echo ===== %%A: M=%%B N=%%C K=%%D ===== >> "%OUT%"
    type "%TEMPFILE%" >> "%OUT%"

    if not "!RC!"=="0" (
        echo %%A: EXECUTION FAILED
        set /a FAIL+=1
    ) else (
        findstr /X /C:"Correctness: PASS" "%TEMPFILE%" >nul
        if errorlevel 1 (
            echo %%A: CORRECTNESS FAILED
            set /a FAIL+=1
        ) else (
            echo %%A: PASS
            set /a PASS+=1
        )
    )
)

echo.
echo ==========================================
echo K3 WORKLOAD VALIDATION SUMMARY
echo ==========================================
echo Workloads processed: !COUNT!
echo Passed: !PASS!
echo Failed: !FAIL!

echo. >> "%OUT%"
echo Workloads processed: !COUNT! >> "%OUT%"
echo Passed: !PASS! >> "%OUT%"
echo Failed: !FAIL! >> "%OUT%"

del "%TEMPFILE%" 2>nul

if not "!COUNT!"=="16" exit /b 1
if not "!FAIL!"=="0" exit /b 1

echo All 16 K3 workloads passed.
echo Results saved to %OUT%

endlocal
