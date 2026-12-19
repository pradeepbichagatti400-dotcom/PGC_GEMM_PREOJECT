
@echo off
setlocal EnableDelayedExpansion

set "EXE=build\gemm_k3_vectorized_b_load_fp32.exe"
set "CONFIG=experiments\configs\workloads.csv"
set "OUT=experiments\raw_results\k3_vectorized_b_load_validation.txt"
set "TEMP_RESULT=%TEMP%\k3_vectorized_b_load_current.txt"

if not exist "%EXE%" (
    echo ERROR: K3 vectorized B-load executable not found.
    exit /b 1
)

if not exist "%CONFIG%" (
    echo ERROR: Workload configuration not found.
    exit /b 1
)

echo ==========================================
echo K3 VECTORIZED B-LOAD VALIDATION
echo ==========================================

set /a TOTAL=0
set /a PASSED=0
set /a FAILED=0

if exist "%OUT%" del "%OUT%"

for /f "skip=1 tokens=1-5 delims=," %%a in (%CONFIG%) do (

    set "ID=%%a"
    set "M=%%b"
    set "N=%%c"
    set "K=%%d"

    echo.
    echo Testing !ID!: M=!M! N=!N! K=!K!

    "%EXE%" !M! !N! !K! 100 > "%TEMP_RESULT%" 2>&1

    type "%TEMP_RESULT%" >> "%OUT%"

    findstr /C:"Correctness: PASS" "%TEMP_RESULT%" >nul

    if !errorlevel! equ 0 (
        echo !ID!: PASS
        set /a PASSED+=1
    ) else (
        echo !ID!: FAIL
        set /a FAILED+=1
    )

    set /a TOTAL+=1
)

del "%TEMP_RESULT%" 2>nul

echo.
echo ==========================================
echo K3 VECTORIZED B-LOAD VALIDATION SUMMARY
echo ==========================================
echo Workloads processed: !TOTAL!
echo Passed: !PASSED!
echo Failed: !FAILED!

echo.
if !TOTAL! equ 16 if !PASSED! equ 16 (
    echo All 16 workloads passed.
) else (
    echo WARNING: Validation incomplete or failures detected.
)

echo Results saved to %OUT%

endlocal
