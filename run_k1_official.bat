@echo off
setlocal

cd /d "%~dp0"

set "EXE=build\gemm_naive_fp32.exe"
set "CONFIG=experiments\configs\workloads.csv"
set "OUT=experiments\raw_results\k1_official_workload_pass1.txt"

if not exist "%EXE%" (
    echo ERROR: Executable not found.
    exit /b 1
)

if not exist "%CONFIG%" (
    echo ERROR: Workload configuration not found.
    exit /b 1
)

if exist "%OUT%" (
    echo ERROR: Output already exists. Protecting previous results.
    exit /b 1
)

echo K1 OFFICIAL WORKLOAD PASS 1 > "%OUT%"
echo Date: %DATE% %TIME% >> "%OUT%"
echo Iterations: 100 >> "%OUT%"
echo Warmup launches: 10 >> "%OUT%"
echo. >> "%OUT%"

for /f "usebackq skip=1 tokens=1-4 delims=," %%A in ("%CONFIG%") do (
    call :run %%A %%B %%C %%D
)

echo.
echo Official workload pass completed.
echo Results: %OUT%
echo.
type "%OUT%"
exit /b

:run
echo Running %1: M=%2 N=%3 K=%4
echo ---------------------------------------- >> "%OUT%"
echo Workload %1: M=%2 N=%3 K=%4 >> "%OUT%"

"%EXE%" %2 %3 %4 100 >> "%OUT%" 2>&1

if errorlevel 1 (
    echo FAILED: %1
    echo RUNNER_STATUS: FAILED >> "%OUT%"
) else (
    echo RUNNER_STATUS: COMPLETED >> "%OUT%"
)

echo. >> "%OUT%"
exit /b