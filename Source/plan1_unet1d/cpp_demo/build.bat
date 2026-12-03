@echo off
setlocal

echo ========================================
echo  Build onet1d_infer.exe
echo ========================================

:: Find Visual Studio
set "VS_BASE="
for %%e in (Community Professional Enterprise) do (
    if exist "C:\Program Files\Microsoft Visual Studio\2022\%%e\VC\Auxiliary\Build\vcvars64.bat" (
        set "VS_BASE=C:\Program Files\Microsoft Visual Studio\2022\%%e"
        goto :found
    )
)
for %%e in (Community Professional Enterprise) do (
    if exist "C:\Program Files (x86)\Microsoft Visual Studio\2019\%%e\VC\Auxiliary\Build\vcvars64.bat" (
        set "VS_BASE=C:\Program Files (x86)\Microsoft Visual Studio\2019\%%e"
        goto :found
    )
)
echo [ERROR] Visual Studio 2019/2022 not found.
echo Install Visual Studio or run from Developer Command Prompt.
pause
exit /b 1

:found
echo Found Visual Studio at: %VS_BASE%

:: Set up MSVC environment and compile
call "%VS_BASE%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] vcvars64.bat failed
    pause
    exit /b 1
)

cd /d "%~dp0"
echo Compiling onet1d_infer.cpp ...
cl /std:c++17 /EHsc /utf-8 /I.\include onet1d_infer.cpp /Fe:onet1d_infer.exe

if %errorlevel% equ 0 (
    echo.
    echo ========================================
    echo  Build SUCCESS: onet1d_infer.exe
    echo ========================================
    echo.
    echo Required files (same directory):
    echo   - onnxruntime.dll
    echo   - model.onnx
    echo.
    echo Usage: onet1d_infer.exe model.onnx data.txt [threshold] [max_gap]
) else (
    echo.
    echo [FAILED] Check errors above.
)

endlocal
