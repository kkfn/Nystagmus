@echo off
setlocal

echo ========================================
echo  Build yolo26_infer.exe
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

call "%VS_BASE%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] vcvars64.bat failed
    pause
    exit /b 1
)

cd /d "%~dp0"
echo Compiling yolo26_infer.cpp + main.cpp ...
cl /std:c++17 /EHsc /utf-8 /I.\include yolo26_infer.cpp main.cpp /Fe:eyetrack_infer.exe

if %errorlevel% equ 0 (
    echo.
    echo ========================================
    echo  Build SUCCESS: eyetrack_infer.exe
    echo ========================================
    echo.
    echo Required files (same directory):
    echo   - onnxruntime.dll
    echo   - model.onnx
    echo.
    echo Usage: eyetrack_infer.exe model.onnx data.txt [threshold] [stride]
) else (
    echo.
    echo [FAILED] Check errors above.
)

endlocal
