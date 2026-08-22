@echo off
setlocal enabledelayedexpansion

echo ======================================================================
echo   COMPILING CUDA MATRIX MULTIPLICATION SUITE (NVCC + MSVC + SM_86)
echo ======================================================================

:: Setup MSVC Environment
if exist "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" (
    echo [INFO] Initializing MSVC from Visual Studio Community...
    call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
) else if exist "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" (
    echo [INFO] Initializing MSVC from BuildTools...
    call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
)

set NVCC="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\nvcc.exe"
if not exist %NVCC% (
    set NVCC=nvcc
)

echo Using NVCC: %NVCC%
cd /d "%~dp0"

echo [1/2] Compiling naive_matmul.dll (-arch=sm_86) ...
%NVCC% -O3 -arch=sm_86 --shared -Xcompiler "/MD" naive_matmul.cu -o naive_matmul.dll
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Failed to compile naive_matmul.dll
    exit /b %ERRORLEVEL%
)
echo [OK] naive_matmul.dll compiled successfully!

echo [2/2] Compiling tiled_matmul.dll (-arch=sm_86) ...
%NVCC% -O3 -arch=sm_86 --shared -Xcompiler "/MD" tiled_matmul.cu -o tiled_matmul.dll
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Failed to compile tiled_matmul.dll
    exit /b %ERRORLEVEL%
)
echo [OK] tiled_matmul.dll compiled successfully!

echo ======================================================================
echo   BUILD COMPLETED SUCCESSFULLY FOR RTX A3000 (SM_86)!
echo ======================================================================
