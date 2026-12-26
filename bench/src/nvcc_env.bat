@echo off
setlocal EnableExtensions DisableDelayedExpansion
if defined SX_VCVARS64 goto init_msvc
if /i "%VSCMD_ARG_TGT_ARCH%"=="x64" goto cuda

set "vswhere=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%vswhere%" for %%I in (vswhere.exe) do set "vswhere=%%~$PATH:I"
if not defined vswhere goto missing_msvc
for /f "usebackq delims=" %%I in (`"%vswhere%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "SX_VCVARS64=%%I\VC\Auxiliary\Build\vcvars64.bat"

:init_msvc
if not exist "%SX_VCVARS64%" goto missing_msvc
call "%SX_VCVARS64%" >nul
if errorlevel 1 exit /b 1

:cuda
set "CUDA_PATH=%~dp0..\..\.venv\Lib\site-packages\nvidia\cu13"
set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\bin\x86_64;%CUDA_PATH%\nvvm\bin;%PATH%"
%*
exit /b %errorlevel%

:missing_msvc
echo MSVC x64 not found. Install the C++ build tools or set SX_VCVARS64 to vcvars64.bat. 1>&2
exit /b 1
