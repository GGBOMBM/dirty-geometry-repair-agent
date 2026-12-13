@echo off
rem Build the native repair workers on Windows against vcpkg-installed CGAL,
rem Geogram and OCCT. Produces .exe files that discover_native prefers over the
rem WSL fallback, so no Linux distribution is needed.
rem
rem Usage:  mcp_servers\native\build-windows.bat
rem         set VCPKG_ROOT first if vcpkg lives somewhere other than D:\dev\vcpkg
setlocal
if "%VCPKG_ROOT%"=="" set "VCPKG_ROOT=D:\dev\vcpkg"
set "ROOT=%~dp0..\.."
set "BUILD=%ROOT%\.mesh-repair\native-win"

if not exist "%VCPKG_ROOT%\scripts\buildsystems\vcpkg.cmake" (
  echo VCPKG_TOOLCHAIN_NOT_FOUND under %VCPKG_ROOT% & exit /b 1
)

rem Visual Studio is not always in the standard location, so resolve vcvars64 via
rem vswhere when the usual paths do not exist.
set "VCVARS="
if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if defined VCVARS goto have_vcvars
if defined VCINSTALLDIR if exist "%VCINSTALLDIR%\Auxiliary\Build\vcvars64.bat" set "VCVARS=%VCINSTALLDIR%\Auxiliary\Build\vcvars64.bat"
if defined VCVARS goto have_vcvars
rem Labels instead of blocks: a `for` inside an if-block cannot be read back in the
rem same block without delayed expansion.
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto no_vcvars
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -property installationPath`) do set "VSINSTALL=%%i"
if not defined VSINSTALL goto no_vcvars
if not exist "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" goto no_vcvars
set "VCVARS=%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat"

:have_vcvars
call "%VCVARS%"
where cl >nul 2>&1 || (
  echo MSVC_CL_NOT_FOUND - the C++ workload is incomplete & exit /b 1
)
goto after_vcvars

:no_vcvars
echo MSVC_VCVARS_NOT_FOUND - install the Visual Studio C++ workload & exit /b 1

:after_vcvars

cmake -S "%ROOT%\mcp_servers\native" -B "%BUILD%" -G "NMake Makefiles" ^
      -DCMAKE_BUILD_TYPE=Release ^
      -DCMAKE_TOOLCHAIN_FILE=%VCPKG_ROOT%/scripts/buildsystems/vcpkg.cmake ^
      -DVCPKG_TARGET_TRIPLET=x64-windows
if errorlevel 1 (echo CONFIGURE_FAILED & exit /b 1)

cmake --build "%BUILD%" --parallel 4
if errorlevel 1 (echo BUILD_FAILED & exit /b 1)

echo BUILD_OK - copying into .mesh-repair\native\bin
if not exist "%ROOT%\.mesh-repair\native\bin" mkdir "%ROOT%\.mesh-repair\native\bin"
copy /y "%BUILD%\bin\*.exe" "%ROOT%\.mesh-repair\native\bin\" >nul
if errorlevel 1 (echo COPY_EXE_FAILED & exit /b 1)
copy /y "%BUILD%\bin\*.dll" "%ROOT%\.mesh-repair\native\bin\" >nul
if errorlevel 1 (echo COPY_DLL_FAILED & exit /b 1)
echo COPIED_TO_NATIVE_BIN
