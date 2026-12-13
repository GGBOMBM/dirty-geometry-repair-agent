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

call "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" 2>nul
if errorlevel 1 call "%VCINSTALLDIR%\Auxiliary\Build\vcvars64.bat" 2>nul
where cl >nul 2>&1 || (
  echo MSVC_VCVARS_NOT_FOUND - run this from a Developer Command Prompt & exit /b 1
)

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
