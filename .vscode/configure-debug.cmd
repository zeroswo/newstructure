@echo off
setlocal DisableDelayedExpansion
for %%I in ("%~dp0..") do set "SOURCE_DIR=%%~fI"
set "BUILD_DIR=%SOURCE_DIR%\build\vscode\Debug"
set "CACHE_FILE=%BUILD_DIR%\CMakeCache.txt"
set "FRESH=--fresh"

rem CMake stores absolute paths with forward slashes in the cache.
if exist "%CACHE_FILE%" (
    findstr /i /l /x /c:"CMAKE_HOME_DIRECTORY:INTERNAL=%SOURCE_DIR:\=/%" "%CACHE_FILE%" >nul && (
        findstr /i /l /x /c:"CMAKE_CACHEFILE_DIR:INTERNAL=%BUILD_DIR:\=/%" "%CACHE_FILE%" >nul && set "FRESH="
    )
)
if not defined FRESH if /i "%~1"=="--if-needed" if exist "%BUILD_DIR%\build.ninja" exit /b 0

rem A failed configure must not leave the old Ninja file available on retry.
if defined FRESH if exist "%BUILD_DIR%\build.ninja" (
    echo Regenerating the Debug build files for this workspace.
    del /q "%BUILD_DIR%\build.ninja"
    if exist "%BUILD_DIR%\build.ninja" exit /b 1
)

call "%~dp0msvc-qt-env.cmd"
if errorlevel 1 exit /b 1
"D:/cmake/bin/cmake.exe" %FRESH% -S "%SOURCE_DIR%" -B "%BUILD_DIR%" -G "Ninja" "-DCMAKE_BUILD_TYPE=Debug" "-DCMAKE_C_COMPILER=D:/visualstudio/project/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64/cl.exe" "-DCMAKE_CXX_COMPILER=D:/visualstudio/project/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64/cl.exe" "-DCMAKE_PREFIX_PATH=D:/QT/5.15.2/msvc2019_64" "-DQt5_DIR=D:/QT/5.15.2/msvc2019_64/lib/cmake/Qt5" "-DCMAKE_MAKE_PROGRAM=D:/visualstudio/project/Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe" "-DCMAKE_CUDA_COMPILER=D:/cudaprogram/bin/nvcc.exe" "-DCUDAToolkit_ROOT=D:/cudaprogram" "-DOpenCV_DIR=D:/opencv/install/x64/vc17/lib" "-DPCL_DIR=D:/src/vcpkg/installed/x64-windows/share/pcl" "-DCMAKE_CUDA_FLAGS_INIT=--use-local-env" "-DCMAKE_POLICY_DEFAULT_CMP0146=OLD" "-DCMAKE_EXPORT_COMPILE_COMMANDS=True" "-DCMAKE_CUDA_ARCHITECTURES=89"
exit /b %ERRORLEVEL%
