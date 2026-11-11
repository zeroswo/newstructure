@echo off
setlocal
call "%~dp0msvc-qt-env.cmd"
if errorlevel 1 exit /b 1
"D:/cmake/bin/cmake.exe" -S "%~dp0.." -B "%~dp0..\build\vscode\Debug" -G "Ninja" "-DCMAKE_BUILD_TYPE=Debug" "-DCMAKE_C_COMPILER=D:/visualstudio/project/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64/cl.exe" "-DCMAKE_CXX_COMPILER=D:/visualstudio/project/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64/cl.exe" "-DCMAKE_PREFIX_PATH=D:/QT/5.15.2/msvc2019_64" "-DQt5_DIR=D:/QT/5.15.2/msvc2019_64/lib/cmake/Qt5" "-DCMAKE_MAKE_PROGRAM=D:/visualstudio/project/Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe" "-DCMAKE_CUDA_COMPILER=D:/cudaprogram/bin/nvcc.exe" "-DCUDAToolkit_ROOT=D:/cudaprogram" "-DOpenCV_DIR=D:/opencv/install/x64/vc17/lib" "-DPCL_DIR=D:/src/vcpkg/installed/x64-windows/share/pcl" "-DCMAKE_CUDA_FLAGS_INIT=--use-local-env" "-DCMAKE_POLICY_DEFAULT_CMP0146=OLD" "-DCMAKE_EXPORT_COMPILE_COMMANDS=True" "-DCMAKE_CUDA_ARCHITECTURES=89"
exit /b %ERRORLEVEL%
