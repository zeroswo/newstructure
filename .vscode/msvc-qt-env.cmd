@echo off
rem Keep environment changes in the calling shell for CMake Tools.
call "D:\visualstudio\project\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 -vcvars_ver=14.44 >nul
if errorlevel 1 exit /b 1
set "CUDA_PATH=D:\cudaprogram"
set "QT_QPA_PLATFORM_PLUGIN_PATH=D:\QT\5.15.2\msvc2019_64\plugins\platforms"
set "PATH=D:\QT\5.15.2\msvc2019_64\bin;D:\cudaprogram\bin;D:\opencv\install\x64\vc17\bin;D:\src\vcpkg\installed\x64-windows\debug\bin;D:\src\vcpkg\installed\x64-windows\bin;%PATH%"

