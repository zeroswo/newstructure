@echo off
setlocal
call "%~dp0msvc-qt-env.cmd"
if errorlevel 1 exit /b 1
if not exist "%~dp0..\build\vscode\Debug\build.ninja" (
    call "%~dp0configure-debug.cmd"
    if errorlevel 1 exit /b 1
)
"D:\cmake\bin\cmake.exe" --build "%~dp0..\build\vscode\Debug" --target structure_light --parallel 2
exit /b %ERRORLEVEL%

