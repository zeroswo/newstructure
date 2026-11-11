# 在 VS Code 中打开本项目

直接在 VS Code 选择“文件 → 打开文件夹”，打开：

```text
D:\codexwork\structure_light\newstructure
```

配置文件全部位于本项目的 .vscode 目录，不依赖外部 .code-workspace 文件。

首次打开时按 Ctrl+Shift+P，依次执行：

1. CMake: Select a Kit，选择 Local Qt 5.15.2 - MSVC 14.44 x64 - CUDA 12.4。
2. CMake: Select Variant，选择 Debug。
3. CMake: Configure。
4. CMake: Set Launch/Debug Target，选择 structure_light。
5. CMake: Build。
6. 设置断点后执行 CMake: Debug；直接运行执行 CMake: Run Without Debugging。

使用 Microsoft C/C++ 和 CMake Tools 扩展（本机已安装）。CMake Tools 会根据构建结果提供代码补全设置。

VS Code 构建目录：项目根目录/build/vscode/Debug。Qt Creator 原有构建目录继续保留。

本配置面向 Debug，使用已有的 Qt 5.15.2、MSVC 14.44、CUDA 12.4、OpenCV 和 vcpkg 库。环境脚本只影响相关进程，不修改系统环境变量。

后续使用 Release 时，需要同时调整 msvc-qt-env.cmd 中 vcpkg 的 DLL 搜索顺序，让 bin 优先于 debug/bin。

Qt 的 .ui 文件可用 D:/QT/5.15.2/msvc2019_64/bin/designer.exe 编辑。

已配置 launch.json 和 tasks.json，可以直接使用 F5 调试、Ctrl+F5 运行。

命令行重新配置：在项目根目录运行 .\.vscode\configure-debug.cmd。

2026-10-15：已通过 CMake 配置、生成及 Debug 构建任务验证。GUI 运行和相机硬件测试需另行验证。

## 使用“运行和调试”面板

1. 按 Ctrl+Shift+D 打开面板。
2. 顶部选择“结构光（Debug）”。
3. 按 F5 开始调试；按 Ctrl+F5 正常运行。

启动前会自动执行 build-qt-debug，初始化 MSVC 环境并编译 structure_light 目标；首次缺少构建目录时会先配置 CMake。Ctrl+Shift+B 也会执行同一个构建任务。

该启动配置固定使用 Debug，自动设置 Qt、CUDA、OpenCV、PCL 及适用的硬件 SDK 运行库路径。无需安装 Code Runner。调试器由已安装的 Microsoft C/C++ 扩展提供。


首次配置与 F5 编译均使用 CMD 脚本，可以在 Windows PowerShell 禁止执行 .ps1 文件的环境下使用。

