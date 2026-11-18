cmake_minimum_required(VERSION 3.20)

# OpenCV 4.10的配置文件仍会兼容性调用旧FindCUDA模块。CMake 3.27以后需要明确
# 选择OLD行为；较旧CMake没有该策略，所以用POLICY判断保持3.20最低版本可配置。
if(POLICY CMP0146)
    cmake_policy(SET CMP0146 OLD)
endif()

# Windows 下让 nvcc 直接复用 Qt/MSVC Kit 已经设置好的编译环境。
# 本机的 Visual Studio 同时装有多个工具集；若让 nvcc 再次调用 vcvars64.bat，
# 它可能切回另一个 MSVC 版本，而且较长的环境变量也会导致 CUDA 12.4 提前退出。
# 这个参数必须在 project(... CUDA) 之前设置，因为 project 会立刻探测 CUDA 编译器。
if(WIN32)
    set(CMAKE_CUDA_FLAGS_INIT "--use-local-env")
endif()

# 当前开发机为Ada架构（RTX 4070 Laptop，计算能力8.9）。CUDA架构也必须在
# project(... CUDA) 之前给出，否则CMake在探测CUDA时会把工具包的旧默认值写入缓存。
set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA GPU architectures")

project(structure_light VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTORCC ON)

find_package(Qt5 5.15 REQUIRED COMPONENTS Core Gui Widgets)

set(OpenCV_DIR "D:/opencv/install/x64/vc17/lib" CACHE PATH
    "Directory containing OpenCVConfig.cmake")
find_package(OpenCV 4.10 REQUIRED COMPONENTS core calib3d imgcodecs imgproc)
find_package(CUDAToolkit 12.4 REQUIRED)

# PCL/VTK is used by the point-cloud viewer. Keep the dependency root configurable,
# while matching the local vcpkg installation already used by the reference project.
set(STRUCTURE_LIGHT_VCPKG_PREFIX
    "D:/src/vcpkg/installed/x64-windows"
    CACHE PATH "vcpkg installed prefix containing PCL and VTK")
list(PREPEND CMAKE_PREFIX_PATH "${STRUCTURE_LIGHT_VCPKG_PREFIX}")
set(PCL_DIR
    "${STRUCTURE_LIGHT_VCPKG_PREFIX}/share/pcl"
    CACHE PATH "Directory containing PCLConfig.cmake")
find_package(PCL 1.15 CONFIG REQUIRED COMPONENTS common visualization)

# PCL 1.15's Windows config labels import libraries as runtime locations. Correct
# the imported targets so TARGET_RUNTIME_DLLS can deploy the actual PCL DLLs.
if(WIN32)
    foreach(pcl_component IN ITEMS
        common
        octree
        io_ply
        io
        kdtree
        search
        visualization
    )
        set_target_properties(pcl_${pcl_component} PROPERTIES
            IMPORTED_LOCATION_RELEASE
                "${STRUCTURE_LIGHT_VCPKG_PREFIX}/bin/pcl_${pcl_component}.dll"
            IMPORTED_IMPLIB_RELEASE
                "${STRUCTURE_LIGHT_VCPKG_PREFIX}/lib/pcl_${pcl_component}.lib"
            IMPORTED_LOCATION_DEBUG
                "${STRUCTURE_LIGHT_VCPKG_PREFIX}/debug/bin/pcl_${pcl_component}d.dll"
            IMPORTED_IMPLIB_DEBUG
                "${STRUCTURE_LIGHT_VCPKG_PREFIX}/debug/lib/pcl_${pcl_component}d.lib"
        )
    endforeach()
endif()

if(MSVC)
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

add_subdirectory(modules/algorithm)
add_subdirectory(modules/display)
add_subdirectory(modules/ui)
add_subdirectory(app)

# Headless regression harnesses (offline reconstruction) are opt-in so the
# shipped build targets are unchanged.
option(STRUCTURE_LIGHT_BUILD_HARNESS "Build the headless testcodes harnesses" OFF)
if(STRUCTURE_LIGHT_BUILD_HARNESS)
    add_subdirectory(testcodes)
endif()
