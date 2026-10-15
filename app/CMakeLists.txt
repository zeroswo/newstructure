add_executable(structure_light
    main.cpp
)

target_link_libraries(structure_light
    PRIVATE
        Qt5::Widgets
        ui
)

set(structure_light_vcpkg_runtime_dlls
    "${STRUCTURE_LIGHT_VCPKG_PREFIX}/$<$<CONFIG:Debug>:debug/>bin/brotlicommon.dll"
    "${STRUCTURE_LIGHT_VCPKG_PREFIX}/$<$<CONFIG:Debug>:debug/>bin/brotlidec.dll"
    "${STRUCTURE_LIGHT_VCPKG_PREFIX}/$<$<CONFIG:Debug>:debug/>bin/double-conversion.dll"
    "${STRUCTURE_LIGHT_VCPKG_PREFIX}/$<$<CONFIG:Debug>:debug/>bin/jpeg62.dll"
    "${STRUCTURE_LIGHT_VCPKG_PREFIX}/$<$<CONFIG:Debug>:debug/>bin/liblzma.dll"
    "${STRUCTURE_LIGHT_VCPKG_PREFIX}/$<$<CONFIG:Debug>:debug/>bin/pugixml.dll"
    "${STRUCTURE_LIGHT_VCPKG_PREFIX}/$<$<CONFIG:Debug>:debug/>bin/verdict.dll"
    "${STRUCTURE_LIGHT_VCPKG_PREFIX}/$<IF:$<CONFIG:Debug>,debug/bin/bz2d.dll,bin/bz2.dll>"
    "${STRUCTURE_LIGHT_VCPKG_PREFIX}/$<IF:$<CONFIG:Debug>,debug/bin/fmtd.dll,bin/fmt.dll>"
    "${STRUCTURE_LIGHT_VCPKG_PREFIX}/$<IF:$<CONFIG:Debug>,debug/bin/glew32d.dll,bin/glew32.dll>"
    "${STRUCTURE_LIGHT_VCPKG_PREFIX}/$<IF:$<CONFIG:Debug>,debug/bin/libexpatd.dll,bin/libexpat.dll>"
    "${STRUCTURE_LIGHT_VCPKG_PREFIX}/$<IF:$<CONFIG:Debug>,debug/bin/libpng16d.dll,bin/libpng16.dll>"
    "${STRUCTURE_LIGHT_VCPKG_PREFIX}/$<IF:$<CONFIG:Debug>,debug/bin/lz4d.dll,bin/lz4.dll>"
    "${STRUCTURE_LIGHT_VCPKG_PREFIX}/$<IF:$<CONFIG:Debug>,debug/bin/tiffd.dll,bin/tiff.dll>"
    "${STRUCTURE_LIGHT_VCPKG_PREFIX}/$<IF:$<CONFIG:Debug>,debug/bin/zlibd1.dll,bin/zlib1.dll>"
)

# Keep the executable runnable outside Qt Creator by placing imported PCL/VTK
# runtime libraries beside it. The extra list covers raw-library dependencies
# that PCL's Windows package does not expose to TARGET_RUNTIME_DLLS.
add_custom_command(TARGET structure_light POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:structure_light>/platforms"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_FILE:Qt5::QWindowsIntegrationPlugin>
        "$<TARGET_FILE_DIR:structure_light>/platforms"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_RUNTIME_DLLS:structure_light>
        $<TARGET_FILE_DIR:structure_light>
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${structure_light_vcpkg_runtime_dlls}
        $<TARGET_FILE_DIR:structure_light>
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CUDAToolkit_BIN_DIR}/cudart64_12.dll"
        "${CUDAToolkit_BIN_DIR}/cufft64_11.dll"
        "${CUDAToolkit_BIN_DIR}/nvJitLink_120_0.dll"
        $<TARGET_FILE_DIR:structure_light>
    COMMAND_EXPAND_LISTS
)
