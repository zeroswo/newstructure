# Headless regression harnesses. Enabled by -DSTRUCTURE_LIGHT_BUILD_HARNESS=ON so
# the normal application build is unchanged.
add_executable(offline_reconstruction_test offline_reconstruction_test.cpp)

target_link_libraries(offline_reconstruction_test
    PRIVATE
        algorithm
        ${OpenCV_LIBS}
)

set_target_properties(offline_reconstruction_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/harness"
)

add_executable(reconstruct_temperature_clouds
    reconstruct_temperature_clouds.cpp
    ../modules/ui/bladedataset.qrc
)
target_include_directories(reconstruct_temperature_clouds PRIVATE
    "${PROJECT_SOURCE_DIR}/modules/ui"
)
target_link_libraries(reconstruct_temperature_clouds PRIVATE
    algorithm
    Qt5::Gui
)
set_target_properties(reconstruct_temperature_clouds PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/harness"
)
