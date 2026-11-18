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
