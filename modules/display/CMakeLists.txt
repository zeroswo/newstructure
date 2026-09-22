add_library(display STATIC
    imageview.h
    imageview.cpp
    pointcloudviewer.h
    pointcloudviewer.cpp
)

target_include_directories(display
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(display
    PUBLIC
        Qt5::Widgets
    PRIVATE
        pcl_common
        pcl_visualization
)

target_compile_definitions(display
    PRIVATE
        ${PCL_DEFINITIONS}
)
