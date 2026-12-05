add_library(ui STATIC
    mainwindow.h
    mainwindow.cpp
    offlinepage.h
    offlinepage.cpp
    developertestpage.h
    developertestpage.cpp
    pointcloudstitchpage.h
    pointcloudstitchpage.cpp
    pointcloudstitchio.h
    pointcloudstitchio.cpp
    measurementimageio.h
    calibrationroi.h
)

# MainWindow allocates these pages. Track their layouts even when an existing
# Ninja build is missing the compiler's recorded header dependencies.
set_property(SOURCE mainwindow.cpp APPEND PROPERTY OBJECT_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/offlinepage.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/developertestpage.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/pointcloudstitchpage.h"
)

target_include_directories(ui
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(ui
    PRIVATE
        Qt5::Widgets
        display
        algorithm
        pointcloud_stitching
)
