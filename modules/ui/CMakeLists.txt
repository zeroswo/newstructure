add_library(ui STATIC
    mainwindow.h
    mainwindow.cpp
    offlinepage.h
    offlinepage.cpp
    developertestpage.h
    developertestpage.cpp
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
)
