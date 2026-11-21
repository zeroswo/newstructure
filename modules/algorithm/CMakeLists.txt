add_library(algorithm STATIC
    threefrequencyfourstepreconstructor.h
    threefrequencyfourstepreconstructor.cpp
    threefrequencyfourstepcuda_p.h
    threefrequencyfourstepcuda.cu
    glassrefraction.h
    phaseautotuning.h
)

target_include_directories(algorithm
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(algorithm
    PUBLIC
        ${OpenCV_LIBS}
    PRIVATE
        CUDA::cudart
        CUDA::cufft
)

set_target_properties(algorithm PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
)

add_library(pointcloud_stitching STATIC pointcloudstitch.h pointcloudstitch.cpp)
target_include_directories(pointcloud_stitching PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(pointcloud_stitching PUBLIC Eigen3::Eigen PRIVATE pcl_kdtree)
