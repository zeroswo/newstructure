add_library(algorithm STATIC
    threefrequencyfourstepreconstructor.h
    threefrequencyfourstepreconstructor.cpp
    threefrequencyfourstepcuda_p.h
    threefrequencyfourstepcuda.cu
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
)

set_target_properties(algorithm PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
)
