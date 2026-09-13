cmake_minimum_required(VERSION 3.18)
project(FruCom LANGUAGES CXX CUDA)


set(CMAKE_CUDA_ARCHITECTURES "86;89")


set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --use_fast_math")

# Single-config generators default to an unoptimized build otherwise, which is a
# surprising default for an inference engine.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()


include_directories(include)


# CONFIGURE_DEPENDS so a newly added kernel does not require a manual reconfigure.
file(GLOB_RECURSE KERNEL_SOURCES CONFIGURE_DEPENDS "src/kernels/*.cu")
set(CUDA_SOURCES
    ${KERNEL_SOURCES}
    src/core/tensor.cu
)
file(GLOB_RECURSE CPP_SOURCES CONFIGURE_DEPENDS "src/memory/*.cpp" "src/ops/*.cpp" "src/model/*.cpp" "src/loader/*.cpp" "src/common/*.cpp")


add_library(core_engine STATIC ${CUDA_SOURCES} ${CPP_SOURCES})

add_executable(chat_cli apps/chat.cpp)
target_link_libraries(chat_cli PRIVATE core_engine)


# --- Tests ---------------------------------------------------------------
# Numerical kernels are only trustworthy against a reference. Run with `ctest`
# from the build directory, after generating the reference data:
#     python tests/gen_rmsnorm_ref.py
enable_testing()

add_executable(test_rmsnorm tests/test_rmsnorm.cu)
target_link_libraries(test_rmsnorm PRIVATE core_engine)

add_test(NAME rmsnorm
         COMMAND test_rmsnorm "${CMAKE_SOURCE_DIR}/tests/data/rmsnorm_ref.bin")
