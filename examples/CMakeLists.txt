# Example programs built on the binnet library.
#
#   cmake -B build
#   cmake --build build
#
# Programs end up in build/ (on Visual Studio: build/Release/).

cmake_minimum_required(VERSION 3.16)
project(binnet_examples LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_subdirectory(../binnet binnet)

include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(-march=native HAS_MARCH_NATIVE)

function(example name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE binnet)
    if(HAS_MARCH_NATIVE)
        target_compile_options(${name} PRIVATE -march=native)
    elseif(MSVC)
        target_compile_options(${name} PRIVATE /arch:AVX2)   # MSVC has no -march=native; AVX2: any PC since about 2015
    endif()
endfunction()

example(mnist_mlp)
example(mnist_cnn)
example(shakespeare)
example(diag_local_heads)
