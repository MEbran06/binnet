# binnet: fully binary neural networks (header-only).
#
# Works two ways:
#   - As an ESP-IDF component: add this folder to EXTRA_COMPONENT_DIRS and
#     REQUIRES binnet in your component. Only the headers you include are compiled,
#     so firmware that includes binnet/binary_linear.hpp and binnet/model_io.hpp
#     never builds the training code.
#   - As a normal CMake project on a PC: add_subdirectory(path/to/binnet) and
#     target_link_libraries(your_target binnet). Built on its own, it also
#     builds and registers the tests (ctest).

if(ESP_PLATFORM)
    idf_component_register(INCLUDE_DIRS "include")
    return()
endif()

cmake_minimum_required(VERSION 3.16)
project(binnet LANGUAGES CXX)

add_library(binnet INTERFACE)
target_include_directories(binnet INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(binnet INTERFACE cxx_std_17)

# Multi-core training (binnet/train/thread_pool.hpp) uses std::thread.
find_package(Threads REQUIRED)
target_link_libraries(binnet INTERFACE Threads::Threads)

# Tests only when binnet is the top-level project, not when used by another one.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE Release)
    endif()
    enable_testing()
    foreach(t test_bits test_binary_linear test_class_code test_model_io test_parallel_training test_binary_conv test_recurrent test_ternary
              test_nn_tape test_nn_linear test_nn_softmax test_nn_classifier test_nn_io test_nn_trainer test_nn_conv test_nn_attention test_nn_embedding)
        add_executable(${t} tests/${t}.cpp)
        target_link_libraries(${t} PRIVATE binnet)
        add_test(NAME ${t} COMMAND ${t} WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    endforeach()
endif()
