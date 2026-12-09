# Training experiments that use the binnet library (PC only).
#
#   cmake -B build
#   cmake --build build
#
# Programs end up in build/ (on Visual Studio: build/Release/).

cmake_minimum_required(VERSION 3.16)
project(bnn_experiments LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_subdirectory(../binnet binnet)

# Use every instruction the build machine has (e.g. hardware popcount).
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(-march=native HAS_MARCH_NATIVE)

function(experiment name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE binnet)
    if(HAS_MARCH_NATIVE)
        target_compile_options(${name} PRIVATE -march=native)
    endif()
endfunction()

experiment(train_mlp        mnist_mlp/train_mlp.cpp)
experiment(eval_model       mnist_mlp/eval_model.cpp)
experiment(train_ae         autoencoder/train_ae.cpp)
experiment(train_classifier autoencoder/train_classifier.cpp)
experiment(train_cnn        cnn/train_cnn.cpp)
experiment(train_rnn        rnn/train_rnn.cpp)
experiment(train_transformer transformer/train_transformer.cpp)
experiment(generate         transformer/generate.cpp)
