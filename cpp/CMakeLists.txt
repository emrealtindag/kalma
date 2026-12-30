cmake_minimum_required(VERSION 3.16)
project(kalma_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(kalma INTERFACE)
target_include_directories(kalma INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")

enable_testing()
add_executable(test_kalma_cpp tests/test_kalma_cpp.cpp)
target_link_libraries(test_kalma_cpp PRIVATE kalma)
target_compile_options(test_kalma_cpp PRIVATE -O2 -Wall -Wextra -Werror)
add_test(NAME kalma_cpp_unit COMMAND test_kalma_cpp)
