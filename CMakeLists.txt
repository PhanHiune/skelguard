cmake_minimum_required(VERSION 3.18)
project(skelguard VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(SKELGUARD_PYTHON "Build Python binding" ON)
option(SKELGUARD_TESTS "Build C++ tests" OFF)

add_library(skelguard_core STATIC
  cpp/src/geometry/iou.cpp
)
target_include_directories(skelguard_core PUBLIC cpp/include)

if(SKELGUARD_PYTHON)
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
  find_package(nanobind CONFIG REQUIRED)
  nanobind_add_module(_core cpp/bindings/module.cpp)
  target_link_libraries(_core PRIVATE skelguard_core)
  install(TARGETS _core LIBRARY DESTINATION skelguard)
endif()

if(SKELGUARD_TESTS)
  enable_testing()
  include(FetchContent)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz)
  FetchContent_MakeAvailable(googletest)
  add_executable(skelguard_tests cpp/tests/test_iou.cpp)
  target_link_libraries(skelguard_tests PRIVATE skelguard_core GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(skelguard_tests)
endif()
