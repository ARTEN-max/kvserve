cmake_minimum_required(VERSION 3.16)
project(kvserve LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(NOT CMAKE_CXX_COMPILER)
  set(CMAKE_CXX_COMPILER g++)
endif()

add_compile_options(-O3 -Wall -Wextra -fopenmp)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  add_compile_options(-mavx2 -mfma)
endif()
add_link_options(-fopenmp)

add_library(kvserve_core STATIC
  cpp/src/block_manager.cpp
  cpp/src/quant.cpp
)
target_include_directories(kvserve_core PUBLIC cpp/include)

add_executable(kvserve_cpp_tests
  cpp/tests/test_block_manager.cpp
)
target_link_libraries(kvserve_cpp_tests PRIVATE kvserve_core)

enable_testing()
add_test(NAME kvserve_cpp_tests COMMAND kvserve_cpp_tests)

# Optional pybind11 module. Prefer `pip install -e .` for the Python package;
# this target exists so the C++ tree can be configured independently.
find_package(Python3 COMPONENTS Interpreter Development QUIET)
if(Python3_FOUND)
  execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import pybind11; print(pybind11.get_cmake_dir())"
    OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
  if(PYBIND11_CMAKE_DIR)
    list(APPEND CMAKE_PREFIX_PATH ${PYBIND11_CMAKE_DIR})
    find_package(pybind11 CONFIG QUIET)
  endif()
  if(pybind11_FOUND)
    pybind11_add_module(_C cpp/src/bindings.cpp)
    target_link_libraries(_C PRIVATE kvserve_core)
    target_include_directories(_C PRIVATE cpp/include)
  endif()
endif()
