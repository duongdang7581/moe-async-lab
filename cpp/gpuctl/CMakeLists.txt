cmake_minimum_required(VERSION 3.16)
project(gpuctl VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Kiểu build" FORCE)
endif()

option(GPUCTL_FETCH_DEPS "Tự tải yaml-cpp và nlohmann_json nếu máy chưa cài" ON)
option(GPUCTL_BUILD_TESTS "Build bộ kiểm thử gpuctl_tests" ON)
set(GPUCTL_EXAMPLES_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../examples" CACHE PATH
    "Thư mục file khai báo mẫu dùng chung với bản Python")

# ---------------------------------------------------------------- thư viện ngoài
find_package(yaml-cpp QUIET)
find_package(nlohmann_json 3.2 QUIET)

if(NOT yaml-cpp_FOUND OR NOT nlohmann_json_FOUND)
  if(NOT GPUCTL_FETCH_DEPS)
    message(FATAL_ERROR "Thiếu yaml-cpp hoặc nlohmann_json. Cài bằng: "
                        "sudo apt install libyaml-cpp-dev nlohmann-json3-dev")
  endif()
  include(FetchContent)
  if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
  endif()
  if(NOT yaml-cpp_FOUND)
    message(STATUS "Không thấy yaml-cpp trên máy, tải bản 0.8.0")
    set(YAML_CPP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(YAML_CPP_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(YAML_CPP_BUILD_CONTRIB OFF CACHE BOOL "" FORCE)
    set(CMAKE_POLICY_VERSION_MINIMUM 3.5)  # yaml-cpp 0.8.0 khai báo CMake cũ; CMake 4 cần dòng này
    FetchContent_Declare(yaml-cpp
      URL https://github.com/jbeder/yaml-cpp/archive/refs/tags/0.8.0.tar.gz)
    FetchContent_MakeAvailable(yaml-cpp)
  endif()
  if(NOT nlohmann_json_FOUND)
    message(STATUS "Không thấy nlohmann_json trên máy, tải bản 3.11.3")
    FetchContent_Declare(json
      URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz)
    FetchContent_MakeAvailable(json)
  endif()
endif()

# yaml-cpp 0.8 có target yaml-cpp::yaml-cpp; các bản cũ hơn chỉ có yaml-cpp
if(TARGET yaml-cpp::yaml-cpp)
  set(GPUCTL_YAML_TARGET yaml-cpp::yaml-cpp)
else()
  set(GPUCTL_YAML_TARGET yaml-cpp)
endif()

# ---------------------------------------------------------------- gpuctl
add_library(gpuctl_core STATIC
  src/text.cpp
  src/units.cpp
  src/spec.cpp
  src/shell.cpp
  src/discover.cpp
  src/planner.cpp
  src/state.cpp
  src/executor.cpp
  src/simulator.cpp
  src/cli.cpp)
target_include_directories(gpuctl_core PUBLIC src)
target_link_libraries(gpuctl_core PUBLIC ${GPUCTL_YAML_TARGET} nlohmann_json::nlohmann_json)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(gpuctl_core PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9)
  target_link_libraries(gpuctl_core PUBLIC stdc++fs)  # GCC 8 để std::filesystem ở thư viện riêng
endif()

add_executable(gpuctl src/main.cpp)
target_link_libraries(gpuctl PRIVATE gpuctl_core)
install(TARGETS gpuctl RUNTIME DESTINATION bin)

# ---------------------------------------------------------------- kiểm thử
if(GPUCTL_BUILD_TESTS)
  enable_testing()
  get_filename_component(GPUCTL_EXAMPLES_ABS "${GPUCTL_EXAMPLES_DIR}" ABSOLUTE)
  add_executable(gpuctl_tests tests/test_main.cpp)
  target_link_libraries(gpuctl_tests PRIVATE gpuctl_core)
  target_compile_definitions(gpuctl_tests PRIVATE GPUCTL_EXAMPLES_DIR="${GPUCTL_EXAMPLES_ABS}")
  add_test(NAME gpuctl_tests COMMAND gpuctl_tests)
endif()
