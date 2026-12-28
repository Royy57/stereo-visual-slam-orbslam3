cmake_minimum_required(VERSION 3.22)
project(stereo_visual_slam LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(cmake/OrbSlam3.cmake)

execute_process(COMMAND git -C ${ORB_DIR} rev-parse HEAD
  OUTPUT_VARIABLE ORB_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
file(SHA256 ${PROJECT_SOURCE_DIR}/patches/orbslam3-headless.patch ORB_PATCH_SHA256)

add_library(dataset STATIC src/dataset.cpp)
target_include_directories(dataset PUBLIC src)
target_compile_options(dataset PRIVATE -Wall -Wextra)

add_executable(stereo_runner src/stereo_runner.cpp)
target_compile_options(stereo_runner PRIVATE -Wall -Wextra)
target_compile_definitions(stereo_runner PRIVATE
  ORBSLAM3_COMMIT="${ORB_COMMIT}" ORBSLAM3_PATCH_SHA256="${ORB_PATCH_SHA256}")
target_link_libraries(stereo_runner PRIVATE dataset orbslam3)

# Occupancy grids do not need ORB-SLAM3
add_library(occupancy STATIC src/occupancy.cpp)
target_include_directories(occupancy PUBLIC src)
target_compile_options(occupancy PRIVATE -Wall -Wextra)
target_link_libraries(occupancy PUBLIC ${OpenCV_LIBS})
add_executable(build_grid src/build_grid.cpp)
target_compile_options(build_grid PRIVATE -Wall -Wextra)
target_link_libraries(build_grid PRIVATE dataset occupancy)

# Tests are kept out of the published repository
if(EXISTS ${PROJECT_SOURCE_DIR}/tests/CMakeLists.txt)
  enable_testing()
  add_subdirectory(tests)
endif()
