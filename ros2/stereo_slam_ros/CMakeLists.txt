cmake_minimum_required(VERSION 3.22)
project(stereo_slam_ros LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)  # find the libraries in third_party/

get_filename_component(REPO_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../.. REALPATH)
include(${REPO_DIR}/cmake/OrbSlam3.cmake)

# The ROS build tools need the system Python, also when a virtual environment is active
if(NOT DEFINED Python3_EXECUTABLE)
  set(Python3_EXECUTABLE /usr/bin/python3)
endif()
find_package(ament_cmake REQUIRED)
set(ROS_DEPENDS cv_bridge diagnostic_msgs geometry_msgs message_filters nav_msgs rclcpp
  rosgraph_msgs sensor_msgs tf2_eigen tf2_ros)
foreach(package ${ROS_DEPENDS})
  find_package(${package} REQUIRED)
endforeach()
find_package(yaml-cpp REQUIRED)

# Linking orbslam3 also sets the flags that keep the Eigen memory layout compatible
add_executable(slam_node src/slam_node.cpp)
target_compile_options(slam_node PRIVATE -Wall -Wextra)
target_link_libraries(slam_node orbslam3)
ament_target_dependencies(slam_node ${ROS_DEPENDS})

add_executable(dataset_player src/dataset_player.cpp ${REPO_DIR}/src/dataset.cpp)
target_include_directories(dataset_player PRIVATE ${REPO_DIR}/src)
target_compile_options(dataset_player PRIVATE -Wall -Wextra)
target_link_libraries(dataset_player ${OpenCV_LIBS} yaml-cpp)
ament_target_dependencies(dataset_player cv_bridge rclcpp rosgraph_msgs sensor_msgs)

add_executable(occupancy_mapper src/occupancy_mapper.cpp ${REPO_DIR}/src/occupancy.cpp)
target_include_directories(occupancy_mapper PRIVATE ${REPO_DIR}/src)
target_compile_options(occupancy_mapper PRIVATE -Wall -Wextra)
target_link_libraries(occupancy_mapper ${OpenCV_LIBS})
ament_target_dependencies(occupancy_mapper cv_bridge message_filters nav_msgs rclcpp sensor_msgs)

install(TARGETS slam_node dataset_player occupancy_mapper DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS src/plan_paths.py DESTINATION lib/${PROJECT_NAME})
configure_file(launch/slam.launch.py.in ${CMAKE_CURRENT_BINARY_DIR}/slam.launch.py @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/slam.launch.py launch/nav.launch.py
  DESTINATION share/${PROJECT_NAME}/launch)
install(DIRECTORY config rviz DESTINATION share/${PROJECT_NAME})

# Tests are kept out of the published repository
if(BUILD_TESTING AND EXISTS ${REPO_DIR}/tests/ros/test_frames.cpp)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_frames ${REPO_DIR}/tests/ros/test_frames.cpp)
  target_include_directories(test_frames PRIVATE src)
  target_link_libraries(test_frames Eigen3::Eigen)
endif()

ament_package()
