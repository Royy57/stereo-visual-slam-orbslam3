# Target "orbslam3": the library built by scripts/setup_dependencies.sh, with the
# flags that every user of it needs. Shared by the runner and the ROS 2 package.
set(THIRD_PARTY_DIR ${CMAKE_CURRENT_LIST_DIR}/../third_party
    CACHE PATH "Folder created by scripts/setup_dependencies.sh")
set(ORB_DIR ${THIRD_PARTY_DIR}/ORB_SLAM3)
if(NOT EXISTS ${ORB_DIR}/lib/libORB_SLAM3.so)
  message(FATAL_ERROR "ORB-SLAM3 is not built. Run scripts/setup_dependencies.sh first.")
endif()

find_package(OpenCV 4.4 REQUIRED COMPONENTS core imgcodecs calib3d)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
set(Pangolin_DIR ${THIRD_PARTY_DIR}/install/lib/cmake/Pangolin)
find_package(Pangolin REQUIRED)

# Everything that includes ORB-SLAM3 or Eigen headers must match the flags it was
# built with. A different -march or standard changes Eigen's memory alignment.
add_library(orbslam3 INTERFACE)
target_compile_options(orbslam3 INTERFACE -O3 -march=native)
target_compile_features(orbslam3 INTERFACE cxx_std_17)
target_include_directories(orbslam3 SYSTEM INTERFACE
  ${ORB_DIR} ${ORB_DIR}/include ${ORB_DIR}/include/CameraModels
  ${ORB_DIR}/Thirdparty/Sophus ${Pangolin_INCLUDE_DIRS})
target_link_libraries(orbslam3 INTERFACE
  ${ORB_DIR}/lib/libORB_SLAM3.so
  ${ORB_DIR}/Thirdparty/DBoW2/lib/libDBoW2.so
  ${ORB_DIR}/Thirdparty/g2o/lib/libg2o.so
  ${Pangolin_LIBRARIES} ${OpenCV_LIBS} Eigen3::Eigen)
