cmake_minimum_required(VERSION 3.16)
project(ur_pkg)

# ------------------------------------
# Build type / standard
# ------------------------------------
set(CMAKE_BUILD_TYPE RelWithDebInfo)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# ------------------------------------
# ROS 2 / ament
# ------------------------------------
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(ament_index_cpp REQUIRED)

# ------------------------------------
# Eigen
# ------------------------------------
find_package(Eigen3 REQUIRED)

# ------------------------------------
# Torch
# ------------------------------------
#find_package(Torch REQUIRED)
#set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

find_package(std_srvs REQUIRED)

# ------------------------------------
# ur_rtde
# ------------------------------------
find_package(ur_rtde REQUIRED)

# ------------------------------------
# Optional
# ------------------------------------
find_package(glog QUIET)

# =========================================================
# MPC core library
# =========================================================
# Source files are compiled into an object file.
add_library(ur_core
  src/robot/ur_custom.cpp
  src/robot/ik.cpp
  #src/robot/position_control.cpp
)

target_include_directories(ur_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

ament_target_dependencies(ur_core
  rclcpp
  std_msgs
  sensor_msgs
  geometry_msgs
  ament_index_cpp
  #train_jacobian_pkg #train jacobian pkg.
)

target_link_libraries(ur_core
  Eigen3::Eigen
  #${TORCH_LIBRARIES}
)

if(glog_FOUND)
  target_link_libraries(ur_core glog::glog)
endif()

# =========================================================
# UR driver including F/T measurements and UR controller with speedJ()
# =========================================================
add_executable(ur_driver_node
  src/ur_driver_node.cpp
)

ament_target_dependencies(ur_driver_node
  rclcpp
  std_msgs
  std_srvs
  sensor_msgs
  geometry_msgs
  ament_index_cpp
)

target_link_libraries(ur_driver_node
  ur_core
  ur_rtde::rtde
)

# Safety controller
add_executable(gello_ur_safety_controller
  src/gello_ur_safety_controller_node.cpp
)

ament_target_dependencies(
  gello_ur_safety_controller
  rclcpp
  std_msgs
  std_srvs
  sensor_msgs
)


target_link_libraries(gello_ur_safety_controller
  ur_core
)


# =========================================================
# Install
# =========================================================
# Export ONLY the library. Not export the executable file.
install(TARGETS
  ur_core
  EXPORT export_ur_core
  DESTINATION lib/${PROJECT_NAME}
)

# Install executable separately (NOT exported)
install(
  TARGETS
    ur_driver_node
    gello_ur_safety_controller
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/config")
  install(DIRECTORY config/
    DESTINATION share/${PROJECT_NAME}/config
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/launch")
  install(DIRECTORY launch/
    DESTINATION share/${PROJECT_NAME}/launch
  )
endif()

# =========================================================
# Export
# =========================================================
# good for cross-package dependency.
ament_export_targets(export_ur_core HAS_LIBRARY_TARGET)
ament_export_include_directories(include)
ament_export_dependencies(
  rclcpp
  std_msgs
  std_srvs
  sensor_msgs
  geometry_msgs
  ament_index_cpp
  Eigen3
  #Torch
  ur_rtde
)

ament_package()