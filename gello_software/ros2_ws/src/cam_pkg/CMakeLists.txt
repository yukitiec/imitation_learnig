cmake_minimum_required(VERSION 3.16)
project(cam_pkg)

# =========================================================
# Build configuration
# =========================================================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# =========================================================
# Dependencies
# =========================================================
find_package(ament_cmake REQUIRED)

# ROS2 packages
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(rosidl_default_runtime REQUIRED)
find_package(ament_index_cpp REQUIRED)

# Other dependencies
set(OpenCV_DIR "/usr/local/lib/cmake/opencv4")
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)

# =========================================================
# Custom messages
# =========================================================
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/RgbDepth.msg"
  "msg/Point2D.msg"
  "msg/Point3D.msg"
  "msg/TrackedPoint.msg"
  "msg/TrackedPointArray.msg"
  DEPENDENCIES std_msgs sensor_msgs
)

# =========================================================
# XIMEA SDK
# =========================================================
set(XIMEA_INCLUDE_DIR "/opt/XIMEA/include")
set(XIMEA_LIBRARY "/usr/lib/libm3api.so")
set(XIMEA_OPENCV_WRAPPER_DIR "/opt/XIMEA/samples/_libs/xiAPIplusOpenCV")

if(NOT EXISTS "${XIMEA_INCLUDE_DIR}")
  message(FATAL_ERROR "XIMEA include directory not found: ${XIMEA_INCLUDE_DIR}")
endif()

if(NOT EXISTS "${XIMEA_LIBRARY}")
  message(FATAL_ERROR "XIMEA library not found: ${XIMEA_LIBRARY}")
endif()

if(NOT EXISTS "${XIMEA_OPENCV_WRAPPER_DIR}/xiApiPlusOcv.hpp")
  message(FATAL_ERROR "XIMEA OpenCV wrapper header not found: ${XIMEA_OPENCV_WRAPPER_DIR}/xiApiPlusOcv.hpp")
endif()

message(STATUS "XIMEA include dir: ${XIMEA_INCLUDE_DIR}")
message(STATUS "XIMEA library: ${XIMEA_LIBRARY}")

# =========================================================
# Core library
# =========================================================
add_library(cam_core
  src/load_config.cpp
  src/global_params.cpp
  src/sgbm.cpp
  src/ximea/display_info.cpp
  src/ximea/ximea.cpp
  /opt/XIMEA/samples/_libs/xiAPIplusOpenCV/xiApiPlusOcv.cpp
)

target_include_directories(cam_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${XIMEA_INCLUDE_DIR}
  ${XIMEA_OPENCV_WRAPPER_DIR}
)

ament_target_dependencies(cam_core
  rclcpp
  std_msgs
  sensor_msgs
  geometry_msgs
  ament_index_cpp
  cv_bridge
)

target_link_libraries(cam_core
  Eigen3::Eigen
  ${OpenCV_LIBS}
  ${XIMEA_LIBRARY}
)

message(STATUS "OpenCV libraries: ${OpenCV_LIBS}")

# =========================================================
# Executables
# =========================================================

add_executable(cam_publish_node
  src/cam_publish_node.cpp
)
target_link_libraries(cam_publish_node cam_core)
ament_target_dependencies(cam_publish_node
  rclcpp
  sensor_msgs
  std_msgs
  cv_bridge
  ament_index_cpp
)
rosidl_target_interfaces(cam_publish_node
  ${PROJECT_NAME} "rosidl_typesupport_cpp"
)

add_executable(cam_display_node
  src/cam_display_node.cpp
)
target_link_libraries(cam_display_node cam_core)
ament_target_dependencies(cam_display_node
  rclcpp
  sensor_msgs
  std_msgs
  cv_bridge
)
rosidl_target_interfaces(cam_display_node
  ${PROJECT_NAME} "rosidl_typesupport_cpp"
)

#Display node for skeleton and DLO tracking.
add_executable(cam_display_skeleton_dlo_node
  src/cam_display_skeleton_dlo_node.cpp
)
target_link_libraries(cam_display_skeleton_dlo_node cam_core)
ament_target_dependencies(cam_display_skeleton_dlo_node
  rclcpp
  sensor_msgs
  std_msgs
  cv_bridge
)
rosidl_target_interfaces(cam_display_skeleton_dlo_node
  ${PROJECT_NAME} "rosidl_typesupport_cpp"
)

#Display node for skeleton and DLO tracking, and UR FT measurements.
add_executable(cam_display_skeleton_dlo_ft_node
  src/cam_display_skeleton_dlo_ft_node.cpp
)
target_link_libraries(cam_display_skeleton_dlo_ft_node cam_core)
ament_target_dependencies(cam_display_skeleton_dlo_ft_node
  rclcpp
  sensor_msgs
  std_msgs
  cv_bridge
)
rosidl_target_interfaces(cam_display_skeleton_dlo_ft_node
  ${PROJECT_NAME} "rosidl_typesupport_cpp"
)

#Topic converter
add_executable(topic_converter_node
  src/topic_converter_node.cpp
)
target_link_libraries(topic_converter_node cam_core)
ament_target_dependencies(topic_converter_node
  rclcpp
  sensor_msgs
  std_msgs
  cv_bridge
)
rosidl_target_interfaces(topic_converter_node
  ${PROJECT_NAME} "rosidl_typesupport_cpp"
)

# Offline test code
#video image publisher

add_executable(video_image_publish_node
  src/video_image_publish_node.cpp
)
target_link_libraries(video_image_publish_node cam_core)
ament_target_dependencies(video_image_publish_node
  rclcpp
  sensor_msgs
  std_msgs
  cv_bridge
  ament_index_cpp
)
rosidl_target_interfaces(video_image_publish_node
  ${PROJECT_NAME} "rosidl_typesupport_cpp"
)

add_executable(test_video
  src/test_sgbm_video.cpp
)
target_link_libraries(test_video cam_core)
ament_target_dependencies(test_video
  rclcpp
  std_msgs
  sensor_msgs
  geometry_msgs
  ament_index_cpp
)

add_executable(test_ximea
  src/test_ximea.cpp
)
target_link_libraries(test_ximea cam_core)
ament_target_dependencies(test_ximea
  rclcpp
  std_msgs
  sensor_msgs
  geometry_msgs
  ament_index_cpp
)

# =========================================================
# Install
# =========================================================
install(
  TARGETS cam_core
  EXPORT export_cam_core
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(
  TARGETS
    cam_publish_node
    cam_display_node
    cam_display_skeleton_dlo_node
	cam_display_skeleton_dlo_ft_node
    video_image_publish_node
	topic_converter_node
	test_video
    test_ximea
  DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY include/
  DESTINATION include
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/config")
  install(
    DIRECTORY config/
    DESTINATION share/${PROJECT_NAME}/config
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/launch")
  install(
    DIRECTORY launch/
    DESTINATION share/${PROJECT_NAME}/launch
  )
endif()

# =========================================================
# Export
# =========================================================
ament_export_targets(export_cam_core HAS_LIBRARY_TARGET)
ament_export_include_directories(include)
ament_export_dependencies(
  rclcpp
  std_msgs
  sensor_msgs
  geometry_msgs
  ament_index_cpp
  cv_bridge
  Eigen3
  rosidl_default_runtime
)

ament_package()