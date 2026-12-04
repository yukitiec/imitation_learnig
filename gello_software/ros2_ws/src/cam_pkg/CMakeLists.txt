cmake_minimum_required(VERSION 3.16)

project(cam_pkg)

# =============================================================================
# Compiler configuration
# =============================================================================

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(
    -Wall
    -Wextra
    -Wpedantic
  )
endif()


# =============================================================================
# ROS 2 dependencies
# =============================================================================

find_package(ament_cmake REQUIRED)

find_package(rclcpp REQUIRED)

find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

find_package(cv_bridge REQUIRED)
find_package(message_filters REQUIRED)

find_package(
  OpenCV REQUIRED
  COMPONENTS
    core
    imgproc
    imgcodecs
    highgui
    videoio
)

find_package(rosidl_default_generators REQUIRED)


# =============================================================================
# Custom ROS interfaces
# =============================================================================

rosidl_generate_interfaces(
  ${PROJECT_NAME}

  "msg/SynchronizedImages.msg"

  DEPENDENCIES
    std_msgs
    sensor_msgs
)

rosidl_get_typesupport_target(
  cpp_typesupport_target

  ${PROJECT_NAME}

  "rosidl_typesupport_cpp"
)

if(NOT cpp_typesupport_target)
  message(
    FATAL_ERROR
    "Could not obtain rosidl_typesupport_cpp target for ${PROJECT_NAME}."
  )
endif()


# =============================================================================
# XIMEA SDK
# =============================================================================

set(
  XIMEA_INCLUDE_ROOT

  "/opt/XIMEA/include"

  CACHE PATH

  "XIMEA SDK include root"
)

set(
  XIMEA_LIBRARY

  "/usr/lib/libm3api.so"

  CACHE FILEPATH

  "XIMEA xiAPI library"
)

set(
  XIMEA_WRAPPER_DIR

  "/opt/XIMEA/samples/_libs/xiAPIplusOpenCV"

  CACHE PATH

  "XIMEA OpenCV wrapper directory"
)

foreach(
  required_path
  IN ITEMS

    "${XIMEA_INCLUDE_ROOT}/m3api/xiApi.h"
    "${XIMEA_LIBRARY}"
    "${XIMEA_WRAPPER_DIR}/xiApiPlusOcv.hpp"
    "${XIMEA_WRAPPER_DIR}/xiApiPlusOcv.cpp"
)

  if(NOT EXISTS "${required_path}")
    message(
      FATAL_ERROR

      "Required XIMEA resource is missing: ${required_path}"
    )
  endif()

endforeach()

message(
  STATUS
  "XIMEA include root: ${XIMEA_INCLUDE_ROOT}"
)

message(
  STATUS
  "XIMEA OpenCV wrapper: ${XIMEA_WRAPPER_DIR}"
)

message(
  STATUS
  "XIMEA library: ${XIMEA_LIBRARY}"
)


# =============================================================================
# XIMEA support library
# =============================================================================

add_library(
  cam_ximea
  STATIC

  src/ximea/ximea.cpp
  src/ximea/display_info.cpp

  "${XIMEA_WRAPPER_DIR}/xiApiPlusOcv.cpp"
)

target_include_directories(
  cam_ximea

  PUBLIC

    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>

    "${XIMEA_INCLUDE_ROOT}"
    "${XIMEA_WRAPPER_DIR}"
)

# cam_ximea does not use ament_target_dependencies(), so the keyword-style
# PUBLIC signature is safe for this target.
target_link_libraries(
  cam_ximea

  PUBLIC

    ${OpenCV_LIBS}
    "${XIMEA_LIBRARY}"
)


# =============================================================================
# Camera publisher
# =============================================================================

add_executable(
  cam_publish_node

  src/cam_publish_node.cpp
)

target_include_directories(
  cam_publish_node

  PRIVATE

    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

ament_target_dependencies(
  cam_publish_node

  rclcpp
  std_msgs
  sensor_msgs
  cv_bridge
  message_filters
)

target_compile_definitions(
  cam_publish_node

  PRIVATE

    SYNC_CAMERAS=1
)

# ament_target_dependencies() uses the plain target_link_libraries()
# signature in ROS 2 Humble. Therefore, this call must also be plain.
target_link_libraries(
  cam_publish_node

  cam_ximea
  "${cpp_typesupport_target}"
)


# =============================================================================
# Data logger
# =============================================================================

add_executable(
  data_logger_node

  src/data_logger_node.cpp
)

target_include_directories(
  data_logger_node

  PRIVATE

    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

ament_target_dependencies(
  data_logger_node

  rclcpp
  std_msgs
  sensor_msgs
  geometry_msgs
  cv_bridge
)

target_link_libraries(
  data_logger_node

  ${OpenCV_LIBS}
  "${cpp_typesupport_target}"
)


# =============================================================================
# Dashboard
# =============================================================================

add_executable(
  display_node

  src/display_node.cpp
)

target_include_directories(
  display_node

  PRIVATE

    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

ament_target_dependencies(
  display_node

  rclcpp
  std_msgs
  sensor_msgs
  cv_bridge
)

target_link_libraries(
  display_node

  ${OpenCV_LIBS}
  "${cpp_typesupport_target}"
)


# =============================================================================
# Installation
# =============================================================================

install(
  TARGETS
    cam_ximea

  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(
  TARGETS
    cam_publish_node
    data_logger_node
    display_node

  RUNTIME DESTINATION
    lib/${PROJECT_NAME}
)

install(
  DIRECTORY
    include/

  DESTINATION
    include
)

install(
  DIRECTORY
    config/
    launch/

  DESTINATION
    share/${PROJECT_NAME}
)


# =============================================================================
# Export
# =============================================================================

ament_export_include_directories(
  include
)

ament_export_dependencies(
  rosidl_default_runtime
)

ament_package()