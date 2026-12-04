cmake_minimum_required(VERSION 3.16)
project(cam_pkg)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra -Wpedantic)

#find path to the required package 
find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(message_filters REQUIRED)
find_package(OpenCV REQUIRED)
find_package(rosidl_default_generators REQUIRED)

# msg
rosidl_generate_interfaces(${PROJECT_NAME} 
	"msg/SynchronizedImages.msg" 
	DEPENDENCIES std_msgs sensor_msgs
)

#path settings
set(XI_INC "/opt/XIMEA/include")
set(XI_LIB "/usr/lib/libm3api.so")
set(XI_WRAP "/opt/XIMEA/samples/_libs/xiAPIplusOpenCV")

#customized library for source files
add_library(cam_ximea 
	src/ximea/ximea.cpp 
	src/ximea/display_info.cpp 
	${XI_WRAP}/xiApiPlusOcv.cpp
)

# custom include library
target_include_directories(cam_ximea 
	PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> 
	$<INSTALL_INTERFACE:include> 
	${XI_INC} ${XI_WRAP}
)
#linking
target_link_libraries(cam_ximea 
	${OpenCV_LIBS} 
	${XI_LIB}
)

# for each node: make each node executable
# image capturing, data logging, dashboard
foreach(n cam_publish_node data_logger_node display_node)
 add_executable(${n} src/${n}.cpp)
 target_include_directories(${n} PRIVATE include)
 ament_target_dependencies(${n} rclcpp std_msgs sensor_msgs geometry_msgs cv_bridge message_filters)
 target_link_libraries(${n} ${OpenCV_LIBS})
 rosidl_target_interfaces(${n} ${PROJECT_NAME} "rosidl_typesupport_cpp")
endforeach()

# camera sync. settings
target_compile_definitions(cam_publish_node 
	PRIVATE SYNC_CAMERAS=1
)
# library linking
target_link_libraries(cam_publish_node 
	cam_ximea
)

#install
install(TARGETS 
	cam_ximea 
	cam_publish_node 
	data_logger_node 
	display_node 
	DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY 
	include/ DESTINATION include
)
install(DIRECTORY 
	config 
	launch 
	DESTINATION share/${PROJECT_NAME}
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
