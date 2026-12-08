cmake_minimum_required(VERSION 3.8)
project(openei_slide_driver)

find_package(ament_cmake REQUIRED)
find_package(action_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "action/SlideMove.action"
  DEPENDENCIES action_msgs
)

install(PROGRAMS
  scripts/sv630n_slide_node.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
