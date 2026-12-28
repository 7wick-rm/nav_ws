cmake_minimum_required(VERSION 3.8)
project(mecanum_nav)
find_package(ament_cmake REQUIRED)
install(DIRECTORY urdf worlds launch rviz config DESTINATION share/${PROJECT_NAME})
install(PROGRAMS
  scripts/mecanum_odom.py
  scripts/imu_relay.py
  scripts/odom_compare.py
  scripts/keyboard_teleop.py
  scripts/dynamic_obstacle.py
  scripts/dynamic_safety_filter.py
  scripts/nav_goto.py
  scripts/parallel_park.py
  scripts/teleport.py
  scripts/motion_test.py
  DESTINATION lib/${PROJECT_NAME})
ament_package()