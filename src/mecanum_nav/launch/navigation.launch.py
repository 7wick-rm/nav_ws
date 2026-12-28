import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

ODOM = '/odometry/filtered'


def generate_launch_description():
    pkg = get_package_share_directory('mecanum_nav')
    params = os.path.join(pkg, 'config', 'nav2_params.yaml')

    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg, 'launch', 'sim.launch.py')),
        launch_arguments={'world': LaunchConfiguration('world'), 'rviz': LaunchConfiguration('rviz'),
                          'ekf': 'true', 'drift': LaunchConfiguration('drift')}.items())

    # moving boxes (only exist in nav_world.sdf / gate_world.sdf; harmless otherwise)
    dyn_bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge', name='dyn_box_bridge',
        arguments=['/model/dyn_box/cmd_vel@geometry_msgs/msg/Twist]ignition.msgs.Twist',
                   '/model/dyn_box2/cmd_vel@geometry_msgs/msg/Twist]ignition.msgs.Twist'],
        parameters=[{'use_sim_time': True}], output='screen')
    enabled = ParameterValue(LaunchConfiguration('dynamic'), value_type=bool)
    driver1 = Node(
        package='mecanum_nav', executable='dynamic_obstacle.py', name='dynamic_obstacle',
        parameters=[{'use_sim_time': True, 'enabled': enabled, 'model': 'dyn_box', 'along_x': False,
                     'direction': 1.0, 'speed': 0.4, 'half_range': 3.0, 'start_delay': 3.0}],
        output='screen')
    driver2 = Node(
        package='mecanum_nav', executable='dynamic_obstacle.py', name='dynamic_obstacle_2',
        parameters=[{'use_sim_time': True, 'enabled': enabled, 'model': 'dyn_box2', 'along_x': False,
                     'direction': -1.0, 'speed': 0.3, 'half_range': 3.0, 'start_delay': 3.0}],
        output='screen')

    # last line of defence: everything that moves the base goes through it
    safety = Node(
        package='mecanum_nav', executable='dynamic_safety_filter.py', name='dynamic_safety_filter',
        parameters=[{'use_sim_time': True}], remappings=[('odom', ODOM)], output='screen')

    map_server = Node(
        package='nav2_map_server', executable='map_server', name='map_server',
        parameters=[params, {'yaml_filename': LaunchConfiguration('map')}], output='screen')
    amcl = Node(
        package='nav2_amcl', executable='amcl', name='amcl', parameters=[params], output='screen')
    lifecycle_loc = Node(
        package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager_localization',
        parameters=[{'use_sim_time': True, 'autostart': True, 'node_names': ['map_server', 'amcl']}],
        output='screen')

    controller = Node(
        package='nav2_controller', executable='controller_server', name='controller_server',
        parameters=[params], remappings=[('cmd_vel', 'cmd_vel_nav'), ('odom', ODOM)], output='screen')
    planner = Node(
        package='nav2_planner', executable='planner_server', name='planner_server',
        parameters=[params], output='screen')
    behaviors = Node(
        package='nav2_behaviors', executable='behavior_server', name='behavior_server',
        parameters=[params], remappings=[('cmd_vel', 'cmd_vel_nav')], output='screen')
    bt_navigator = Node(
        package='nav2_bt_navigator', executable='bt_navigator', name='bt_navigator',
        parameters=[params], remappings=[('odom', ODOM)], output='screen')
    lifecycle_nav = Node(
        package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager_navigation',
        parameters=[{'use_sim_time': True, 'autostart': True,
                     'node_names': ['controller_server', 'planner_server', 'behavior_server', 'bt_navigator']}],
        output='screen')

    nav2 = TimerAction(period=6.0, actions=[map_server, amcl, lifecycle_loc,
                                            controller, planner, behaviors, bt_navigator, lifecycle_nav])

    return LaunchDescription([
        DeclareLaunchArgument('world', default_value='nav_world.sdf'),
        DeclareLaunchArgument('map', default_value=os.path.expanduser('~/nav_ws/maps/room.yaml'),
                              description='occupancy map (yaml) of the world'),
        DeclareLaunchArgument('dynamic', default_value='true', description='false = keep the crossing boxes parked'),
        DeclareLaunchArgument('drift', default_value='true', description='inject wheel-odometry scale errors'),
        DeclareLaunchArgument('rviz', default_value='true'),
        sim, dyn_bridge, driver1, driver2, safety, nav2,
    ])