import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

ODOM = '/odometry/filtered'
# moving boxes (must match tools/make_world.py LANES): name, along_x, direction, speed, half_range
DYNAMIC = [('dyn_box1', False, 1.0, 0.40, 2.2), ('dyn_box2', False, -1.0, 0.30, 1.95),
           ('dyn_box3', True, 1.0, 0.35, 2.3), ('dyn_box4', False, 1.0, 0.25, 2.0)]


def generate_launch_description():
    pkg = get_package_share_directory('mecanum_nav')
    params = os.path.join(pkg, 'config', 'nav2_params.yaml')

    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg, 'launch', 'sim.launch.py')),
        launch_arguments={'world': LaunchConfiguration('world'), 'rviz': LaunchConfiguration('rviz'),
                          'ekf': 'true', 'drift': LaunchConfiguration('drift')}.items())

    dyn_bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge', name='dyn_box_bridge',
        arguments=[f'/model/{n}/cmd_vel@geometry_msgs/msg/Twist]ignition.msgs.Twist' for n, *_ in DYNAMIC],
        parameters=[{'use_sim_time': True}], output='screen')
    enabled = ParameterValue(LaunchConfiguration('dynamic'), value_type=bool)
    drivers = [Node(
        package='mecanum_nav', executable='dynamic_obstacle.py', name=f'dynamic_obstacle_{i + 1}',
        parameters=[{'use_sim_time': True, 'enabled': enabled, 'model': n, 'along_x': ax,
                     'direction': d, 'speed': sp, 'half_range': hr, 'start_delay': 3.0}],
        output='screen') for i, (n, ax, d, sp, hr) in enumerate(DYNAMIC)]

    # last line of defence: everything that moves the base goes through it
    safety = Node(
        package='mecanum_nav', executable='dynamic_safety_filter.py', name='dynamic_safety_filter',
        parameters=[{'use_sim_time': True}], remappings=[('odom', ODOM)], output='screen')

    map_server = Node(
        package='nav2_map_server', executable='map_server', name='map_server',
        parameters=[params, {'yaml_filename': LaunchConfiguration('map')}], output='screen')
    amcl = Node(package='nav2_amcl', executable='amcl', name='amcl', parameters=[params], output='screen')
    lifecycle_loc = Node(
        package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager_localization',
        parameters=[{'use_sim_time': True, 'autostart': True, 'node_names': ['map_server', 'amcl']}], output='screen')

    controller = Node(
        package='nav2_controller', executable='controller_server', name='controller_server',
        parameters=[params], remappings=[('cmd_vel', 'cmd_vel_nav'), ('odom', ODOM)], output='screen')
    planner = Node(package='nav2_planner', executable='planner_server', name='planner_server',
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
        DeclareLaunchArgument('world', default_value='warehouse_world.sdf'),
        DeclareLaunchArgument('map', default_value=os.path.join(pkg, 'maps', 'warehouse.yaml'),
                              description='occupancy map (yaml) of the world; tools/make_map.py can generate one'),
        DeclareLaunchArgument('dynamic', default_value='true', description='false = keep the crossing boxes parked'),
        DeclareLaunchArgument('drift', default_value='true', description='inject wheel-odometry scale errors'),
        DeclareLaunchArgument('rviz', default_value='true'),
        sim, dyn_bridge, *drivers, safety, nav2,
    ])
