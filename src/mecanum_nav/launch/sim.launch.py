import os
import re
import subprocess

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import xacro

WORLD = 'obstacle_world'   # <world name> in every worlds/*.sdf (keeps bridge topics fixed)
MODEL = 'mecanum_bot'
# After sdformat's fixed-joint lumping, base_link/front_marker/lidar_link/imu_link are merged into
# base_footprint, the chassis body node the friction direction must be expressed in.
CHASSIS_LINK = 'base_footprint'
WORK_DIR = '/tmp/mecanum_nav'


def build_sdf(robot_description: str) -> str:
    """URDF -> SDF, then pin fdir1 to the chassis frame (sdformat drops the frame attribute)."""
    os.makedirs(WORK_DIR, exist_ok=True)
    urdf_path = os.path.join(WORK_DIR, f'{MODEL}.urdf')
    sdf_path = os.path.join(WORK_DIR, f'{MODEL}.sdf')
    with open(urdf_path, 'w') as f:
        f.write(robot_description)
    result = subprocess.run(['ign', 'sdf', '-p', urdf_path], capture_output=True, text=True)
    if result.returncode != 0 or '<sdf' not in result.stdout:
        raise RuntimeError(f'`ign sdf -p` failed (rc={result.returncode}):\n{result.stderr or result.stdout}')
    sdf, n = re.subn(r'<fdir1>', f"<fdir1 ignition:expressed_in='{CHASSIS_LINK}'>", result.stdout)
    if n != 4:
        raise RuntimeError(f'expected 4 <fdir1> elements in converted SDF, found {n}; see {urdf_path}')
    with open(sdf_path, 'w') as f:
        f.write(sdf)
    return sdf_path


def generate_launch_description():
    pkg = get_package_share_directory('mecanum_nav')
    xacro_file = os.path.join(pkg, 'urdf', 'mecanum_bot.urdf.xacro')
    rviz_config = os.path.join(pkg, 'rviz', 'nav.rviz')
    ekf_config = os.path.join(pkg, 'config', 'ekf.yaml')
    robot_description = xacro.process_file(xacro_file).toxml()
    sdf_path = build_sdf(robot_description)

    use_rviz = LaunchConfiguration('rviz')
    ekf = LaunchConfiguration('ekf')
    drift = LaunchConfiguration('drift')
    world = PathJoinSubstitution([pkg, 'worlds', LaunchConfiguration('world')])

    # city textures are referenced as model://mecanum_city/textures/...: put <share>/models on Gazebo's resource path
    resource_path = os.path.join(pkg, 'models') + ':' + os.environ.get('IGN_GAZEBO_RESOURCE_PATH', '')
    gz = ExecuteProcess(cmd=['ign', 'gazebo', '-r', world], output='screen',
                        additional_env={'IGN_GAZEBO_RESOURCE_PATH': resource_path})

    rsp = Node(
        package='robot_state_publisher', executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description, 'use_sim_time': True}],
        output='screen')

    spawn = Node(
        package='ros_gz_sim', executable='create',
        arguments=['-name', MODEL, '-file', sdf_path, '-x', '0', '-y', '0', '-z', '0.05'],
        output='screen')

    joint_state_gz = f'/world/{WORLD}/model/{MODEL}/joint_state'
    bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock',
            '/cmd_vel@geometry_msgs/msg/Twist]ignition.msgs.Twist',
            '/scan@sensor_msgs/msg/LaserScan[ignition.msgs.LaserScan',
            '/imu/raw@sensor_msgs/msg/Imu[ignition.msgs.IMU',
            '/ground_truth/odom@nav_msgs/msg/Odometry[ignition.msgs.Odometry',
            f'{joint_state_gz}@sensor_msgs/msg/JointState[ignition.msgs.Model',
        ],
        remappings=[(joint_state_gz, '/joint_states')],
        parameters=[{'use_sim_time': True}],
        output='screen')

    imu_relay = Node(
        package='mecanum_nav', executable='imu_relay.py', name='imu_relay',
        parameters=[{'use_sim_time': True}], output='screen')

    # Wheel odometry. With the EKF on, the EKF owns the odom -> base_footprint TF.
    # drift:=true injects a scale error (xy 0.97, yaw 1.03) so the IMU and AMCL have something to correct.
    as_float = lambda expr: ParameterValue(PythonExpression(expr), value_type=float)  # noqa: E731
    odom = Node(
        package='mecanum_nav', executable='mecanum_odom.py', name='mecanum_odom',
        parameters=[{
            'use_sim_time': True,
            'wheel_radius': 0.05, 'wheelbase': 0.30, 'wheel_separation': 0.30,
            'odom_frame': 'odom', 'base_frame': 'base_footprint',
            'publish_tf': ParameterValue(PythonExpression(["'", ekf, "' != 'true'"]), value_type=bool),
            'xy_scale': as_float(["0.97 if '", drift, "' == 'true' else 1.0"]),
            'yaw_scale': as_float(["1.03 if '", drift, "' == 'true' else 1.0"]),
            'vel_noise': as_float(["0.01 if '", drift, "' == 'true' else 0.0"]),
        }],
        output='screen')

    ekf_node = Node(
        package='robot_localization', executable='ekf_node', name='ekf_filter_node',
        parameters=[ekf_config], condition=IfCondition(ekf), output='screen')

    rviz = Node(
        package='rviz2', executable='rviz2', arguments=['-d', rviz_config],
        parameters=[{'use_sim_time': True}], condition=IfCondition(use_rviz), output='screen')

    return LaunchDescription([
        DeclareLaunchArgument('rviz', default_value='true', description='Start RViz2'),
        DeclareLaunchArgument('world', default_value='obstacle_world.sdf',
                              description='obstacle_world.sdf (plain mapping world), gate_world.sdf, city_world.sdf'),
        DeclareLaunchArgument('ekf', default_value='true',
                              description='true: robot_localization EKF fuses wheel odometry + IMU'),
        DeclareLaunchArgument('drift', default_value='false',
                              description='true: inject wheel-odometry scale errors'),
        gz, rsp,
        TimerAction(period=4.0, actions=[spawn]),
        bridge, imu_relay, odom, ekf_node, rviz,
    ])