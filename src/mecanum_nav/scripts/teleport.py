#!/usr/bin/env python3
"""Reposition the robot PROPERLY: Gazebo pose + wheel-odometry pose + costmaps.

Dragging the robot with Gazebo's move tool teleports it without touching wheel
odometry, so `odom`, the costmaps and the safety filter's tracks all disagree
with reality (ghost obstacles, wrong positions). This script keeps them in step:

  1. stops the robot and moves it in Gazebo (ign service /world/<w>/set_pose);
  2. publishes the same pose to every localization layer that is running (odom == map ==
     world at spawn, so the numbers are identical): /set_odom_pose (wheel odometry),
     /set_pose (robot_localization EKF) and /initialpose (AMCL);
  3. clears the local and global costmaps.

    ros2 run mecanum_nav teleport.py X Y [YAW_DEG] [--odom-only] [--world W] [--model M]

--odom-only skips the Gazebo move (use it if you moved the robot yourself and
just want odometry, the EKF, AMCL and the costmaps to catch up).
"""
import argparse
import math
import subprocess
import sys
import time

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from rclpy.utilities import remove_ros_args


def gazebo_set_pose(world, model, x, y, yaw):
    req = (f'name: "{model}", position: {{x: {x}, y: {y}, z: 0.05}}, '
           f'orientation: {{x: 0, y: 0, z: {math.sin(yaw / 2.0):.6f}, w: {math.cos(yaw / 2.0):.6f}}}')
    cmd = ['ign', 'service', '-s', f'/world/{world}/set_pose',
           '--reqtype', 'ignition.msgs.Pose', '--reptype', 'ignition.msgs.Boolean',
           '--timeout', '3000', '--req', req]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, str(e)
    text = (out.stdout + out.stderr).strip()
    return (out.returncode == 0 and 'true' in text.lower()), text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('x', type=float)
    ap.add_argument('y', type=float)
    ap.add_argument('yaw_deg', type=float, nargs='?', default=0.0)
    ap.add_argument('--world', default='obstacle_world')
    ap.add_argument('--model', default='mecanum_bot')
    ap.add_argument('--odom-only', action='store_true')
    args = ap.parse_args(remove_ros_args(sys.argv)[1:])
    yaw = math.radians(args.yaw_deg)

    rclpy.init()
    node = rclpy.create_node('teleport')
    cmd_pub = node.create_publisher(Twist, 'cmd_vel', 10)

    def spin(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)

    for _ in range(5):                      # make sure it is not still driving
        cmd_pub.publish(Twist())
        spin(0.05)

    if not args.odom_only:
        ok, text = gazebo_set_pose(args.world, args.model, args.x, args.y, yaw)
        if not ok:
            print(f'FAIL: Gazebo set_pose did not succeed, so odometry was NOT changed.\n{text}')
            node.destroy_node()
            rclpy.try_shutdown()
            return 1
        print(f'Gazebo: {args.model} moved to ({args.x}, {args.y}), yaw {args.yaw_deg} deg')
        spin(0.3)

    def make_msg(frame):
        m = PoseWithCovarianceStamped()
        m.header.frame_id = frame
        m.pose.pose.position.x, m.pose.pose.position.y = args.x, args.y
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
        for i in (0, 7, 35):
            m.pose.covariance[i] = 0.01
        return m

    # (topic, frame): whoever is not running simply never receives it
    layers = (('set_odom_pose', 'odom'), ('set_pose', 'odom'), ('initialpose', 'map'))
    pubs = [(node.create_publisher(PoseWithCovarianceStamped, t, 10), f, t) for t, f in layers]
    spin(1.0)                                # let discovery finish
    for _ in range(3):
        for pub, frame, _t in pubs:
            pub.publish(make_msg(frame))
        spin(0.1)
    print('pose published to: ' + ', '.join(f'/{t} ({pub.get_subscription_count()} listener(s))' for pub, _f, t in pubs))
    if pubs[0][0].get_subscription_count() == 0:
        print('WARNING: nothing is listening on /set_odom_pose (is mecanum_odom running?)')
    spin(0.5)

    try:                                    # clear costmaps if Nav2 is up (optional)
        from nav2_msgs.srv import ClearEntireCostmap
        for name in ('/local_costmap/clear_entirely_local_costmap',
                     '/global_costmap/clear_entirely_global_costmap'):
            cli = node.create_client(ClearEntireCostmap, name)
            if cli.wait_for_service(timeout_sec=1.0):
                fut = cli.call_async(ClearEntireCostmap.Request())
                end = time.monotonic() + 2.0
                while not fut.done() and time.monotonic() < end:
                    rclpy.spin_once(node, timeout_sec=0.05)
                print(f'cleared {name.split("/")[1]}')
    except ImportError:
        pass

    node.destroy_node()
    rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())