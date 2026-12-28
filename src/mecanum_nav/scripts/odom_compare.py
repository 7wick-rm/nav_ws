#!/usr/bin/env python3
"""Print, once a second, the pose from wheel odometry (/odom), the EKF (/odometry/filtered)
and Gazebo ground truth (/ground_truth/odom), with each estimate's error against the truth.

Use it to see what the IMU buys you: launch with drift:=true (wheel scale errors), drive or
rotate the robot, and compare the 'wheel' and 'ekf' error columns. Poses share a frame only
while odom == world, i.e. since spawn or since teleport.py.

    ros2 run mecanum_nav odom_compare.py --ros-args -p use_sim_time:=true
"""
import math

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class OdomCompare(Node):
    def __init__(self):
        super().__init__('odom_compare')
        self.p = {}
        for key, topic in (('wheel', '/odom'), ('ekf', '/odometry/filtered'), ('truth', '/ground_truth/odom')):
            self.create_subscription(Odometry, topic, lambda m, k=key: self.on(k, m), 10)
        self.create_timer(1.0, self.report)

    def on(self, key, msg):
        q = msg.pose.pose
        self.p[key] = (q.position.x, q.position.y, math.degrees(yaw_of(q.orientation)))

    def report(self):
        if 'truth' not in self.p:
            print('waiting for /ground_truth/odom ...')
            return
        tx, ty, tyaw = self.p['truth']
        row = f'truth ({tx:6.2f},{ty:6.2f}) {tyaw:7.1f} deg'
        for key in ('wheel', 'ekf'):
            if key not in self.p:
                row += f' | {key}: no data'
                continue
            x, y, yaw = self.p[key]
            dyaw = (yaw - tyaw + 180.0) % 360.0 - 180.0
            row += f' | {key}: pos err {math.hypot(x - tx, y - ty):5.3f} m, yaw err {dyaw:+6.2f} deg'
        print(row)


def main():
    rclpy.init()
    node = OdomCompare()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()