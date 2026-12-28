#!/usr/bin/env python3
"""Republish the bridged Gazebo IMU (/imu/raw) as /imu with sensible covariances.

Gazebo's IMU message carries no covariance (all zeros). robot_localization weighs every
measurement by its covariance, so a zero covariance means "infinitely certain". These
values reflect the simulated sensor noise (gyro sigma 2e-4 rad/s) with some margin.
Also marks the orientation as invalid (covariance[0] = -1, REP-145) if the quaternion
is all zeros.
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu


class ImuRelay(Node):
    def __init__(self):
        super().__init__('imu_relay')
        self.declare_parameter('gyro_var', 1e-5)        # (rad/s)^2
        self.declare_parameter('accel_var', 4e-2)       # (m/s^2)^2
        self.declare_parameter('orient_var', 1e-3)      # rad^2
        self.gv = self.get_parameter('gyro_var').value
        self.av = self.get_parameter('accel_var').value
        self.ov = self.get_parameter('orient_var').value
        self.pub = self.create_publisher(Imu, 'imu', 20)
        self.create_subscription(Imu, 'imu/raw', self.on_imu, 50)

    def on_imu(self, msg):
        q = msg.orientation
        if q.x == 0.0 and q.y == 0.0 and q.z == 0.0 and q.w == 0.0:
            msg.orientation_covariance[0] = -1.0
        else:
            for i in (0, 4, 8):
                msg.orientation_covariance[i] = self.ov
        for i in (0, 4, 8):
            msg.angular_velocity_covariance[i] = self.gv
            msg.linear_acceleration_covariance[i] = self.av
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = ImuRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()