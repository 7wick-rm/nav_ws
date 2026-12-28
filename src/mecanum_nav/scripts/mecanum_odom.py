#!/usr/bin/env python3
"""Wheel odometry for a 4-wheel mecanum base.

Integrates wheel joint *positions* (not velocities) using the same kinematic
convention as Gazebo's MecanumDrive plugin:
  fl = (vx - vy - w*L)/r      fr = (vx + vy + w*L)/r
  bl = (vx + vy - w*L)/r      br = (vx - vy + w*L)/r
with L = (wheel_separation + wheelbase) / 2.
Publishes nav_msgs/Odometry on /odom and the odom -> base_frame TF.

/set_odom_pose (geometry_msgs/PoseWithCovarianceStamped) sets the odometry pose, e.g. after the
robot has been repositioned in the simulator (see teleport.py). /initialpose is NOT used here: it is
AMCL's topic (map frame).

Optional error injection so localization has something to correct (a simulated robot never slips):
  xy_scale / yaw_scale  multiply the integrated translation / rotation (1.0 = perfect)
  vel_noise             gaussian noise on the wheel-derived velocities (m/s, rad/s)
"""
import math
import random

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from tf2_ros import TransformBroadcaster

WHEELS = ['front_left', 'front_right', 'back_left', 'back_right']


class MecanumOdom(Node):
    def __init__(self):
        super().__init__('mecanum_odom')
        self.declare_parameter('wheel_radius', 0.05)
        self.declare_parameter('wheelbase', 0.30)
        self.declare_parameter('wheel_separation', 0.30)
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_footprint')
        self.declare_parameter('publish_tf', True)
        self.declare_parameter('publish_rate', 50.0)
        self.declare_parameter('xy_scale', 1.0)
        self.declare_parameter('yaw_scale', 1.0)
        self.declare_parameter('vel_noise', 0.0)

        self.r = self.get_parameter('wheel_radius').value
        wb = self.get_parameter('wheelbase').value
        ws = self.get_parameter('wheel_separation').value
        self.L = 0.5 * (wb + ws)
        self.odom_frame = self.get_parameter('odom_frame').value
        self.base_frame = self.get_parameter('base_frame').value
        self.publish_tf = self.get_parameter('publish_tf').value
        self.period_ns = int(1e9 / self.get_parameter('publish_rate').value)
        self.xy_scale = self.get_parameter('xy_scale').value
        self.yaw_scale = self.get_parameter('yaw_scale').value
        self.vel_noise = self.get_parameter('vel_noise').value

        self.x = 0.0
        self.y = 0.0
        self.th = 0.0
        self.prev_pos = None
        self.last_pub_ns = None
        # body-frame motion accumulated since the last publish
        self.acc_dx = 0.0
        self.acc_dy = 0.0
        self.acc_dth = 0.0
        self.acc_dt = 0.0
        self.prev_ns = None

        self.pub = self.create_publisher(Odometry, 'odom', 10)
        self.tf_br = TransformBroadcaster(self)
        self.create_subscription(JointState, 'joint_states', self.on_joints, 50)
        self.create_subscription(PoseWithCovarianceStamped, 'set_odom_pose',
                                 self.on_set_pose, 10)
        self.get_logger().info(
            f'mecanum_odom: r={self.r} L={self.L} '
            f'{self.odom_frame}->{self.base_frame}')

    def on_set_pose(self, msg: PoseWithCovarianceStamped):
        p = msg.pose.pose
        q = p.orientation
        self.x = p.position.x
        self.y = p.position.y
        self.th = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                             1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        # re-baseline on the next joint_states message so nothing is integrated across the jump
        self.prev_pos = None
        self.acc_dx = self.acc_dy = self.acc_dth = self.acc_dt = 0.0
        self.get_logger().info(
            f'odometry pose set to x={self.x:.2f} y={self.y:.2f} '
            f'yaw={math.degrees(self.th):.1f} deg')

    def on_joints(self, msg: JointState):
        idx = {n: i for i, n in enumerate(msg.name)}
        try:
            pos = [msg.position[idx[f'{w}_wheel_joint']] for w in WHEELS]
        except KeyError:
            return  # not all wheel joints present yet
        now_ns = Time.from_msg(msg.header.stamp).nanoseconds

        if self.prev_pos is None:
            self.prev_pos = pos
            self.prev_ns = now_ns
            self.last_pub_ns = now_ns
            return

        dt = (now_ns - self.prev_ns) * 1e-9
        if dt <= 0.0:
            return
        dfl, dfr, dbl, dbr = [p - q for p, q in zip(pos, self.prev_pos)]
        self.prev_pos = pos
        self.prev_ns = now_ns

        dx = self.r / 4.0 * (dfl + dfr + dbl + dbr)
        dy = self.r / 4.0 * (-dfl + dfr + dbl - dbr)
        dth = self.r / (4.0 * self.L) * (-dfl + dfr - dbl + dbr)
        dx, dy, dth = dx * self.xy_scale, dy * self.xy_scale, dth * self.yaw_scale
        if self.vel_noise > 0.0:
            dx += random.gauss(0.0, self.vel_noise * dt)
            dy += random.gauss(0.0, self.vel_noise * dt)
            dth += random.gauss(0.0, self.vel_noise * dt)

        mid = self.th + 0.5 * dth
        self.x += dx * math.cos(mid) - dy * math.sin(mid)
        self.y += dx * math.sin(mid) + dy * math.cos(mid)
        self.th += dth

        self.acc_dx += dx
        self.acc_dy += dy
        self.acc_dth += dth
        self.acc_dt += dt

        if now_ns - self.last_pub_ns >= self.period_ns and self.acc_dt > 0.0:
            self.publish(msg.header.stamp)
            self.last_pub_ns = now_ns
            self.acc_dx = self.acc_dy = self.acc_dth = self.acc_dt = 0.0

    def publish(self, stamp):
        qz = math.sin(0.5 * self.th)
        qw = math.cos(0.5 * self.th)

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self.odom_frame
        odom.child_frame_id = self.base_frame
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw
        odom.twist.twist.linear.x = self.acc_dx / self.acc_dt
        odom.twist.twist.linear.y = self.acc_dy / self.acc_dt
        odom.twist.twist.angular.z = self.acc_dth / self.acc_dt
        # Placeholder covariances (x, y, yaw); tune later for the EKF/Nav2.
        odom.pose.covariance[0] = 1e-3
        odom.pose.covariance[7] = 1e-3
        odom.pose.covariance[35] = 1e-2
        odom.twist.covariance[0] = 1e-3
        odom.twist.covariance[7] = 1e-3
        odom.twist.covariance[35] = 1e-2
        self.pub.publish(odom)

        if self.publish_tf:
            t = TransformStamped()
            t.header.stamp = stamp
            t.header.frame_id = self.odom_frame
            t.child_frame_id = self.base_frame
            t.transform.translation.x = self.x
            t.transform.translation.y = self.y
            t.transform.rotation.z = qz
            t.transform.rotation.w = qw
            self.tf_br.sendTransform(t)


def main():
    rclpy.init()
    node = MecanumOdom()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()