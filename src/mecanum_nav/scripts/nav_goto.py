#!/usr/bin/env python3
"""Send one NavigateToPose goal (map frame) and report how the run went.

    ros2 run mecanum_nav nav_goto.py --ros-args -p use_sim_time:=true -p x:=4.0 -p y:=-3.0 -p yaw_deg:=0.0

Judged on independent evidence (Gazebo ground truth, which the navigation stack never sees):
  * success and final error to the goal;
  * min clearance: closest LiDAR return to the robot's square footprint (the LiDAR is blind inside
    0.12 m, so values below ~0.03 m mean "touching");
  * localization error: AMCL's map->base_footprint pose vs ground truth (max and final);
  * distance travelled / detour, and a 1 s timeline with the controller's output (/cmd_vel_nav)
    next to what the safety filter actually sent (/cmd_vel).
Ground truth is in the Gazebo world frame, which equals the map frame (the map was built at spawn = origin).
"""
import math
import sys
import time

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformException, TransformListener

STATUS = {GoalStatus.STATUS_SUCCEEDED: 'SUCCEEDED', GoalStatus.STATUS_ABORTED: 'ABORTED',
          GoalStatus.STATUS_CANCELED: 'CANCELED'}


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class NavGoto(Node):
    def __init__(self):
        super().__init__('nav_goto')
        self.declare_parameter('x', 0.0)
        self.declare_parameter('y', 0.0)
        self.declare_parameter('yaw_deg', 0.0)
        self.declare_parameter('timeout', 120.0)           # sim seconds
        self.declare_parameter('half_x', 0.20)
        self.declare_parameter('half_y', 0.20)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.client = ActionClient(self, NavigateToPose, 'navigate_to_pose')

        self.lidar_tf = None
        self.nav_cmd = (0.0, 0.0, 0.0)
        self.out_cmd = (0.0, 0.0, 0.0)
        self.gt = None
        self.gt0 = None
        self.run_t0 = None
        self.travelled = 0.0
        self.min_clear, self.min_clear_t, self.min_clear_xy = math.inf, 0.0, (0.0, 0.0)
        self.loc_err_max, self.loc_err_last = 0.0, None
        self.timeline, self.last_sample = [], None
        self.remaining = None
        self.create_subscription(LaserScan, 'scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, 'ground_truth/odom', self.on_gt, 10)
        self.create_subscription(Twist, 'cmd_vel_nav', lambda m: setattr(self, 'nav_cmd', (m.linear.x, m.linear.y, m.angular.z)), 10)
        self.create_subscription(Twist, 'cmd_vel', lambda m: setattr(self, 'out_cmd', (m.linear.x, m.linear.y, m.angular.z)), 10)

    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def spin_wall(self, predicate, timeout_s):
        end = time.monotonic() + timeout_s
        while rclpy.ok() and not predicate():
            if time.monotonic() > end:
                return False
            rclpy.spin_once(self, timeout_sec=0.1)
        return predicate()

    def on_gt(self, msg):
        p = msg.pose.pose
        cur = (p.position.x, p.position.y, yaw_of(p.orientation))
        if self.gt0 is None:
            self.gt0 = cur
        if self.run_t0 is not None and self.gt is not None:
            self.travelled += math.hypot(cur[0] - self.gt[0], cur[1] - self.gt[1])
        self.gt = cur
        if self.run_t0 is None:
            return
        t = self.now_s() - self.run_t0
        try:                                                    # AMCL estimate vs truth
            tr = self.tf_buffer.lookup_transform('map', 'base_footprint', Time()).transform
            err = math.hypot(tr.translation.x - cur[0], tr.translation.y - cur[1])
            self.loc_err_last = err
            self.loc_err_max = max(self.loc_err_max, err)
        except TransformException:
            pass
        if self.last_sample is None or t - self.last_sample >= 1.0:
            self.last_sample = t
            self.timeline.append((t, cur[0], cur[1], math.degrees(cur[2]), self.nav_cmd, self.out_cmd, self.remaining))

    def on_scan(self, msg):
        if self.lidar_tf is None:
            try:
                t = self.tf_buffer.lookup_transform('base_footprint', 'lidar_link', Time())
            except TransformException:
                return
            self.lidar_tf = (t.transform.translation.x, t.transform.translation.y, yaw_of(t.transform.rotation))
        if self.run_t0 is None or self.gt is None:
            return
        tx, ty, tyaw = self.lidar_tf
        c, s = math.cos(tyaw), math.sin(tyaw)
        hx, hy = self.get_parameter('half_x').value, self.get_parameter('half_y').value
        best, ang = math.inf, msg.angle_min
        for r in msg.ranges:
            if math.isfinite(r) and msg.range_min <= r <= msg.range_max:
                lx, ly = r * math.cos(ang), r * math.sin(ang)
                x, y = tx + c * lx - s * ly, ty + s * lx + c * ly
                best = min(best, math.hypot(max(abs(x) - hx, 0.0), max(abs(y) - hy, 0.0)))
            ang += msg.angle_increment
        if best < self.min_clear:
            self.min_clear, self.min_clear_t = best, self.now_s() - self.run_t0
            self.min_clear_xy = (self.gt[0], self.gt[1])

    def on_feedback(self, fb):
        self.remaining = fb.feedback.distance_remaining

    def run(self):
        if not self.client.wait_for_server(timeout_sec=15.0):
            print('FAIL: navigate_to_pose not available (is navigation.launch.py up and the Nav2 nodes active?)')
            return 1
        if not self.spin_wall(lambda: self.now_s() > 0.0 and self.gt is not None and self.lidar_tf is not None, 15.0):
            print('FAIL: no clock / ground truth / lidar TF (did you pass --ros-args -p use_sim_time:=true ?)')
            return 1
        gx, gy = self.get_parameter('x').value, self.get_parameter('y').value
        gyaw = math.radians(self.get_parameter('yaw_deg').value)
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = 'map'
        goal.pose.pose.position.x, goal.pose.pose.position.y = gx, gy
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(gyaw / 2), math.cos(gyaw / 2)

        start = self.gt
        self.run_t0 = self.now_s()
        fut = self.client.send_goal_async(goal, feedback_callback=self.on_feedback)
        if not self.spin_wall(fut.done, 10.0) or not fut.result().accepted:
            print('FAIL: goal rejected (is AMCL localized? set the initial pose or wait a few seconds)')
            return 1
        handle = fut.result()
        res = handle.get_result_async()
        timeout = self.get_parameter('timeout').value
        t0 = self.now_s()
        while rclpy.ok() and not res.done() and self.now_s() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.1)
        elapsed = self.now_s() - self.run_t0
        if not res.done():
            handle.cancel_goal_async()
            self.spin_wall(lambda: False, 1.0)
            status = 'TIMEOUT (goal cancelled)'
        else:
            status = STATUS.get(res.result().status, str(res.result().status))

        err = math.hypot(self.gt[0] - gx, self.gt[1] - gy)
        yerr = math.degrees(math.atan2(math.sin(self.gt[2] - gyaw), math.cos(self.gt[2] - gyaw)))
        direct = math.hypot(gx - start[0], gy - start[1])
        ok_goal, ok_clear = status == 'SUCCEEDED', self.min_clear >= 0.05
        print('\n=== navigation report ===')
        print(f'goal              : ({gx:.2f}, {gy:.2f}, {math.degrees(gyaw):.0f} deg) from ({start[0]:.2f}, {start[1]:.2f})')
        print(f'result            : {status}')
        print(f'sim time          : {elapsed:.1f} s')
        print(f'final error       : {err:.2f} m, {yerr:+.1f} deg (ground truth)')
        print(f'distance travelled: {self.travelled:.2f} m (straight line {direct:.2f} m, detour x{self.travelled / max(direct, 1e-6):.2f})')
        print(f'min clearance     : {self.min_clear:.3f} m at t={self.min_clear_t:.1f} s near ({self.min_clear_xy[0]:.2f}, {self.min_clear_xy[1]:.2f})')
        print(f'localization error: max {self.loc_err_max:.3f} m, final {self.loc_err_last if self.loc_err_last is None else round(self.loc_err_last, 3)} m (AMCL vs ground truth)')
        print(f'PASS goal reached : {ok_goal}')
        print(f'PASS clearance>=5cm: {ok_clear}')
        print('\n--- timeline (1 s of sim time per row) ---')
        print(' t(s)   x(m)   y(m) yaw(deg) | controller out: vx    vy    wz | filter out: vx    vy    wz | left(m)')
        for t, x, y, yaw, nav, out, rem in self.timeline:
            print(f'{t:5.1f} {x:6.2f} {y:6.2f} {yaw:8.1f} | {nav[0]:20.3f} {nav[1]:5.3f} {nav[2]:5.3f} | '
                  f'{out[0]:14.3f} {out[1]:5.3f} {out[2]:5.3f} | {"" if rem is None else f"{rem:6.2f}"}')
        return 0 if (ok_goal and ok_clear) else 1


def main():
    rclpy.init()
    node = NavGoto()
    code = 1
    try:
        code = node.run()
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
    sys.exit(code)


if __name__ == '__main__':
    main()