#!/usr/bin/env python3
"""Drive a fixed sequence of motions and compare wheel odometry (/odom)
against simulator ground truth (/ground_truth/odom).

Each segment: command a constant twist for `duration` sim-seconds, stop, let
the bot settle, then report the change in pose seen by each source.
Expected values are nominal (velocity * duration, in the world frame, valid
while yaw stays near 0). Run it on a freshly launched sim.
"""
import math

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry

# name, vx, vy, wz, duration [s]
SEGMENTS = [
    ('forward',     0.30,  0.00,  0.0, 10.0),
    ('backward',   -0.30,  0.00,  0.0, 10.0),
    ('strafe_left', 0.00,  0.20,  0.0, 10.0),
    ('strafe_right', 0.00, -0.20, 0.0, 10.0),
    ('diag_fl',     0.15,  0.15,  0.0, 10.0),
    ('diag_br',    -0.15, -0.15,  0.0, 10.0),
    ('rot_ccw',     0.00,  0.00,  0.5, 2.0 * math.pi / 0.5),
    ('rot_cw',      0.00,  0.00, -0.5, 2.0 * math.pi / 0.5),
]
SETTLE = 2.0   # s of zero command after each segment
RATE = 20.0    # Hz command rate


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class Tracker:
    """Pose with a continuously unwrapped yaw (so a 360 deg spin reads 2*pi)."""

    def __init__(self):
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self._prev = None
        self.ready = False

    def update(self, msg):
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y
        raw = yaw_of(msg.pose.pose.orientation)
        if self._prev is None:
            self.yaw = raw
        else:
            self.yaw += wrap(raw - self._prev)
        self._prev = raw
        self.ready = True

    def snap(self):
        return (self.x, self.y, self.yaw)


class MotionTest(Node):
    def __init__(self):
        super().__init__('motion_test')
        self.pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.odom = Tracker()
        self.truth = Tracker()
        self.create_subscription(Odometry, 'odom', self.odom.update, 50)
        self.create_subscription(Odometry, 'ground_truth/odom',
                                 self.truth.update, 50)
        self.idx = 0
        self.phase = 'wait'
        self.t0 = 0.0
        self.start_o = None
        self.start_t = None
        self.rows = []
        self.done = False
        self.create_timer(1.0 / RATE, self.tick)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def send(self, vx, vy, wz):
        m = Twist()
        m.linear.x, m.linear.y, m.angular.z = vx, vy, wz
        self.pub.publish(m)

    def begin_segment(self):
        self.start_o = self.odom.snap()
        self.start_t = self.truth.snap()
        self.t0 = self.now()
        self.phase = 'move'
        self.get_logger().info(f'running: {SEGMENTS[self.idx][0]}')

    def tick(self):
        if self.done:
            return
        if self.phase == 'wait':
            if self.odom.ready and self.truth.ready and self.now() > 1.0:
                self.begin_segment()
            return

        name, vx, vy, wz, dur = SEGMENTS[self.idx]
        elapsed = self.now() - self.t0

        if self.phase == 'move':
            self.send(vx, vy, wz)
            if elapsed >= dur:
                self.send(0.0, 0.0, 0.0)
                self.phase = 'settle'
                self.t0 = self.now()
        else:  # settle
            self.send(0.0, 0.0, 0.0)
            if elapsed >= SETTLE:
                end_o, end_t = self.odom.snap(), self.truth.snap()
                d_o = tuple(e - s for e, s in zip(end_o, self.start_o))
                d_t = tuple(e - s for e, s in zip(end_t, self.start_t))
                exp = (vx * dur, vy * dur, wz * dur)
                self.rows.append((name, exp, d_o, d_t))
                self.idx += 1
                if self.idx >= len(SEGMENTS):
                    self.report()
                    self.done = True
                else:
                    self.begin_segment()

    def report(self):
        def fmt(v):
            return f'({v[0]:+7.3f}, {v[1]:+7.3f}, {math.degrees(v[2]):+8.2f}deg)'
        print('\nDeltas per segment: (dx m, dy m, dyaw)')
        print('exp = nominal, odom = wheel odometry, truth = simulator, '
              'err = odom - truth\n')
        for name, exp, d_o, d_t in self.rows:
            err = tuple(o - t for o, t in zip(d_o, d_t))
            print(f'{name:13s}')
            print(f'   exp   {fmt(exp)}')
            print(f'   odom  {fmt(d_o)}')
            print(f'   truth {fmt(d_t)}')
            print(f'   err   {fmt(err)}\n')


def main():
    rclpy.init()
    node = MotionTest()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        node.send(0.0, 0.0, 0.0)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
