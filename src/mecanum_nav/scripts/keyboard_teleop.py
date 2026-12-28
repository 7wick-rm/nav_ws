#!/usr/bin/env python3
"""Hold-to-move keyboard teleop for a holonomic (mecanum) base.

A terminal only reports key-DOWN events, so "released" is inferred from the
absence of auto-repeat events:
  * first press      -> keeps moving for `first_timeout` (covers the OS
                        auto-repeat initial delay, typically 0.5 s)
  * repeats arriving -> keeps moving while events keep coming; stops
                        `hold_timeout` after the last one
Publishes on /cmd_vel only while a key is active, plus one zero Twist when it
stops, so it does not fight other /cmd_vel publishers (e.g. Nav2) when idle.

Keys (no shift needed):
    u  i  o        fwd-left   forward   fwd-right
    j  k  l        left       STOP      right        (j/l strafe)
    m  ,  .        back-left  backward  back-right
    a / d          rotate left (ccw) / right (cw)
    space or k     stop now
    q / z          increase / decrease both speeds by 10 %
    Ctrl-C         quit
"""
import os
import select
import sys
import termios
import time
import tty

import rclpy
from geometry_msgs.msg import Twist

R = 0.70710678  # unit-speed diagonals

# key: (vx, vy, wz) direction; +y = strafe left, +wz = counter-clockwise
MOVES = {
    'i': (1.0, 0.0, 0.0),
    ',': (-1.0, 0.0, 0.0),
    'j': (0.0, 1.0, 0.0),
    'l': (0.0, -1.0, 0.0),
    'u': (R, R, 0.0),
    'o': (R, -R, 0.0),
    'm': (-R, R, 0.0),
    '.': (-R, -R, 0.0),
    'a': (0.0, 0.0, 1.0),
    'd': (0.0, 0.0, -1.0),
}
PUBLISH_PERIOD = 0.05   # 20 Hz while active
REPEAT_GAP = 0.15       # events closer than this = OS auto-repeat


class Teleop:
    def __init__(self, node):
        node.declare_parameter('speed', 0.25)           # m/s
        node.declare_parameter('turn', 0.5)             # rad/s
        node.declare_parameter('first_timeout', 0.65)   # s
        node.declare_parameter('hold_timeout', 0.12)    # s
        self.speed = node.get_parameter('speed').value
        self.turn = node.get_parameter('turn').value
        self.first_timeout = node.get_parameter('first_timeout').value
        self.hold_timeout = node.get_parameter('hold_timeout').value
        self.pub = node.create_publisher(Twist, 'cmd_vel', 10)
        self.key = None
        self.last_event = 0.0
        self.last_pub = 0.0
        self.repeating = False

    def send(self, direction):
        m = Twist()
        m.linear.x = direction[0] * self.speed
        m.linear.y = direction[1] * self.speed
        m.angular.z = direction[2] * self.turn
        self.pub.publish(m)

    def stop(self):
        was_active = self.key is not None
        self.key = None
        self.repeating = False
        if was_active:
            self.send((0.0, 0.0, 0.0))

    def on_key(self, ch, now):
        if ch in ('k', ' '):
            self.stop()
        elif ch == 'q':
            self.speed *= 1.1
            self.turn *= 1.1
            self.report()
        elif ch == 'z':
            self.speed *= 0.9
            self.turn *= 0.9
            self.report()
        elif ch in MOVES:
            self.repeating = (ch == self.key and
                              now - self.last_event < REPEAT_GAP)
            self.key = ch
            self.last_event = now
            self.send(MOVES[ch])
            self.last_pub = now

    def tick(self, now):
        if self.key is None:
            return
        timeout = self.hold_timeout if self.repeating else self.first_timeout
        if now - self.last_event > timeout:
            self.stop()
        elif now - self.last_pub >= PUBLISH_PERIOD:
            self.send(MOVES[self.key])
            self.last_pub = now

    def report(self):
        print(f'\rspeed {self.speed:.2f} m/s   turn {self.turn:.2f} rad/s   ',
              flush=True)


def main():
    if not sys.stdin.isatty():
        print('keyboard_teleop needs an interactive terminal (stdin is not a TTY).')
        return
    rclpy.init()
    node = rclpy.create_node('keyboard_teleop')
    teleop = Teleop(node)
    print(__doc__)
    teleop.report()

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    tty.setcbreak(fd)  # keeps Ctrl-C working, no echo, no line buffering
    try:
        while rclpy.ok():
            ready, _, _ = select.select([fd], [], [], 0.02)
            now = time.monotonic()
            if ready:
                for ch in os.read(fd, 64).decode(errors='ignore'):
                    teleop.on_key(ch, now)
            teleop.tick(now)
    except KeyboardInterrupt:
        pass
    finally:
        teleop.stop()
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
