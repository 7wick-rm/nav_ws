#!/usr/bin/env python3
"""Sweeps a velocity-controlled Gazebo model back and forth along one axis.

Gazebo's VelocityControl system keeps applying the LAST velocity it received,
so this node publishes continuously. The motion is a triangle wave in sim time:
`direction` (+1/-1) for half a cycle, then the opposite way, starting at one
end of the +-half_range sweep (place the model there in the world file).
Time only advances while `enabled` is true, so pausing keeps the phase:
    ros2 param set /dynamic_obstacle enabled false
    ros2 param set /dynamic_obstacle enabled true
"""
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


class DynamicObstacle(Node):
    def __init__(self):
        super().__init__('dynamic_obstacle')
        self.declare_parameter('model', 'dyn_box')
        self.declare_parameter('along_x', False)       # False: sweep along y, True: along x
        self.declare_parameter('direction', 1.0)       # +1: start toward +axis, -1: toward -axis
        self.declare_parameter('speed', 0.4)           # m/s
        self.declare_parameter('half_range', 3.0)      # m, sweep is +-half_range
        self.declare_parameter('start_delay', 3.0)     # s of active sim time before moving
        self.declare_parameter('enabled', True)
        model = self.get_parameter('model').value
        self.pub = self.create_publisher(Twist, f'/model/{model}/cmd_vel', 10)
        self.active_time = 0.0
        self.last = None
        self.create_timer(0.05, self.tick)

    def tick(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        dt = 0.0 if self.last is None else max(0.0, now - self.last)
        self.last = now

        speed = self.get_parameter('speed').value
        half = self.get_parameter('half_range').value
        delay = self.get_parameter('start_delay').value
        sign = 1.0 if self.get_parameter('direction').value >= 0 else -1.0
        along_x = self.get_parameter('along_x').value

        v = 0.0
        if self.get_parameter('enabled').value:
            self.active_time += dt
            t = self.active_time - delay
            if t > 0.0:
                cycle = 4.0 * half / speed             # one end -> other end -> back
                v = sign * speed if (t % cycle) < cycle / 2.0 else -sign * speed
        cmd = Twist()
        if along_x:
            cmd.linear.x = v
        else:
            cmd.linear.y = v
        self.pub.publish(cmd)


def main():
    rclpy.init()
    node = DynamicObstacle()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()