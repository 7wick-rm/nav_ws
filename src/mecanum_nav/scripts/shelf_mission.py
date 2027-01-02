#!/usr/bin/env python3
"""Visit shelves in the given order and parallel-park against each one.

    ros2 run mecanum_nav shelf_mission.py --ros-args -p use_sim_time:=true -p order:=shelf_b,shelf_a,shelf_c

Per shelf:
  1. Nav2 -> SURVEY pose: `approach_dist` from the shelf's rough position, on the side given by its
     `dock_normal_deg` hint (or the side the robot is on, if there is no hint).
  2. PERCEIVE: split the LiDAR returns near the shelf into flat faces, pick the face whose outward normal
     best matches the hint, and measure its true position and orientation (any shelf yaw).
  3. Nav2 -> PRE-DOCK pose computed from the MEASURED face (inflation still ON).
  4. Inflation OFF on both costmaps + dock mode in the safety filter (it ignores only this shelf face),
     then a LiDAR servo closes to `standoff` with the chosen robot side parallel to the face.
  5. Dwell, then back out in the clearest direction until outside the shelf's inscribed zone, and switch
     inflation ON again BEFORE the next Nav2 goal.
The face description in shelves.yaml only needs to be approximate (~0.3 m, ~40 deg): the servo uses what
the LiDAR measures.
"""
import math
import os
import sys
import time

import numpy as np
import yaml

import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point, Twist
from nav2_msgs.action import NavigateToPose
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float64MultiArray
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker

import dock_lib as dl


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def R2(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


class ShelfMission(Node):
    def __init__(self):
        super().__init__('shelf_mission')
        share = get_package_share_directory('mecanum_nav')
        self.declare_parameter('order', '')
        self.declare_parameter('shelves_file', os.path.join(share, 'config', 'shelves.yaml'))
        self.declare_parameter('side', 'left')                 # robot side that ends up next to the shelf
        self.declare_parameter('standoff', dl.CFG['standoff'])
        self.declare_parameter('dwell', 4.0)
        self.declare_parameter('inflation_override', True)
        self.declare_parameter('servo_timeout', 45.0)
        self.cfg = dict(dl.CFG)
        self.cfg['standoff'] = self.get_parameter('standoff').value

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.pub_cmd = self.create_publisher(Twist, 'cmd_vel_nav', 10)
        self.pub_dock = self.create_publisher(Float64MultiArray, 'dock_target', 10)
        self.pub_marker = self.create_publisher(Marker, 'dock_face', 10)
        self.infl = {
            '/local_costmap/local_costmap': self.create_client(SetParameters, '/local_costmap/local_costmap/set_parameters'),
            '/global_costmap/global_costmap': self.create_client(SetParameters, '/global_costmap/global_costmap/set_parameters')}
        self.scan = None
        self.create_subscription(LaserScan, 'scan', lambda m: setattr(self, 'scan', m), qos_profile_sensor_data)
        self.dock_seg = None                                    # odom-frame segment, refreshed while docked
        self.last_tf_error = ''

    # ------------------------------------------------------------------ helpers
    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.02)

    def spin_until(self, predicate, timeout_s):
        end = time.monotonic() + timeout_s
        while rclpy.ok() and not predicate():
            if time.monotonic() > end:
                return False
            rclpy.spin_once(self, timeout_sec=0.05)
        return predicate()

    def pose(self, target, source='base_footprint'):
        try:
            t = self.tf_buffer.lookup_transform(target, source, Time()).transform
        except TransformException as e:
            self.last_tf_error = str(e)
            return None
        return np.array([t.translation.x, t.translation.y]), yaw_of(t.rotation)

    def wait_pose(self, target, timeout_s):
        """Spin until the transform exists (the TF buffer only fills while the node spins)."""
        end = time.monotonic() + timeout_s
        p = self.pose(target)
        while p is None and rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            p = self.pose(target)
        return p

    def wait_for_localization(self, timeout_s=30.0):
        if self.wait_pose('map', timeout_s) is not None:
            return True
        # say WHICH link of map -> odom -> base_footprint is missing
        links = (('map', 'odom', 'AMCL publishes this; it needs a pose estimate and scans'),
                 ('odom', 'base_footprint', 'the EKF publishes this (is sim.launch.py running with ekf:=true?)'))
        print(f'FAIL: no map->base_footprint transform after {timeout_s:.0f} s. Link by link:')
        for a, b, who in links:
            ok = self.tf_buffer.can_transform(a, b, Time())
            print(f'   {a:5s} -> {b:15s}: {"ok" if ok else "MISSING  <- " + who}')
        print(f'   last TF error: {self.last_tf_error}')
        print('   Try: ros2 run tf2_ros tf2_echo map odom ; if AMCL is mislocalized or has no pose, set one with the')
        print('   RViz "2D Pose Estimate" tool (or ros2 run mecanum_nav teleport.py 0 0 0).')
        return False

    def send(self, v, wz=0.0):
        m = Twist()
        m.linear.x, m.linear.y, m.angular.z = float(v[0]), float(v[1]), float(wz)
        self.pub_cmd.publish(m)

    def publish_dock(self):
        if self.dock_seg is not None:
            m = Float64MultiArray()
            m.data = [float(x) for x in self.dock_seg] + [0.08]
            self.pub_dock.publish(m)

    def body_points(self):
        s = self.scan
        return None if s is None else dl.scan_to_body(s.ranges, s.angle_min, s.angle_increment, s.range_min, s.range_max)

    def set_inflation(self, enabled):
        """Switch the inflation layer of both costmaps on/off at runtime (Humble supports `enabled`)."""
        if not self.get_parameter('inflation_override').value:
            return True
        ok_all = True
        for name, cli in self.infl.items():
            if not cli.wait_for_service(timeout_sec=2.0):
                self.get_logger().warn(f'{name}: parameter service not available')
                ok_all = False
                continue
            req = SetParameters.Request()
            req.parameters = [Parameter(name='inflation_layer.enabled',
                                        value=ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=bool(enabled)))]
            fut = cli.call_async(req)
            self.spin_until(fut.done, 3.0)
            res = fut.result()
            if res is None or not res.results or not res.results[0].successful:
                self.get_logger().warn(f'{name}: could not set inflation_layer.enabled={enabled}')
                ok_all = False
        print(f'   inflation {"ON" if enabled else "OFF"} (local + global costmap){"" if ok_all else "  [some updates failed]"}')
        return ok_all

    def navigate(self, x, y, yaw, timeout=150.0):
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = 'map'
        goal.pose.pose.position.x, goal.pose.pose.position.y = float(x), float(y)
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        fut = self.nav.send_goal_async(goal)
        if not self.spin_until(fut.done, 10.0) or not fut.result().accepted:
            print('   navigation goal rejected')
            return False
        res = fut.result().get_result_async()
        t0 = time.monotonic()
        while rclpy.ok() and not res.done() and time.monotonic() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.1)
        if not res.done():
            fut.result().cancel_goal_async()
            self.spin_for(1.0)
            print('   navigation timed out')
            return False
        return res.result().status == 4

    def draw_face(self, p1, p2):
        m = Marker()
        m.header.frame_id, m.ns, m.id, m.type, m.action = 'map', 'dock_face', 0, Marker.LINE_STRIP, Marker.ADD
        m.scale.x = 0.04
        m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.1, 0.9, 1.0
        m.pose.orientation.w = 1.0
        m.points = [Point(x=float(p1[0]), y=float(p1[1]), z=0.1), Point(x=float(p2[0]), y=float(p2[1]), z=0.1)]
        self.pub_marker.publish(m)

    # ------------------------------------------------------------------ the stages
    def perceive(self, centre_map, hint_deg, radius):
        faces = []
        deadline = time.monotonic() + 6.0
        last_stamp = None
        while rclpy.ok() and time.monotonic() < deadline and len(faces) < 8:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.scan is None or self.scan.header.stamp == last_stamp:
                continue
            last_stamp = self.scan.header.stamp
            pm = self.pose('map')
            pts = self.body_points()
            if pm is None or pts is None:
                continue
            pos, yaw = pm
            centre_b = R2(-yaw) @ (np.array(centre_map) - pos)
            hint_b = None if hint_deg is None else np.array([math.cos(math.radians(hint_deg) - yaw), math.sin(math.radians(hint_deg) - yaw)])
            f = dl.find_shelf_face(pts, centre_b, radius, hint_b, self.cfg)
            if f is not None:
                faces.append((R2(yaw) @ f['n_b'], pos + R2(yaw) @ f['centre'], f['length'],
                              pos + R2(yaw) @ f['p1'], pos + R2(yaw) @ f['p2']))
        if len(faces) < 3:
            return None
        ang = float(np.median([math.atan2(f[0][1], f[0][0]) for f in faces]))
        return dict(n=np.array([math.cos(ang), math.sin(ang)]), c=np.median([f[1] for f in faces], axis=0),
                    length=float(np.median([f[2] for f in faces])), p1=np.median([f[3] for f in faces], axis=0),
                    p2=np.median([f[4] for f in faces], axis=0), hits=len(faces))

    def dock(self, side, n_map):
        side_b = np.array(dl.SIDE_DIR[side])
        servo = dl.DockServo(side, self.cfg)
        t0, t_ok, last = self.now_s(), None, None
        timeout = self.get_parameter('servo_timeout').value
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.now_s() - t0 > timeout:
                self.send((0, 0))
                return None
            po, pm, pts = self.pose('odom'), self.pose('map'), self.body_points()
            if po is None or pm is None or pts is None:
                continue
            n_exp_b = R2(-pm[1]) @ n_map
            res = servo.update(pts, (po[0][0], po[0][1], po[1]), expect_n=n_exp_b)
            if res is None:
                self.send((0, 0))
                if last is not None and self.now_s() - last > 2.0:
                    return None
                continue
            last = self.now_s()
            self.dock_seg = res['seg_w']
            self.publish_dock()
            if res['done']:
                t_ok = t_ok or self.now_s()
                self.send((0, 0))
                if self.now_s() - t_ok > 0.5:
                    e_d, e_l, e_y, lat_ok = res['errs']
                    return dict(gap=e_d + self.cfg['standoff'], yaw=math.degrees(e_y), lat=e_l, lat_ok=lat_ok, time=self.now_s() - t0)
            else:
                t_ok = None
                self.send(res['cmd'][:2], res['cmd'][2])

    def undock(self, side, n_map):
        side_b = np.array(dl.SIDE_DIR[side])
        pts = self.body_points()
        d_b = dl.choose_undock_direction(pts, side_b) if pts is not None else -side_b
        t0 = self.now_s()
        while rclpy.ok() and self.now_s() - t0 < 14.0:
            rclpy.spin_once(self, timeout_sec=0.05)
            self.publish_dock()
            pm, pts = self.pose('map'), self.body_points()
            if pm is not None and pts is not None:
                face = dl.extract_face(pts, side_b, self.cfg, expect_n=R2(-pm[1]) @ n_map)
                if face is not None and face['D'] >= self.cfg['half_extent'] + 0.55:
                    self.send((0, 0))
                    return True
            self.send(d_b * 0.10)
        self.send((0, 0))
        return False

    # ------------------------------------------------------------------ one shelf
    def visit(self, name, shelf, defaults, side):
        out = dict(shelf=name, ok=False)
        centre = np.array([shelf['x'], shelf['y']])
        hint = shelf.get('dock_normal_deg')
        approach = shelf.get('approach_dist', defaults.get('approach_dist', 1.5))
        radius = shelf.get('search_radius', defaults.get('search_radius', 1.0))
        print(f'\n--- {name}: rough position ({centre[0]:.2f}, {centre[1]:.2f}), side hint {hint} ---')
        self.set_inflation(True)
        for attempt in range(2):
            pm = self.wait_pose('map', 10.0)
            if pm is None:
                print(f'   no map->base TF after 10 s ({self.last_tf_error})')
                return out
            n_h = np.array([math.cos(math.radians(hint)), math.sin(math.radians(hint))]) if hint is not None else \
                (pm[0] - centre) / max(1e-6, float(np.hypot(*(pm[0] - centre))))
            s_xy = centre + n_h * approach
            s_yaw = dl.wrap(math.atan2(-n_h[1], -n_h[0]) - math.atan2(dl.SIDE_DIR[side][1], dl.SIDE_DIR[side][0]))
            print(f'   survey pose ({s_xy[0]:.2f}, {s_xy[1]:.2f}, {math.degrees(s_yaw):.0f} deg)')
            if not self.navigate(*s_xy, s_yaw):
                print('   could not reach the survey pose')
                continue
            meas = self.perceive(centre, hint, radius)
            if meas is None:
                print('   no flat shelf face found near the expected position')
                hint = None if hint is not None else hint
                continue
            n, c = meas['n'], meas['c']
            print(f'   measured face: normal {math.degrees(math.atan2(n[1], n[0])):.1f} deg, length {meas["length"]:.2f} m, '
                  f'centre ({c[0]:.2f}, {c[1]:.2f}) ({meas["hits"]} scans)')
            self.draw_face(meas['p1'], meas['p2'])
            pre, final = dl.dock_poses(c, n, side, self.cfg, self.cfg['predock_extra'])
            print(f'   pre-dock pose ({pre[0]:.2f}, {pre[1]:.2f}, {math.degrees(pre[2]):.0f} deg) -> parked pose ({final[0]:.2f}, {final[1]:.2f})')
            if not self.navigate(*pre):
                print('   could not reach the pre-dock pose')
                continue
            self.set_inflation(False)                            # get as close as the sensors allow
            res = self.dock(side, n)
            if res is None:
                print('   docking failed (face lost or timeout); backing out')
                self.undock(side, n)
                self.dock_seg = None
                self.set_inflation(True)
                continue
            lat = f'{res["lat"] * 1000:+.0f} mm' if res['lat_ok'] else 'not controlled (face ends not visible)'
            print(f'   PARKED in {res["time"]:.1f} s | gap to the shelf {res["gap"] * 1000:.0f} mm | yaw error {res["yaw"]:+.2f} deg | lateral {lat}')
            out.update(ok=True, gap_mm=res['gap'] * 1000, yaw_deg=res['yaw'], time=res['time'])
            t_end = self.now_s() + self.get_parameter('dwell').value
            while rclpy.ok() and self.now_s() < t_end:                 # (the arm will do its work here)
                rclpy.spin_once(self, timeout_sec=0.05)
                self.publish_dock()
                self.send((0, 0))
            print('   backing out' + ('' if self.undock(side, n) else ' (undock timeout)'))
            self.dock_seg = None
            self.set_inflation(True)                              # restrictions back ON before moving on
            return out
        return out

    def run(self):
        order = [s.strip() for s in self.get_parameter('order').value.split(',') if s.strip()]
        if not order:
            print('FAIL: pass the visiting order, e.g. -p order:=shelf_b,shelf_a')
            return 1
        side = self.get_parameter('side').value
        if side not in dl.SIDE_DIR:
            print(f'FAIL: side must be one of {list(dl.SIDE_DIR)}')
            return 1
        with open(self.get_parameter('shelves_file').value) as f:
            data = yaml.safe_load(f)
        shelves, defaults = data['shelves'], data.get('defaults', {})
        unknown = [s for s in order if s not in shelves]
        if unknown:
            print(f'FAIL: unknown shelf id(s) {unknown}; known: {list(shelves)}')
            return 1
        if not self.nav.wait_for_server(timeout_sec=20.0):
            print('FAIL: navigate_to_pose not available (is navigation.launch.py up and active?)')
            return 1
        if not self.spin_until(lambda: self.scan is not None, 10.0):
            print('FAIL: no /scan')
            return 1
        print('waiting for localization (map -> odom -> base_footprint) ...')
        if not self.wait_for_localization():
            return 1
        results = [self.visit(n, shelves[n], defaults, side) for n in order]
        print('\n=== mission summary ===')
        for r in results:
            if r['ok']:
                print(f'  {r["shelf"]:10s} parked: gap {r["gap_mm"]:.0f} mm, yaw error {r["yaw_deg"]:+.2f} deg, {r["time"]:.1f} s servo')
            else:
                print(f'  {r["shelf"]:10s} FAILED')
        return 0 if all(r['ok'] for r in results) else 1


def main():
    rclpy.init()
    node = ShelfMission()
    code = 1
    try:
        code = node.run()
    except KeyboardInterrupt:
        node.send((0, 0))
    node.send((0, 0))
    node.destroy_node()
    rclpy.try_shutdown()
    sys.exit(code)


if __name__ == '__main__':
    main()