#!/usr/bin/env python3
"""Parallel-park the holonomic base against a box / shelf face.

Stage 1 (optional): Nav2 drives the robot to a PRE-DOCK pose in front of the face.
Stage 2: a LiDAR servo fits a line to the face and nulls three errors at once
(the base is holonomic, so it can):
    distance   robot side -> face = `standoff`
    yaw        the chosen robot side ends up PARALLEL to the face
    lateral    robot centred on the face (or `along` metres off-centre)

The face is described in the map frame: a point on it (face_x, face_y) and its
OUTWARD normal angle (face_normal_deg: the direction pointing from the box into
the free space where the robot parks). `side` is the robot face that ends up
next to the box: left | right | front | back.

    ros2 run mecanum_nav parallel_park.py --ros-args -p use_sim_time:=true \
        -p face_x:=4.6 -p face_y:=2.7 -p face_normal_deg:=-90.0 -p side:=left

The servo commands go to /cmd_vel_nav, i.e. through the safety filter.
Conventions: body frame x forward, y left; n = unit vector from the face toward
the robot; tangent t = n rotated +90 deg.
"""
import math
import sys
import time

import numpy as np

try:  # ROS is optional so the maths can be unit-tested offline
    import rclpy
    from geometry_msgs.msg import PoseStamped, Twist
    from nav2_msgs.action import NavigateToPose
    from rclpy.action import ActionClient
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import LaserScan
    from tf2_ros import Buffer, TransformException, TransformListener
except ImportError:  # pragma: no cover
    Node = object

SIDE_DIR = {'front': (1.0, 0.0), 'left': (0.0, 1.0), 'back': (-1.0, 0.0), 'right': (0.0, -1.0)}

CFG = dict(
    half_extent=0.20,        # robot centre -> any side (0.40 m square footprint)
    standoff=0.25,           # gap between the robot side and the face when parked
    along=0.0,               # offset from the face centre along the face (m)
    fov_deg=55.0,            # sector half-angle around the docking side
    max_range=1.6,           # only points this close to the robot centre are used
    gap=0.12,                # cluster split distance (m)
    min_points=8,
    max_rms=0.02,            # a face must be flat: line-fit residual (m)
    trunc_margin_deg=3.0,    # face ends this close to the sector edge = truncated view
    k_dist=0.5, k_lat=0.6, k_yaw=1.0,
    v_max=0.12, wz_max=0.30,
    tol_dist=0.010, tol_lat=0.020, tol_yaw=0.025,
    face_width=0.0,          # known face width (m); lets a half-visible face still be centred (0 = unknown)
)


def rot90(v):
    return np.array([-v[1], v[0]])


def scan_to_body(ranges, angle_min, angle_inc, rmin, rmax, lidar_xy=(0.10, 0.0)):
    """LaserScan -> (N, 2) points in the robot body frame (lidar looks forward, offset lidar_xy)."""
    r = np.asarray(ranges, dtype=float)
    a = angle_min + np.arange(len(r)) * angle_inc
    ok = np.isfinite(r) & (r >= rmin) & (r <= rmax)
    return np.stack([r[ok] * np.cos(a[ok]) + lidar_xy[0], r[ok] * np.sin(a[ok]) + lidar_xy[1]], axis=1)


def extract_face(pts_b, side_b, cfg):
    """Fit a line to the box face seen on the docking side.

    Returns None, or dict(D, n_b, t_b, u_min, u_max, truncated, rms, n_pts):
      D     distance robot centre -> face line (m)
      n_b   unit normal pointing from the face toward the robot (body frame)
      t_b   unit tangent, n_b rotated +90 deg
      u_*   extent of the face along t_b, measured from the robot's own projection
    """
    side_b = np.asarray(side_b, dtype=float)
    if len(pts_b) == 0:
        return None
    ang = np.arctan2(side_b[0] * pts_b[:, 1] - side_b[1] * pts_b[:, 0],
                     side_b @ pts_b.T)                       # signed angle from the side direction
    dist = np.hypot(pts_b[:, 0], pts_b[:, 1])
    sel = (np.abs(ang) <= math.radians(cfg['fov_deg'])) & (dist <= cfg['max_range'])
    P, A = pts_b[sel], ang[sel]
    if len(P) < cfg['min_points']:
        return None
    order = np.argsort(A)
    P, A = P[order], A[order]
    breaks = np.nonzero(np.hypot(*(P[1:] - P[:-1]).T) > cfg['gap'])[0] + 1
    best = None
    for idx in np.split(np.arange(len(P)), breaks):
        if len(idx) >= cfg['min_points'] and (best is None or len(idx) > len(best)):
            best = idx
    if best is None:
        return None
    Q, QA = P[best], A[best]
    c = Q.mean(axis=0)
    _, _, vt = np.linalg.svd(Q - c, full_matrices=False)
    t = vt[0]
    n = rot90(t)
    if n @ (-c) < 0:                                         # make n point toward the robot
        n = -n
    t = rot90(n)
    resid = (Q - c) @ n
    rms = float(np.sqrt(np.mean(resid ** 2)))
    if rms > cfg['max_rms']:
        return None                                          # not a flat face (corner, cylinder, clutter)
    u = Q @ t
    edge = math.radians(cfg['fov_deg'] - cfg['trunc_margin_deg'])
    min_vis = bool(abs(QA[int(np.argmin(u))]) < edge)        # is each END of the face really seen,
    max_vis = bool(abs(QA[int(np.argmax(u))]) < edge)        # or cut off by the edge of the sector?
    return dict(D=float(-(c @ n)), n_b=n, t_b=t, u_min=float(u.min()), u_max=float(u.max()),
                min_vis=min_vis, max_vis=max_vis, truncated=not (min_vis and max_vis), rms=rms, n_pts=len(Q))


def servo_command(face, side_b, cfg):
    """Body-frame command (vx, vy, wz) and the three errors (e_dist, e_lat, e_yaw)."""
    side_b = np.asarray(side_b, dtype=float)
    n_ideal = -side_b                                        # the robot side points at the face
    n_b = face['n_b']
    e_yaw = math.atan2(n_ideal[0] * n_b[1] - n_ideal[1] * n_b[0], n_ideal @ n_b)
    e_dist = face['D'] - (cfg['half_extent'] + cfg['standoff'])
    w = cfg['face_width']
    if face['min_vis'] and face['max_vis']:
        centre, lateral_ok = 0.5 * (face['u_min'] + face['u_max']), True
    elif w > 0 and face['max_vis']:
        centre, lateral_ok = face['u_max'] - 0.5 * w, True     # one end seen + known width
    elif w > 0 and face['min_vis']:
        centre, lateral_ok = face['u_min'] + 0.5 * w, True
    else:
        centre, lateral_ok = 0.0, False
    e_lat = centre + cfg['along'] if lateral_ok else 0.0

    scale = min(1.0, max(0.2, 1.0 - abs(e_yaw) / 0.35))      # rotate first, translate when roughly square
    v = side_b * (cfg['k_dist'] * e_dist) + face['t_b'] * (cfg['k_lat'] * e_lat)
    v = v * scale
    sp = float(np.hypot(*v))
    if sp > cfg['v_max']:
        v = v * cfg['v_max'] / sp
    wz = float(np.clip(cfg['k_yaw'] * e_yaw, -cfg['wz_max'], cfg['wz_max']))
    return (float(v[0]), float(v[1]), wz), (e_dist, e_lat, e_yaw, lateral_ok)


def converged(errs, cfg):
    e_d, e_l, e_y, lat_ok = errs
    return abs(e_d) < cfg['tol_dist'] and abs(e_y) < cfg['tol_yaw'] and (abs(e_l) < cfg['tol_lat'] or not lat_ok)


def predock_pose(face_xy, normal_deg, side, cfg, extra):
    """Map-frame (x, y, yaw) of the pre-dock pose and of the final parked pose."""
    a = math.radians(normal_deg)
    n = np.array([math.cos(a), math.sin(a)])
    t = rot90(n)
    s = np.array(SIDE_DIR[side])
    yaw = math.atan2(-n[1], -n[0]) - math.atan2(s[1], s[0])
    yaw = math.atan2(math.sin(yaw), math.cos(yaw))
    base = np.array(face_xy) + t * cfg['along']
    final = base + n * (cfg['half_extent'] + cfg['standoff'])
    pre = final + n * extra
    return (float(pre[0]), float(pre[1]), yaw), (float(final[0]), float(final[1]), yaw)


# --------------------------------------------------------------------------
# ROS node
# --------------------------------------------------------------------------
def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class ParallelPark(Node):
    def __init__(self):
        super().__init__('parallel_park')
        self.declare_parameter('face_x', 0.0)
        self.declare_parameter('face_y', 0.0)
        self.declare_parameter('face_normal_deg', 0.0)
        self.declare_parameter('side', 'left')              # left | right | front | back
        self.declare_parameter('standoff', CFG['standoff'])
        self.declare_parameter('along', CFG['along'])
        self.declare_parameter('face_width', 0.0)           # metres; 0 = unknown
        self.declare_parameter('predock_extra', 0.45)       # extra distance of the pre-dock pose
        self.declare_parameter('skip_nav', False)           # True: servo from where the robot is now
        self.declare_parameter('timeout', 40.0)             # servo timeout, sim seconds
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('base_frame', 'base_footprint')
        self.cfg = dict(CFG)
        self.cfg['standoff'] = self.get_parameter('standoff').value
        self.cfg['along'] = self.get_parameter('along').value
        self.cfg['face_width'] = self.get_parameter('face_width').value

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.pub = self.create_publisher(Twist, 'cmd_vel_nav', 10)
        self.create_subscription(LaserScan, 'scan', self.on_scan, qos_profile_sensor_data)
        self.scan = None

    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_scan(self, msg):
        self.scan = msg

    def spin_wall(self, predicate, timeout_s):
        end = time.monotonic() + timeout_s
        while rclpy.ok() and not predicate():
            if time.monotonic() > end:
                return False
            rclpy.spin_once(self, timeout_sec=0.05)
        return predicate()

    def send(self, v, wz):
        m = Twist()
        m.linear.x, m.linear.y, m.angular.z = float(v[0]), float(v[1]), float(wz)
        self.pub.publish(m)

    def run(self):
        side = self.get_parameter('side').value
        if side not in SIDE_DIR:
            print(f"FAIL: side must be one of {list(SIDE_DIR)}")
            return 1
        side_b = np.array(SIDE_DIR[side])
        face_xy = (self.get_parameter('face_x').value, self.get_parameter('face_y').value)
        normal_deg = self.get_parameter('face_normal_deg').value
        pre, final = predock_pose(face_xy, normal_deg, side, self.cfg, self.get_parameter('predock_extra').value)
        print(f'target face ({face_xy[0]:.2f}, {face_xy[1]:.2f}) normal {normal_deg:.0f} deg, '
              f'robot side "{side}" parallel to it')
        print(f'pre-dock pose ({pre[0]:.2f}, {pre[1]:.2f}, {math.degrees(pre[2]):.0f} deg) -> '
              f'parked pose ({final[0]:.2f}, {final[1]:.2f}, {math.degrees(final[2]):.0f} deg)')

        if not self.get_parameter('skip_nav').value:
            if not self.nav.wait_for_server(timeout_sec=10.0):
                print('FAIL: navigate_to_pose not available (is the Nav2 stack running?). '
                      'Use -p skip_nav:=true to servo from the current pose.')
                return 1
            goal = NavigateToPose.Goal()
            goal.pose.header.frame_id = self.get_parameter('map_frame').value
            goal.pose.pose.position.x, goal.pose.pose.position.y = pre[0], pre[1]
            goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(pre[2] / 2), math.cos(pre[2] / 2)
            fut = self.nav.send_goal_async(goal)
            if not self.spin_wall(fut.done, 10.0) or not fut.result().accepted:
                print('FAIL: pre-dock goal rejected')
                return 1
            res = fut.result().get_result_async()
            t0 = time.monotonic()
            while rclpy.ok() and not res.done() and time.monotonic() - t0 < 180.0:
                rclpy.spin_once(self, timeout_sec=0.1)
            if not res.done() or res.result().status != 4:      # 4 = SUCCEEDED
                print('FAIL: could not reach the pre-dock pose')
                return 1
            print('reached the pre-dock pose; starting the LiDAR servo')

        if not self.spin_wall(lambda: self.scan is not None, 10.0):
            print('FAIL: no /scan')
            return 1
        t_start, t_ok, lost_since = self.now_s(), None, None
        timeout = self.get_parameter('timeout').value
        errs = None
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            now = self.now_s()
            if now - t_start > timeout:
                self.send((0, 0), 0)
                print('FAIL: servo timeout')
                return 1
            s = self.scan
            pts = scan_to_body(s.ranges, s.angle_min, s.angle_increment, s.range_min, s.range_max)
            face = extract_face(pts, side_b, self.cfg)
            if face is None:
                self.send((0, 0), 0)
                lost_since = lost_since or now
                if now - lost_since > 2.0:
                    print('FAIL: no flat face found on the docking side')
                    return 1
                continue
            lost_since = None
            (vx, vy, wz), errs = servo_command(face, side_b, self.cfg)
            if converged(errs, self.cfg):
                t_ok = t_ok or now
                self.send((0, 0), 0)
                if now - t_ok > 0.5:
                    break
            else:
                t_ok = None
                self.send((vx, vy), wz)
        self.send((0, 0), 0)
        e_d, e_l, e_y, lat_ok = errs
        print(f'PARKED in {self.now_s() - t_start:.1f} s | side gap {e_d + self.cfg["standoff"]:.3f} m '
              f'(target {self.cfg["standoff"]:.3f}) | yaw error {math.degrees(e_y):+.2f} deg | '
              f'lateral error {e_l:+.3f} m{"" if lat_ok else " (face ends not visible: pass face_width to control lateral)"}')
        return 0


def main():
    rclpy.init()
    node = ParallelPark()
    code = 1
    try:
        code = node.run()
    except KeyboardInterrupt:
        node.send((0, 0), 0)
    node.destroy_node()
    rclpy.try_shutdown()
    sys.exit(code)


if __name__ == '__main__':
    main()