#!/usr/bin/env python3
"""Velocity-aware safety filter for a holonomic (mecanum) base.

Sits between the navigation controller and the drive:

    controller -> /cmd_vel_nav -> [this node] -> /cmd_vel

Every cycle it
  1. clusters the LiDAR scan and tracks the clusters in the odom frame, so each
     obstacle gets a velocity estimate. Large clusters are forced static; a cluster
     with an OCCLUSION edge (a wall fragment seen between two obstacles, whose window
     slides along the wall as the robot moves) only has its perpendicular motion
     trusted; a track must stay fast for 3 scans and have 5+ points to count as moving;
  2. predicts every obstacle point forward over a horizon with that velocity and
     predicts the robot (acceleration-limited, real square footprint, current
     yaw) for each candidate velocity;
  3. passes the controller's command through UNCHANGED if it stays clear, else
     picks the safe velocity closest to it from a grid reaching `v_evasive`
     (faster than the controller's nominal limit, so it can outrun obstacles
     moving at up to ~0.5 m/s). If nothing is safe it picks the candidate that
     delays the first violation longest;
  4. evades even when no command is arriving (idle robot, obstacle coming), and
     sends a zero if the controller goes silent while the robot is moving.

Dock mode: the mission can publish /dock_target = [x1, y1, x2, y2, radius] (odom frame, refreshed
at >= 2 Hz). Obstacle points within `radius` of that segment (the shelf face being docked to) are
ignored, so the robot can close to a few centimetres; everything else, including every moving
obstacle, stays protected. If the target is not refreshed for `dock_timeout` s it is forgotten.

Clearance = distance between the robot's square footprint and any obstacle
point, minus a margin (static_margin + margin_per_speed * obstacle speed).
"""
import math
from collections import deque

import numpy as np

try:  # ROS imports are optional so the core logic can be unit-tested offline
    import rclpy
    from geometry_msgs.msg import Point, Twist
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import LaserScan
    from tf2_ros import Buffer, TransformException, TransformListener
    from std_msgs.msg import Float64MultiArray
    from visualization_msgs.msg import Marker, MarkerArray
except ImportError:  # pragma: no cover
    Node = object

DEFAULTS = dict(
    footprint_half_x=0.20, footprint_half_y=0.20,
    static_margin=0.06, margin_per_speed=0.30,
    horizon=2.5, step=0.1, accel=1.5,
    v_evasive=0.6, grid_step=0.15,
    consider_radius=3.5, max_points=120,
    cmd_timeout=0.25, scan_timeout=0.5,
    cluster_gap=0.15, gap_per_beam=2.0, min_cluster_points=3, max_beam_skip=3,
    gate=0.6, track_window=0.6, min_track_span=0.3, speed_deadband=0.15,
    static_extent=1.2, max_speed=1.5, max_miss=5,
    w_speed=1.0, w_hyst=0.3, w_clear=1.0, clearance_pref=0.15, resume_after=1.0,
    dyn_streak=3, min_dyn_points=5, occl_look=4, occl_margin=0.15, show_static=False, dock_timeout=1.0,
)


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


# --------------------------------------------------------------------------
# obstacle tracking
# --------------------------------------------------------------------------
class Track:
    def __init__(self, tid, c, pts, extent, t):
        self.id = tid
        self.c = c
        self.pts = pts
        self.extent = extent
        self.t = t
        self.hist = deque([(t, c)])
        self.v = np.zeros(2)
        self.span = 0.0
        self.miss = 0
        self.streak = 0
        self.npts = len(pts)

    def push(self, c, pts, extent, t, cfg, occl=False):
        self.c, self.pts, self.extent, self.t, self.miss = c, pts, extent, t, 0
        self.npts = len(pts)
        self.hist.append((t, c))
        while self.hist and t - self.hist[0][0] > cfg['track_window']:
            self.hist.popleft()
        self.span = self.hist[-1][0] - self.hist[0][0]
        if self.span >= cfg['min_track_span']:
            meas = (c - self.hist[0][1]) / self.span
            if occl:
                # An end of this cluster is an OCCLUSION edge (the next beam hits something
                # nearer), e.g. a wall fragment seen between two obstacles. Its centroid slides
                # along the wall as the robot moves (aperture problem), so trust only the motion
                # perpendicular to the visible face.
                ch = pts[-1] - pts[0]
                nn = float(np.hypot(*ch))
                if nn > 0.05:
                    nrm = np.array([-ch[1], ch[0]]) / nn
                    meas = float(meas @ nrm) * nrm
                else:
                    meas = np.zeros(2)
            if np.linalg.norm(meas) <= cfg['max_speed']:
                self.v = 0.5 * self.v + 0.5 * meas
        self.streak = self.streak + 1 if np.linalg.norm(self.v) >= cfg['speed_deadband'] else 0

    def v_eff(self, cfg):
        if self.extent > cfg['static_extent'] or self.span < cfg['min_track_span']:
            return np.zeros(2)
        if np.linalg.norm(self.v) < cfg['speed_deadband']:
            return np.zeros(2)
        if self.streak < cfg['dyn_streak'] or self.npts < cfg['min_dyn_points']:
            return np.zeros(2)
        return self.v


class ObstacleTracker:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tracks = []
        self.next_id = 0
        self.scan_t = -1e9

    def update(self, ranges, angle_min, angle_inc, rmin, rmax, pose, t):
        cfg = self.cfg
        n = len(ranges)
        ang = angle_min + np.arange(n) * angle_inc
        valid = np.isfinite(ranges) & (ranges >= rmin) & (ranges <= rmax)
        r_ok = np.where(valid, ranges, 0.0)        # no-return beams (inf) are masked out below
        lx, ly = r_ok * np.cos(ang), r_ok * np.sin(ang)
        x0, y0, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        wx = x0 + c * lx - s * ly
        wy = y0 + s * lx + c * ly

        clusters, cur, prev_i = [], [], None
        for i in np.nonzero(valid)[0]:
            if prev_i is not None:
                gap = math.hypot(wx[i] - wx[prev_i], wy[i] - wy[prev_i])
                thr = cfg['cluster_gap'] + cfg['gap_per_beam'] * ranges[i] * angle_inc
                if (i - prev_i) > cfg['max_beam_skip'] or gap > thr:
                    clusters.append(cur)
                    cur = []
            cur.append(i)
            prev_i = i
        if cur:
            clusters.append(cur)

        cl = []
        for idxs in clusters:
            if len(idxs) < cfg['min_cluster_points']:
                continue
            pts = np.stack([wx[idxs], wy[idxs]], axis=1)
            occl = False
            for i_end, stp in ((idxs[0], -1), (idxs[-1], 1)):
                for k in range(1, cfg['occl_look'] + 1):
                    j = i_end + stp * k
                    if j < 0 or j >= n:
                        break
                    if valid[j]:
                        if ranges[j] < ranges[i_end] - cfg['occl_margin']:
                            occl = True        # next beam hits something NEARER: an occluder
                        break
            extent = float(np.hypot(*(pts.max(0) - pts.min(0))))
            cl.append((pts.mean(0), pts, extent, occl))

        pairs = []
        for ti, tr in enumerate(self.tracks):
            pred = tr.c + tr.v_eff(cfg) * (t - tr.t)
            for ci, (cc, _, _, _) in enumerate(cl):
                d = float(np.hypot(*(cc - pred)))
                if d < cfg['gate']:
                    pairs.append((d, ti, ci))
        pairs.sort()
        t_used, c_used = set(), set()
        for d, ti, ci in pairs:
            if ti in t_used or ci in c_used:
                continue
            cc, pts, ext, oc = cl[ci]
            self.tracks[ti].push(cc, pts, ext, t, cfg, oc)
            t_used.add(ti)
            c_used.add(ci)
        for ti, tr in enumerate(self.tracks):
            if ti not in t_used:
                tr.miss += 1
        self.tracks = [tr for tr in self.tracks if tr.miss <= cfg['max_miss']]
        for ci, (cc, pts, ext, oc) in enumerate(cl):
            if ci not in c_used:
                self.tracks.append(Track(self.next_id, cc, pts, ext, t))
                self.next_id += 1
        self.scan_t = t

    def obstacle_points(self, now, robot_xy):
        """(P0, V, M): points shifted to `now`, their velocities and margins."""
        cfg = self.cfg
        dt = max(0.0, now - self.scan_t)
        Ps, Vs, Ms = [], [], []
        for tr in self.tracks:
            if tr.miss:
                continue
            v = tr.v_eff(cfg)
            P = tr.pts + v * dt
            near = np.hypot(P[:, 0] - robot_xy[0], P[:, 1] - robot_xy[1]) <= cfg['consider_radius']
            P = P[near]
            if len(P) == 0:
                continue
            Ps.append(P)
            Vs.append(np.tile(v, (len(P), 1)))
            Ms.append(np.full(len(P), cfg['static_margin'] + cfg['margin_per_speed'] * np.linalg.norm(v)))
        if not Ps:
            return None
        P0, V, M = np.vstack(Ps), np.vstack(Vs), np.concatenate(Ms)
        if len(P0) > cfg['max_points']:
            keep = np.linspace(0, len(P0) - 1, cfg['max_points']).astype(int)
            P0, V, M = P0[keep], V[keep], M[keep]
        return P0, V, M


# --------------------------------------------------------------------------
# prediction and velocity selection
# --------------------------------------------------------------------------
def make_grid(cfg):
    n = int(round(cfg['v_evasive'] / cfg['grid_step']))
    vals = np.arange(-n, n + 1) * cfg['grid_step']
    g = np.array([(a, b) for a in vals for b in vals
                  if math.hypot(a, b) <= cfg['v_evasive'] + 1e-9])
    return g


def make_taus(cfg):
    return np.arange(0.0, cfg['horizon'] + 1e-9, cfg['step'])


def robot_paths(cfg, taus, Cw, v_now_w, p0, resume_w=None, t_switch=None):
    """Robot positions (K, J+1, 2) for each candidate world velocity in Cw.

    The robot ramps toward the candidate at `accel`; if `resume_w` is given it
    switches to ramping toward that velocity (the controller's command) at
    `t_switch` ("evade, then resume")."""
    K, dt, a = len(Cw), cfg['step'], cfg['accel']
    v = np.tile(v_now_w, (K, 1))
    pos = np.tile(p0, (K, 1))
    out = np.empty((K, len(taus), 2))
    out[:, 0] = pos
    for j in range(1, len(taus)):
        late = resume_w is not None and taus[j - 1] >= t_switch - 1e-9
        target = np.tile(resume_w, (K, 1)) if late else Cw
        d = target - v
        n = np.linalg.norm(d, axis=1, keepdims=True)
        v_new = v + d * np.minimum(1.0, a * dt / np.maximum(n, 1e-9))
        pos = pos + 0.5 * (v + v_new) * dt
        v = v_new
        out[:, j] = pos
    return out


def clearance_from_paths(cfg, taus, paths, yaw, obs):
    """clearance[k, j]: footprint-to-obstacle distance minus margin."""
    P0, V, M = obs
    ob = P0[None, None, :, :] + V[None, None, :, :] * taus[None, :, None, None]
    rel = ob - paths[:, :, None, :]
    c, s = math.cos(yaw), math.sin(yaw)
    xb = c * rel[..., 0] + s * rel[..., 1]
    yb = -s * rel[..., 0] + c * rel[..., 1]
    d = np.hypot(np.maximum(np.abs(xb) - cfg['footprint_half_x'], 0.0),
                 np.maximum(np.abs(yb) - cfg['footprint_half_y'], 0.0)) - M[None, None, :]
    return d.min(axis=2)


def choose_velocity(cfg, taus, grid, v_cmd_b, v_prev_b, pose, v_now_b, obs):
    """Return (v_out_body, info). A safe command passes through unchanged.

    Otherwise candidates are ranked in tiers:
      1. "evade then resume": hold the candidate for `resume_after` s, then
         go back to the command; safe over the whole horizon. This forces a
         real resolution (sidestep / sprint past) instead of slowing into an
         approaching obstacle.
      2. "hold": safe if the candidate is held for the whole horizon (a stop
         in front of a static obstacle, a retreat).
      3. least bad: the candidate whose first violation comes latest.
    Within a tier the closest velocity to the command wins (with hysteresis)."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    vmax = cfg['v_evasive']
    cmd = np.array(v_cmd_b, dtype=float)
    nrm = np.linalg.norm(cmd)
    if nrm > vmax:
        cmd = cmd * vmax / nrm
    info = dict(override=False, cmd_clear=None, first_violation=None, tier=0, feasible=True)
    if obs is None:
        return cmd, info

    prev = np.array(v_prev_b, dtype=float)
    C = np.vstack([grid, cmd, np.zeros(2), prev])
    k_cmd = len(grid)
    R = np.array([[c, s], [-s, c]])
    Cw = C @ R
    cmd_w = cmd @ R
    v_now_w = np.array([c * v_now_b[0] - s * v_now_b[1], s * v_now_b[0] + c * v_now_b[1]])
    p0 = np.array([x, y])

    clear_h = clearance_from_paths(cfg, taus, robot_paths(cfg, taus, Cw, v_now_w, p0), yaw, obs)
    thresh = min(0.0, float(clear_h[:, 0].min()))   # an already-violated margin must not get worse
    cmin_h = clear_h[:, 1:].min(axis=1)
    feas_h = cmin_h >= thresh - 1e-6
    info['cmd_clear'] = float(cmin_h[k_cmd])
    if feas_h[k_cmd]:
        return cmd, info

    viol = clear_h[:, 1:] < thresh - 1e-6
    first = np.where(viol.any(axis=1), viol.argmax(axis=1), len(taus))
    info['first_violation'] = float(taus[1 + first[k_cmd]]) if first[k_cmd] < len(taus) - 1 else None
    info['override'] = True

    clear_r = clearance_from_paths(
        cfg, taus, robot_paths(cfg, taus, Cw, v_now_w, p0, resume_w=cmd_w,
                               t_switch=cfg['resume_after']), yaw, obs)
    feas_r = clear_r[:, 1:].min(axis=1) >= thresh - 1e-6

    dv = np.linalg.norm(C - cmd, axis=1)
    dp = np.linalg.norm(C - prev, axis=1)
    cost = (cfg['w_speed'] * dv ** 2 + cfg['w_hyst'] * dp ** 2
            + cfg['w_clear'] * np.maximum(0.0, cfg['clearance_pref'] - cmin_h))
    if feas_r.any():
        info['tier'] = 1
        k = int(np.argmin(np.where(feas_r, cost, np.inf)))
    elif feas_h.any():
        info['tier'] = 2
        k = int(np.argmin(np.where(feas_h, cost, np.inf)))
    else:
        info['tier'] = 3
        info['feasible'] = False
        k = int(np.argmax(first * 10.0 + cmin_h))
    return C[k], info


def exclude_near_segment(obs, seg, radius):
    """Drop obstacle points within `radius` of the segment seg = (x1, y1, x2, y2). Returns obs or None."""
    if obs is None:
        return None
    P0, V, M = obs
    a, b = np.array(seg[:2], dtype=float), np.array(seg[2:4], dtype=float)
    ab = b - a
    den = float(ab @ ab)
    t = np.clip(((P0 - a) @ ab) / den, 0.0, 1.0) if den > 1e-9 else np.zeros(len(P0))
    foot = a + t[:, None] * ab
    keep = np.hypot(*(P0 - foot).T) > radius
    if keep.all():
        return obs
    if not keep.any():
        return None
    return P0[keep], V[keep], M[keep]


# --------------------------------------------------------------------------
# ROS node
# --------------------------------------------------------------------------
class DynamicSafetyFilter(Node):
    def __init__(self):
        super().__init__('dynamic_safety_filter')
        for k, v in DEFAULTS.items():
            self.declare_parameter(k, v)
        self.cfg = {k: self.get_parameter(k).value for k in DEFAULTS}
        self.grid = make_grid(self.cfg)
        self.taus = make_taus(self.cfg)
        self.tracker = ObstacleTracker(self.cfg)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.marker_pub = self.create_publisher(MarkerArray, 'dynamic_obstacles', 10)
        self.create_subscription(Twist, 'cmd_vel_nav', self.on_cmd, 10)
        self.create_subscription(Odometry, 'odom', self.on_odom, 10)
        self.create_subscription(LaserScan, 'scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Float64MultiArray, 'dock_target', self.on_dock, 10)
        self.create_timer(0.05, self.step)
        self.dock = None
        self.dock_t = -1e9

        self.cmd = (0.0, 0.0, 0.0)
        self.cmd_t = -1e9
        self.odom = None
        self.prev_out = np.zeros(2)
        self.last_out_nonzero = False
        self.idle_override = False
        self.last_marker_t = 0.0
        self.get_logger().info(
            f'safety filter up: footprint {2 * self.cfg["footprint_half_x"]:.2f} x '
            f'{2 * self.cfg["footprint_half_y"]:.2f} m, horizon {self.cfg["horizon"]} s, '
            f'evasive speed {self.cfg["v_evasive"]} m/s')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_cmd(self, msg):
        self.cmd = (msg.linear.x, msg.linear.y, msg.angular.z)
        self.cmd_t = self.now()

    def on_dock(self, msg):
        if len(msg.data) >= 5:
            self.dock = np.array(msg.data[:5], dtype=float)
            self.dock_t = self.now()

    def on_odom(self, msg):
        p = msg.pose.pose
        self.odom = (p.position.x, p.position.y, yaw_of(p.orientation),
                     msg.twist.twist.linear.x, msg.twist.twist.linear.y)

    def on_scan(self, msg):
        stamp = Time.from_msg(msg.header.stamp)
        try:
            tf = self.tf_buffer.lookup_transform('odom', msg.header.frame_id, stamp)
        except TransformException:
            try:
                tf = self.tf_buffer.lookup_transform('odom', msg.header.frame_id, Time())
            except TransformException:
                return
        tr = tf.transform
        pose = (tr.translation.x, tr.translation.y, yaw_of(tr.rotation))
        self.tracker.update(np.asarray(msg.ranges, dtype=float), msg.angle_min,
                            msg.angle_increment, msg.range_min, msg.range_max,
                            pose, stamp.nanoseconds * 1e-9)
        t = self.now()
        if t - self.last_marker_t > 0.2:
            self.last_marker_t = t
            self.publish_markers()

    def publish_markers(self):
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        for tr in self.tracker.tracks:
            if tr.miss:
                continue
            v = tr.v_eff(self.cfg)
            moving = float(np.linalg.norm(v)) > 0.0
            if not moving and not self.cfg['show_static']:
                continue
            m = Marker()
            m.header.frame_id = 'odom'
            m.ns, m.id, m.type, m.action = 'tracks', tr.id, Marker.CYLINDER, Marker.ADD
            m.pose.position.x, m.pose.position.y = float(tr.c[0]), float(tr.c[1])
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = 0.25
            m.scale.z = 0.1
            m.color.a = 0.9
            m.color.r, m.color.g, m.color.b = (1.0, 0.5, 0.0) if moving else (0.6, 0.6, 0.6)
            arr.markers.append(m)
            if moving:
                a = Marker()
                a.header.frame_id = 'odom'
                a.ns, a.id, a.type, a.action = 'velocity', tr.id, Marker.ARROW, Marker.ADD
                a.scale.x, a.scale.y, a.scale.z = 0.05, 0.12, 0.12
                a.color.a, a.color.r, a.color.g, a.color.b = 1.0, 1.0, 0.2, 0.0
                p0, p1 = Point(), Point()
                p0.x, p0.y = float(tr.c[0]), float(tr.c[1])
                p1.x, p1.y = float(tr.c[0] + v[0]), float(tr.c[1] + v[1])
                a.points = [p0, p1]
                arr.markers.append(a)
        self.marker_pub.publish(arr)

    def publish(self, v, wz):
        m = Twist()
        m.linear.x, m.linear.y, m.angular.z = float(v[0]), float(v[1]), float(wz)
        self.pub.publish(m)
        self.last_out_nonzero = bool(abs(v[0]) > 1e-3 or abs(v[1]) > 1e-3 or abs(wz) > 1e-3)

    def step(self):
        now = self.now()
        if self.odom is None or now <= 0.0:
            return
        fresh = (now - self.cmd_t) <= self.cfg['cmd_timeout']
        v_cmd = np.array(self.cmd[:2]) if fresh else np.zeros(2)
        wz = self.cmd[2] if fresh else 0.0

        x, y, yaw, vxb, vyb = self.odom
        scan_stale = (now - self.tracker.scan_t) > self.cfg['scan_timeout']
        if scan_stale and self.tracker.scan_t > -1e8 and (fresh or self.last_out_nonzero):
            self.get_logger().warn('scan is stale: stopping', throttle_duration_sec=2.0)
            self.publish(np.zeros(2), 0.0)
            return
        obs = None if scan_stale else self.tracker.obstacle_points(now, (x, y))
        if self.dock is not None and now - self.dock_t <= self.cfg['dock_timeout']:
            obs = exclude_near_segment(obs, self.dock[:4], self.dock[4])
            self.get_logger().info('dock mode: ignoring the shelf face being docked to',
                                   throttle_duration_sec=5.0)
        out, info = choose_velocity(self.cfg, self.taus, self.grid, v_cmd, self.prev_out,
                                    (x, y, yaw), (vxb, vyb), obs)

        if info['override']:
            ttc = info['first_violation']
            self.get_logger().info(
                f'OVERRIDE cmd=({v_cmd[0]:+.2f},{v_cmd[1]:+.2f}) -> out=({out[0]:+.2f},{out[1]:+.2f}) '
                f'cmd_clearance={info["cmd_clear"]:+.2f} m, first violation '
                f'{"none" if ttc is None else f"{ttc:.1f} s"}, tier {info["tier"]}'
                f'{"" if fresh else " [idle evasion]"}',
                throttle_duration_sec=0.5)

        if fresh:
            self.publish(out, wz)
            self.idle_override = False
        elif info['override']:
            self.publish(out, 0.0)
            self.idle_override = True
        elif self.idle_override or self.last_out_nonzero:
            self.publish(np.zeros(2), 0.0)     # threat gone / controller went silent: stop once
            self.idle_override = False
        self.prev_out = np.array(out) if (fresh or info['override']) else np.zeros(2)


def main():
    rclpy.init()
    node = DynamicSafetyFilter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
