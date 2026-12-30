"""Pure maths for shelf perception and parallel parking (no ROS; unit-testable with numpy only).

Frames: body = robot (x forward, y left). A "face" is a flat side of a shelf as seen by the LiDAR:
  n  unit normal pointing FROM the face TOWARD the robot (the shelf's outward normal on that side)
  t  unit tangent, n rotated +90 deg
  D  distance robot centre -> face line
The robot side that ends up parallel to the face is chosen with `side`: left | right | front | back.
"""
import math

import numpy as np

SIDE_DIR = {'front': (1.0, 0.0), 'left': (0.0, 1.0), 'back': (-1.0, 0.0), 'right': (0.0, -1.0)}

CFG = dict(
    half_extent=0.20,        # robot centre -> any side (0.40 m square footprint)
    standoff=0.05,           # gap between the robot side and the face when parked ("as close as possible")
    along=0.0,               # offset from the face centre along the face (m)
    fov_deg=58.0,            # servo sector half-angle around the docking side
    max_range=2.2,           # only points this close to the robot centre are used
    predock_extra=0.75,      # pre-dock distance beyond the parked pose: far enough to see the WHOLE face
    gap=0.12,                # cluster split distance (m)
    min_points=8,
    max_rms=0.02,            # a face must be flat: line-fit residual (m)
    trunc_margin_deg=3.0,    # face ends this close to the sector edge = truncated view
    k_dist=0.5, k_lat=0.6, k_yaw=1.0,
    v_max=0.12, v_min=0.012, wz_max=0.30,
    tol_dist=0.008, tol_lat=0.020, tol_yaw=0.025,
    face_width=0.0,          # known face width (m); lets a half-visible face still be centred (0 = unknown)
    yaw_hold_dist=0.20,      # do not come closer than this gap until the yaw error is small ...
    yaw_hold_rad=0.06,       # ... (below this many radians)
    expect_tol_deg=30.0,     # servo: reject clusters whose normal differs from the expected one by more
    # shelf search (find_shelf_face)
    seg_split=0.03, seg_min_len=0.25, seg_min_pts=6, seg_max_rms=0.02,
)


def rot90(v):
    return np.array([-v[1], v[0]])


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def scan_to_body(ranges, angle_min, angle_inc, rmin, rmax, lidar_xy=(0.10, 0.0)):
    """LaserScan -> (N, 2) points in the robot body frame, in scan (angle) order."""
    r = np.asarray(ranges, dtype=float)
    a = angle_min + np.arange(len(r)) * angle_inc
    ok = np.isfinite(r) & (r >= rmin) & (r <= rmax)
    return np.stack([r[ok] * np.cos(a[ok]) + lidar_xy[0], r[ok] * np.sin(a[ok]) + lidar_xy[1]], axis=1)


def _split_clusters(P, gap):
    """P in angular order -> list of index arrays (consecutive points closer than `gap`)."""
    if len(P) == 0:
        return []
    breaks = np.nonzero(np.hypot(*(P[1:] - P[:-1]).T) > gap)[0] + 1
    return np.split(np.arange(len(P)), breaks)


def _fit_line(Q):
    """Total-least-squares line: returns centroid, unit tangent, rms residual."""
    c = Q.mean(axis=0)
    _, _, vt = np.linalg.svd(Q - c, full_matrices=False)
    t = vt[0]
    n = rot90(t)
    return c, t, float(np.sqrt(np.mean(((Q - c) @ n) ** 2)))


def _face_from_points(Q, trunc=None):
    """Face dict from points on one flat face (body frame). Normal points toward the origin."""
    c, t, rms = _fit_line(Q)
    n = rot90(t)
    if n @ (-c) < 0:
        n = -n
    t = rot90(n)
    u = Q @ t
    f0 = -n * float(-(c @ n))                                   # foot of the perpendicular from the origin
    return dict(D=float(-(c @ n)), n_b=n, t_b=t, u_min=float(u.min()), u_max=float(u.max()), rms=rms,
                n_pts=len(Q), p1=f0 + t * float(u.min()), p2=f0 + t * float(u.max()),
                centre=f0 + t * float(0.5 * (u.min() + u.max())), length=float(u.max() - u.min()))


def extract_face(pts_b, side_b, cfg, expect_n=None):
    """Servo: fit the flat face on the docking side. Optional `expect_n` (body-frame unit normal toward
    the robot) rejects clusters pointing elsewhere (neighbouring shelves, clutter)."""
    side_b = np.asarray(side_b, dtype=float)
    if len(pts_b) == 0:
        return None
    ang = np.arctan2(side_b[0] * pts_b[:, 1] - side_b[1] * pts_b[:, 0], side_b @ pts_b.T)
    dist = np.hypot(pts_b[:, 0], pts_b[:, 1])
    sel = (np.abs(ang) <= math.radians(cfg['fov_deg'])) & (dist <= cfg['max_range'])
    P, A = pts_b[sel], ang[sel]
    if len(P) < cfg['min_points']:
        return None
    order = np.argsort(A)
    P, A = P[order], A[order]
    best, best_face, best_ang = None, None, None
    edge = math.radians(cfg['fov_deg'] - cfg['trunc_margin_deg'])
    for idx in _split_clusters(P, cfg['gap']):
        if len(idx) < cfg['min_points'] or (best is not None and len(idx) <= len(best)):
            continue
        face = _face_from_points(P[idx])
        if face['rms'] > cfg['max_rms']:
            continue                                            # not flat (corner, cylinder, clutter)
        if expect_n is not None:
            cosang = float(np.clip(face['n_b'] @ np.asarray(expect_n), -1, 1))
            if math.degrees(math.acos(cosang)) > cfg['expect_tol_deg']:
                continue
        best, best_face, best_ang = idx, face, A[idx]
    if best_face is None:
        return None
    Q_u = P[best] @ best_face['t_b']
    best_face['min_vis'] = bool(abs(best_ang[int(np.argmin(Q_u))]) < edge)
    best_face['max_vis'] = bool(abs(best_ang[int(np.argmax(Q_u))]) < edge)
    best_face['truncated'] = not (best_face['min_vis'] and best_face['max_vis'])
    return best_face


def servo_command(face, side_b, cfg, e_lat_override=None):
    """Body-frame command (vx, vy, wz) and the errors (e_dist, e_lat, e_yaw, lateral_ok)."""
    side_b = np.asarray(side_b, dtype=float)
    n_ideal = -side_b                                           # the robot side points at the face
    n_b = face['n_b']
    e_yaw = math.atan2(n_ideal[0] * n_b[1] - n_ideal[1] * n_b[0], n_ideal @ n_b)
    d_target = cfg['half_extent'] + cfg['standoff']
    if abs(e_yaw) > cfg['yaw_hold_rad']:                        # square up before closing the last bit
        d_target = max(d_target, cfg['half_extent'] + cfg['yaw_hold_dist'])
    e_dist = face['D'] - d_target
    true_e_dist = face['D'] - (cfg['half_extent'] + cfg['standoff'])
    w = cfg['face_width']
    if face.get('min_vis', True) and face.get('max_vis', True):
        centre, lateral_ok = 0.5 * (face['u_min'] + face['u_max']), True
    elif w > 0 and face.get('max_vis', False):
        centre, lateral_ok = face['u_max'] - 0.5 * w, True
    elif w > 0 and face.get('min_vis', False):
        centre, lateral_ok = face['u_min'] + 0.5 * w, True
    else:
        centre, lateral_ok = 0.0, False
    e_lat = centre + cfg['along'] if lateral_ok else 0.0
    if e_lat_override is not None:                               # face centre latched while the whole face was visible
        e_lat, lateral_ok = e_lat_override, True

    scale = min(1.0, max(0.2, 1.0 - abs(e_yaw) / 0.35))         # rotate first, translate when roughly square
    d_speed = cfg['k_dist'] * e_dist
    if abs(e_dist) > cfg['tol_dist'] * 0.5:                     # never creep so slowly that it stalls short
        d_speed = math.copysign(max(abs(d_speed), cfg['v_min']), e_dist)
    v = (side_b * d_speed + face['t_b'] * (cfg['k_lat'] * e_lat)) * scale
    sp = float(np.hypot(*v))
    if sp > cfg['v_max']:
        v = v * cfg['v_max'] / sp
    wz = float(np.clip(cfg['k_yaw'] * e_yaw, -cfg['wz_max'], cfg['wz_max']))
    return (float(v[0]), float(v[1]), wz), (true_e_dist, e_lat, e_yaw, lateral_ok)


def converged(errs, cfg):
    e_d, e_l, e_y, lat_ok = errs
    return abs(e_d) < cfg['tol_dist'] and abs(e_y) < cfg['tol_yaw'] and (abs(e_l) < cfg['tol_lat'] or not lat_ok)


def split_segments(P, thr, min_pts):
    """Split-and-merge style: recursively split an ordered polyline at its farthest point from the chord."""
    out = []

    def rec(i, j):
        if j - i + 1 < 2 * min_pts:
            out.append((i, j))
            return
        a, b = P[i], P[j]
        ab = b - a
        L = float(np.hypot(*ab))
        if L < 1e-6:
            out.append((i, j))
            return
        d = np.abs(ab[0] * (P[i:j + 1, 1] - a[1]) - ab[1] * (P[i:j + 1, 0] - a[0])) / L
        k = int(np.argmax(d))
        if d[k] > thr and k >= min_pts - 1 and (j - i - k) >= min_pts - 1:
            rec(i, i + k)
            rec(i + k, j)
        else:
            out.append((i, j))

    rec(0, len(P) - 1)
    return out


def find_shelf_face(pts_b, centre_b, radius, hint_b, cfg):
    """Find the flat faces of the shelf expected near `centre_b` (body frame) and pick one.

    hint_b: unit vector (body frame) of the desired OUTWARD normal (which side of the shelf to dock to),
            or None to take the longest visible face.
    Returns face dict (see _face_from_points) with the measured orientation, or None."""
    if len(pts_b) == 0:
        return None
    near = np.hypot(*(pts_b - np.asarray(centre_b)).T) <= radius
    P = pts_b[near]
    cands = []
    for idx in _split_clusters(P, cfg['gap']):
        if len(idx) < cfg['seg_min_pts']:
            continue
        Pc = P[idx]
        for i, j in split_segments(Pc, cfg['seg_split'], cfg['seg_min_pts']):
            Q = Pc[i:j + 1]
            if len(Q) < cfg['seg_min_pts']:
                continue
            face = _face_from_points(Q)
            if face['rms'] <= cfg['seg_max_rms'] and face['length'] >= cfg['seg_min_len']:
                cands.append(face)
    if not cands:
        return None
    if hint_b is None:
        return max(cands, key=lambda f: f['length'])
    hint_b = np.asarray(hint_b, dtype=float)
    scored = [(float(f['n_b'] @ hint_b), f) for f in cands]
    aligned = [(c, f) for c, f in scored if c >= math.cos(math.radians(60.0))]
    if aligned:
        return max(aligned, key=lambda cf: cf[1]['length'])[1]
    return max(scored, key=lambda cf: cf[0])[1]


def dock_poses(face_centre, face_n, side, cfg, extra):
    """Map-frame (x, y, yaw) of the parked pose and the pre-dock pose for a measured face."""
    n = np.asarray(face_n, dtype=float)
    s = np.array(SIDE_DIR[side])
    yaw = wrap(math.atan2(-n[1], -n[0]) - math.atan2(s[1], s[0]))
    base = np.asarray(face_centre, dtype=float) + rot90(n) * cfg['along']
    final = base + n * (cfg['half_extent'] + cfg['standoff'])
    pre = final + n * extra
    return (float(pre[0]), float(pre[1]), yaw), (float(final[0]), float(final[1]), yaw)


class DockServo:
    """LiDAR servo with a lateral reference that survives the final approach.

    Parked a few centimetres from the face the sensor sector only sees ~+-0.35 m of it, so the face ends
    drop out of view. While both ends ARE visible (from the pre-dock distance) the face centre is latched
    in the odom frame; later the lateral error comes from the robot's own odom pose against that latch."""

    def __init__(self, side, cfg):
        self.side_b = np.array(SIDE_DIR[side], dtype=float)
        self.cfg = cfg
        self.centre_w = None            # latched face centre, odom frame

    def update(self, pts_b, pose, expect_n=None):
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s], [s, c]])
        p = np.array([x, y])
        face = extract_face(pts_b, self.side_b, self.cfg, expect_n)
        if face is None:
            return None
        w = self.cfg['face_width']
        f0 = -face['n_b'] * face['D']
        centre_u = None
        if face['min_vis'] and face['max_vis']:
            centre_u = 0.5 * (face['u_min'] + face['u_max'])
        elif w > 0 and face['max_vis']:
            centre_u = face['u_max'] - 0.5 * w
        elif w > 0 and face['min_vis']:
            centre_u = face['u_min'] + 0.5 * w
        override = None
        if centre_u is not None:
            self.centre_w = p + R @ (f0 + face['t_b'] * centre_u)
        elif self.centre_w is not None:
            t_w = R @ face['t_b']
            override = float((self.centre_w - p) @ t_w) + self.cfg['along']
        cmd, errs = servo_command(face, self.side_b, self.cfg, e_lat_override=override)
        p1, p2 = p + R @ face['p1'], p + R @ face['p2']
        d = (p2 - p1) / max(1e-9, float(np.hypot(*(p2 - p1))))
        return dict(cmd=cmd, errs=errs, face=face, done=converged(errs, self.cfg),
                    seg_w=(float(p1[0] - 0.1 * d[0]), float(p1[1] - 0.1 * d[1]), float(p2[0] + 0.1 * d[0]), float(p2[1] + 0.1 * d[1])))


def choose_undock_direction(pts_b, side_b, half_width=0.35, reach=0.8, back=0.25, angles_deg=(0, 20, -20, 40, -40, 60, -60)):
    """Body-frame unit vector to leave the shelf: the direction (within +-60 deg of straight away from
    the face) with the most free space ahead, preferring straight back."""
    base = -np.asarray(side_b, dtype=float)
    best, best_score = base, -1e9
    for a in angles_deg:
        ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
        d = np.array([ca * base[0] - sa * base[1], sa * base[0] + ca * base[1]])
        if len(pts_b):
            fwd = pts_b @ d
            lat = np.abs(pts_b @ rot90(d))
            ahead = fwd[(fwd > 0) & (lat < half_width)]
            free = (float(ahead.min()) - back) if len(ahead) else reach
        else:
            free = reach
        score = min(free, reach) - 0.15 * abs(a) / 60.0
        if score > best_score:
            best, best_score = d, score
    return best
