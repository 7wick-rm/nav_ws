"""Closed-loop test of the full shelf-visit cycle (no ROS, no Gazebo; numpy only).

For each scenario: survey pose (from a rough side hint) -> perceive the shelf face from LiDAR ->
pre-dock pose -> LiDAR servo to a few cm from the face (real safety filter in the loop, dock mode
on) -> dwell -> undock. The robot's pose estimate is deliberately wrong by a fixed offset (as AMCL
would be), and arrival at the pre-dock pose is deliberately sloppy (as Nav2's goal tolerance is).

    python3 dock_test.py P      # perception only, many shelf orientations
    python3 dock_test.py D      # full cycle on rotated shelves, all sides, clutter, a moving box
    python3 dock_test.py all
"""
import math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import dynamic_safety_filter as sf
import dock_lib as dl


# ---------------------------------------------------------------- oriented-box simulator
class Box:
    def __init__(self, cx, cy, w, h, yaw=0.0, v=(0.0, 0.0), lo=None, hi=None, axis=1):
        self.c = np.array([cx, cy], float); self.w, self.h, self.yaw = w, h, yaw
        self.v = np.array(v, float); self.lo, self.hi, self.axis = lo, hi, axis

    def corners(self):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return [(self.c[0] + c * x - s * y, self.c[1] + s * x + c * y)
                for x, y in ((-self.w / 2, -self.h / 2), (self.w / 2, -self.h / 2), (self.w / 2, self.h / 2), (-self.w / 2, self.h / 2))]

    def step(self, dt):
        self.c += self.v * dt
        if self.lo is not None:
            a = self.axis
            if self.c[a] > self.hi and self.v[a] > 0: self.v[a] = -self.v[a]
            if self.c[a] < self.lo and self.v[a] < 0: self.v[a] = -self.v[a]

    def ray(self, o, d):
        c, s = math.cos(-self.yaw), math.sin(-self.yaw)
        p = np.array([c * (o[0] - self.c[0]) - s * (o[1] - self.c[1]), s * (o[0] - self.c[0]) + c * (o[1] - self.c[1])])
        q = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])
        tmin, tmax = 0.0, 1e9
        for i, half in ((0, self.w / 2), (1, self.h / 2)):
            if abs(q[i]) < 1e-12:
                if abs(p[i]) > half: return None
            else:
                t1, t2 = (-half - p[i]) / q[i], (half - p[i]) / q[i]
                if t1 > t2: t1, t2 = t2, t1
                tmin, tmax = max(tmin, t1), min(tmax, t2)
                if tmin > tmax: return None
        return tmin if tmin > 0 else None


def walls():
    return [Box(0, 4.1, 12.4, 0.2), Box(0, -4.1, 12.4, 0.2), Box(6.1, 0, 0.2, 8), Box(-6.1, 0, 0.2, 8)]


def lidar_scan(world, lid, rng, n=360, rmax=12.0, rmin=0.12, noise=0.01):
    ox, oy, yaw = lid
    inc = 2 * math.pi / (n - 1)
    out = np.full(n, np.inf)
    for i in range(n):
        a = -math.pi + i * inc + yaw
        d = (math.cos(a), math.sin(a))
        best = np.inf
        for b in world:
            t = b.ray((ox, oy), d)
            if t is not None and t < best: best = t
        if rmin <= best <= rmax: out[i] = best + rng.normal(0, noise)
    return out, -math.pi, inc, rmin, rmax


def sat_overlap(A, B):
    for poly in (A, B):
        for i in range(len(poly)):
            p1, p2 = poly[i], poly[(i + 1) % len(poly)]
            ax = (-(p2[1] - p1[1]), p2[0] - p1[0])
            pa = [ax[0] * p[0] + ax[1] * p[1] for p in A]; pb = [ax[0] * p[0] + ax[1] * p[1] for p in B]
            if max(pa) < min(pb) or max(pb) < min(pa): return False
    return True


def boundary(poly, step=0.03):
    pts = []
    for i in range(len(poly)):
        p, q = np.array(poly[i]), np.array(poly[(i + 1) % len(poly)])
        for k in range(max(2, int(np.linalg.norm(q - p) / step))): pts.append(p + (q - p) * k / max(2, int(np.linalg.norm(q - p) / step)))
    return np.array(pts)


def clearance_between(A, B):
    if sat_overlap(A, B): return 0.0
    a, b = boundary(A), boundary(B)
    return float(np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)).min())


def robot_poly(x, y, yaw, h=0.2):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c * px - s * py, y + s * px + c * py) for px, py in ((h, h), (h, -h), (-h, -h), (-h, h))]


def unit(deg): return np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])


# ---------------------------------------------------------------- scenario runner
def perceive(world, true_pose, bias, centre_est_map, hint_map_deg, rng, cfg, radius=1.0, n_scans=8):
    """Run several scans at rest; return the median face in the BELIEVED map frame (or None) and per-scan faces."""
    x, y, yaw = true_pose
    bx, by, byaw = bias    # believed = true pushed through this rigid offset
    faces = []
    for _ in range(n_scans):
        c, s = math.cos(yaw), math.sin(yaw)
        lid = (x + 0.1 * c, y + 0.1 * s, yaw)
        r, a0, inc, rmin, rmax = lidar_scan(world, lid, rng)
        pts = dl.scan_to_body(r, a0, inc, rmin, rmax)
        # expected shelf centre in the body frame, using the BELIEVED pose
        bel = np.array([x + bx, y + by]); byw = yaw + byaw
        d = np.array(centre_est_map) - bel
        cb, sb = math.cos(byw), math.sin(byw)
        centre_b = np.array([cb * d[0] + sb * d[1], -sb * d[0] + cb * d[1]])
        hint_b = None if hint_map_deg is None else np.array([math.cos(math.radians(hint_map_deg) - byw), math.sin(math.radians(hint_map_deg) - byw)])
        f = dl.find_shelf_face(pts, centre_b, radius, hint_b, cfg)
        if f is not None:
            n_map = np.array([cb * f['n_b'][0] - sb * f['n_b'][1], sb * f['n_b'][0] + cb * f['n_b'][1]])
            c_map = bel + np.array([cb * f['centre'][0] - sb * f['centre'][1], sb * f['centre'][0] + cb * f['centre'][1]])
            faces.append((n_map, c_map, f['length']))
    if len(faces) < 3: return None
    ang = np.median([math.atan2(f[0][1], f[0][0]) for f in faces])
    return dict(n=np.array([math.cos(ang), math.sin(ang)]), c=np.median([f[1] for f in faces], axis=0), length=float(np.median([f[2] for f in faces])), hits=len(faces))


def true_face(shelf, n_meas_world):
    """Which true face of the shelf the measurement corresponds to: (n_true, centre_true)."""
    best = None
    for k, (depth_axis, half) in enumerate((((-math.sin(shelf.yaw), math.cos(shelf.yaw)), shelf.h / 2), ((math.cos(shelf.yaw), math.sin(shelf.yaw)), shelf.w / 2))):
        for sgn in (1, -1):
            n = sgn * np.array(depth_axis)
            sc = float(n @ n_meas_world)
            if best is None or sc > best[0]: best = (sc, n, shelf.c + n * half)
    return best[1], best[2]


def run_cycle(label, shelf, hint_deg, side='left', clutter=(), movers=(), bias=(0.05, -0.04, math.radians(2.0)),
              centre_err=(0.12, -0.10), arrive_err=(0.12, 0.08, 8.0), seed=0, standoff=0.05, T=60.0, dock_mode=True, no_hint=False):
    rng = np.random.default_rng(seed)
    cfg = dict(dl.CFG); cfg['standoff'] = standoff
    static = walls() + [shelf] + list(clutter)
    world = static + list(movers)
    side_b = np.array(dl.SIDE_DIR[side])
    centre_est = shelf.c + np.array(centre_err)
    # survey pose: from the hint side (or from where the robot is, if no hint)
    start_xy = np.array([0.0, 0.0])
    n_h = unit(hint_deg) if not no_hint else (start_xy - centre_est) / np.linalg.norm(start_xy - centre_est)
    s_xy = centre_est + n_h * 1.5
    s_yaw = dl.wrap(math.atan2(-n_h[1], -n_h[0]) - math.atan2(side_b[1], side_b[0]))
    p = np.array(s_xy, float); yaw = s_yaw
    hint_for_perception = None if no_hint else hint_deg if hint_deg is not None else None
    if no_hint: hint_for_perception = None
    meas = perceive(world, (p[0], p[1], yaw), bias, centre_est, hint_for_perception, rng, cfg)
    if meas is None:
        return dict(label=label, found=False)
    n_true, c_true = true_face(shelf, np.array([math.cos(math.radians(0)) * 0 + meas['n'][0], meas['n'][1]]))
    # believed -> true transform for the map-frame measurement (inverse of `bias` applied about the origin)
    bx, by, byaw = bias
    cb, sb = math.cos(byaw), math.sin(byaw)
    def bel_to_true(pt):    # believed map point -> true world point (inverse rigid offset)
        d = np.array(pt) - np.array([bx, by]); return np.array([cb * d[0] + sb * d[1], -sb * d[0] + cb * d[1]])
    n_meas_true = np.array([cb * meas['n'][0] + sb * meas['n'][1], -sb * meas['n'][0] + cb * meas['n'][1]])
    pre_b, final_b = dl.dock_poses(meas['c'], meas['n'], side, cfg, cfg['predock_extra'])
    pre_xy = bel_to_true(pre_b[:2]); pre_yaw = pre_b[2] - byaw
    perc_ang_err = math.degrees(math.acos(float(np.clip(n_meas_true @ n_true, -1, 1))))
    perc_dist_err = abs(float((c_true - np.array(bel_to_true(meas['c']))) @ n_true))
    # arrive at the pre-dock pose sloppily
    for _try in range(30):
        p = pre_xy + np.array(arrive_err[:2]) * rng.choice([-1, 1], 2); yaw = pre_yaw + math.radians(arrive_err[2]) * rng.choice([-1, 1])
        if all(clearance_between(robot_poly(p[0], p[1], yaw), b.corners()) > 0.05 for b in [*static, *movers] if np.hypot(*(b.c - p)) < 2.0):
            break

    fcfg = dict(sf.DEFAULTS); grid, taus = sf.make_grid(fcfg), sf.make_taus(fcfg)
    tracker = sf.ObstacleTracker(fcfg)
    v = np.zeros(2); wz_cur = 0.0; prev_out = np.zeros(2); wz_cmd = 0.0; v_out = np.zeros(2)
    dt, t = 0.01, 0.0; next_scan = next_ctl = 0.0
    pts_latest = None; phase = 'servo'; t_ok = None; t_dwell = None; dock_seg = None
    servo = dl.DockServo(side, cfg); undock_dir = None
    min_clear = 1e9; collided = False; overrides = 0; done = False; t_parked = None; parked_err = None; undock_ok = False
    n_exp_world = n_true  # expected normal for gating comes from the believed measurement (below)
    while t < T:
        c, s = math.cos(yaw), math.sin(yaw)
        for b in movers: b.step(dt)
        if t >= next_scan:
            lid = (p[0] + 0.1 * c, p[1] + 0.1 * s, yaw)
            r, a0, inc, rmin, rmax = lidar_scan([*static, *movers], lid, rng)
            tracker.update(r, a0, inc, rmin, rmax, lid, t)
            pts_latest = dl.scan_to_body(r, a0, inc, rmin, rmax)
            next_scan += 0.1
        if t >= next_ctl:
            # expected normal in the body frame from the believed measurement and the believed yaw
            n_exp_b = np.array([math.cos(-(yaw + byaw) + math.atan2(meas['n'][1], meas['n'][0])), math.sin(-(yaw + byaw) + math.atan2(meas['n'][1], meas['n'][0]))])
            res = servo.update(pts_latest, (p[0], p[1], yaw), expect_n=n_exp_b) if pts_latest is not None else None
            face = None if res is None else res['face']
            v_cmd = np.zeros(2); wz_cmd = 0.0
            if phase == 'servo':
                if res is not None:
                    (vx, vy, wz_cmd), errs = res['cmd'], res['errs']
                    v_cmd = np.array([vx, vy])
                    dock_seg = (*res['seg_w'], 0.08)
                    if res['done']:
                        t_ok = t_ok or t; v_cmd = np.zeros(2); wz_cmd = 0.0
                        if t - t_ok > 0.5:
                            phase = 'dwell'; t_dwell = t; t_parked = t
                            side_w = np.array([c * side_b[0] - s * side_b[1], s * side_b[0] + c * side_b[1]])
                            D_true = float((p - c_true) @ n_true)
                            parked_err = dict(gap_mm=round((D_true - 0.20 - standoff) * 1000, 1),
                                              yaw_deg=round(math.degrees(math.atan2(side_w[0] * (-n_true[1]) - side_w[1] * (-n_true[0]), side_w @ (-n_true))), 2),
                                              lat_mm=round(float((p - c_true) @ dl.rot90(n_true)) * 1000, 1),
                                              true_gap_mm=round((D_true - 0.20) * 1000, 1))
                    else:
                        t_ok = None
            elif phase == 'dwell':
                if t - t_dwell > 1.0: phase = 'undock'
            elif phase == 'undock':
                if undock_dir is None and pts_latest is not None:
                    undock_dir = dl.choose_undock_direction(pts_latest, side_b)
                if face is not None and face['D'] >= cfg['half_extent'] + 0.5:
                    undock_ok = True; done = True; break
                if undock_dir is not None: v_cmd = undock_dir * 0.10
            if dock_mode and dock_seg is not None:
                obs = sf.exclude_near_segment(tracker.obstacle_points(t, p), dock_seg[:4], dock_seg[4])
            else:
                obs = tracker.obstacle_points(t, p)
            vb = np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])
            v_out, info = sf.choose_velocity(fcfg, taus, grid, v_cmd, prev_out, (p[0], p[1], yaw), vb, obs)
            overrides += int(info['override']); prev_out = v_out.copy(); next_ctl += 0.05
        vdes = np.array([c * v_out[0] - s * v_out[1], s * v_out[0] + c * v_out[1]])
        dv = vdes - v; n = np.linalg.norm(dv)
        if n > 2.0 * dt: dv *= 2.0 * dt / n
        v = v + dv
        wz_cur += float(np.clip(wz_cmd - wz_cur, -4.0 * dt, 4.0 * dt))
        p = p + v * dt; yaw += wz_cur * dt; t += dt
        if int(round(t / dt)) % 5 == 0:
            rp = robot_poly(p[0], p[1], yaw)
            for b in [*static, *movers]:
                if np.hypot(*(b.c - p)) > 2.0: continue
                d = clearance_between(rp, b.corners()); min_clear = min(min_clear, d)
                if d <= 0.0: collided = True
    return dict(label=label, found=True, perc_ang_deg=round(perc_ang_err, 2), perc_dist_mm=round(perc_dist_err * 1000, 1),
                parked=parked_err is not None, undocked=undock_ok, t_parked=None if t_parked is None else round(t_parked, 1),
                **(parked_err or {}), min_clear_mm=round(min_clear * 1000, 1), collided=collided, overrides=overrides)


def SHELF(cx, cy, yaw_deg): return Box(cx, cy, 1.2, 0.4, math.radians(yaw_deg))


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    rows = []
    def emit(r):
        rows.append(r); print(r, flush=True)
    if which in ('P', 'all'):
        print("== P: perception only. shelf orientation / rough hint -> measured face orientation and distance error ==")
        rng = np.random.default_rng(1)
        cases = [(0, -90), (90, 0), (30, 120), (-50, -140), (135, 45), (75, -15), (200, 110)]
        for yaw_deg, hint in cases:
            shelf = SHELF(1.5, 0.5, yaw_deg)
            cfg = dict(dl.CFG)
            true_n = max([(unit(yaw_deg + a), a) for a in (90, -90)], key=lambda na: na[0] @ unit(hint))[0]
            start = shelf.c + unit(hint) * 1.5
            fixture = [Box(-1.0, 2.0, 0.5, 0.5)]
            m = perceive(walls() + [shelf] + fixture, (start[0], start[1], dl.wrap(math.radians(hint) + math.pi - math.pi / 2)), (0, 0, 0),
                         shelf.c + np.array([0.12, -0.1]), hint, rng, cfg)
            if m is None: print(f"  yaw {yaw_deg:5d}  hint {hint:5d}: NOT FOUND"); continue
            ang = math.degrees(math.acos(float(np.clip(m['n'] @ true_n, -1, 1))))
            dist = abs(float((shelf.c + true_n * shelf.h / 2 - m['c']) @ true_n))
            print(f"  shelf yaw {yaw_deg:5d} deg, hint {hint:5d} deg: normal error {ang:5.2f} deg, face-position error {dist*1000:5.1f} mm, face length {m['length']:.2f} m")
    if which in ('D', 'all', 'D3'):
        print("== D: full cycle on rotated shelves (pose estimate wrong by 5 cm / 2 deg, sloppy arrival) ==")
        for yaw_deg, hint, side in ([] if which == 'D3' else [(0, -90, 'left'), (90, 0, 'left'), (30, 120, 'left'), (-50, -140, 'right'), (135, 45, 'front'), (75, -15, 'back'), (-20, 70, 'left')]):
            emit(run_cycle(f"yaw {yaw_deg}, hint {hint}, side {side}", SHELF(1.5, 0.5, yaw_deg), hint, side=side))
        if which != 'D3':
          print("== D2: hint 35 deg off, no hint at all, 3 noise seeds ==")
          emit(run_cycle("hint 35 deg off", SHELF(1.5, 0.5, 30), 120 + 35, seed=1))
          emit(run_cycle("no hint", SHELF(1.5, 0.5, 30), None, seed=2, no_hint=True))
          for sd in range(3): emit(run_cycle(f"seed {sd}", SHELF(1.5, 0.5, -35), -125, seed=10 + sd))
        print("== D3: clutter beside the shelf + a moving box crossing the approach lane ==")
        sh = SHELF(1.5, 0.5, 30)
        clutter = [Box(0.1, 2.0, 0.5, 0.5), Box(2.9, -0.4, 0.6, 0.6)]
        emit(run_cycle("clutter", sh, 120, clutter=clutter, seed=3))
        mover = Box(-0.2, 3.0, 0.4, 0.4, v=(0, -0.3), lo=-3, hi=3, axis=1)
        emit(run_cycle("clutter + moving box", sh, 120, clutter=clutter, movers=[mover], seed=4))
    if rows:
        ok = [r for r in rows if r.get('found')]
        print(f"SUMMARY: found {len(ok)}/{len(rows)} | parked {sum(r.get('parked', False) for r in ok)} | undocked {sum(r.get('undocked', False) for r in ok)} | "
              f"collisions {sum(r.get('collided', False) for r in ok)} | worst |true gap err| {max((abs(r['gap_mm']) for r in ok if r.get('parked')), default=0)} mm | "
              f"worst |yaw err| {max((abs(r['yaw_deg']) for r in ok if r.get('parked')), default=0)} deg | worst |lat err| {max((abs(r['lat_mm']) for r in ok if r.get('parked')), default=0)} mm")
