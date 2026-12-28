"""Closed-loop docking test for parallel_park.py (no ROS, no Gazebo; needs numpy only).

Simulated LiDAR + robot dynamics including yaw + the REAL tracker/safety filter + the real
servo maths. Start errors are applied to the pre-dock pose.

    python3 dock_test.py A    # left side, several start errors      B  all four sides
    python3 dock_test.py C    # wide shelf, off-centre `along`       D  clutter + noise seeds
    python3 dock_test.py all
"""
import math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from offline_test import rect, scan, poly_dist, robot_poly, rect_poly, WALLS, sf   # also puts ../scripts on sys.path
import parallel_park as pp

def run_dock(label, side, shelf, extra_world=(), start_err=(0, 0, 0), face_normal_deg=-90.0, along=0.0,
             T=40.0, seed=0, use_filter=True, verbose=False, face_width=0.0):
    rng = np.random.default_rng(seed)
    cfgp = dict(pp.CFG); cfgp['along'] = along; cfgp['face_width'] = face_width
    cx, cy, w, h = shelf
    world = list(WALLS) + [rect(cx, cy, w, h)] + list(extra_world)
    a = math.radians(face_normal_deg); n_w = np.array([math.cos(a), math.sin(a)]); t_w = pp.rot90(n_w)
    face_pt = np.array([cx, cy]) + n_w * (h / 2 if abs(n_w[1]) > 0.5 else w / 2)   # face centre
    pre, final = pp.predock_pose(tuple(face_pt), face_normal_deg, side, cfgp, 0.45)
    p = np.array([pre[0] + start_err[0], pre[1] + start_err[1]], float); yaw = pre[2] + math.radians(start_err[2])
    side_b = np.array(pp.SIDE_DIR[side])
    fcfg = dict(sf.DEFAULTS); grid, taus = sf.make_grid(fcfg), sf.make_taus(fcfg)
    tracker = sf.ObstacleTracker(fcfg)
    v = np.zeros(2); wz_cur = 0.0; prev_out = np.zeros(2)
    dt, t = 0.01, 0.0; next_scan = next_ctl = 0.0
    pts_latest = None; min_clear = 1e9; collided = False; overrides = 0; t_ok = None; done_t = None; no_face = 0
    wz_cmd = 0.0; v_out = np.zeros(2)
    while t < T:
        c, s = math.cos(yaw), math.sin(yaw)
        if t >= next_scan:
            lid = (p[0] + 0.1 * c, p[1] + 0.1 * s, yaw)
            r, a0, inc, rmin, rmax = scan(world, lid, rng)
            tracker.update(r, a0, inc, rmin, rmax, lid, t)
            pts_latest = pp.scan_to_body(r, a0, inc, rmin, rmax)
            next_scan += 0.1
        if t >= next_ctl:
            face = pp.extract_face(pts_latest, side_b, cfgp) if pts_latest is not None else None
            if face is None:
                v_cmd = np.zeros(2); wz_cmd = 0.0; no_face += 1
            else:
                (vx, vy, wz_cmd), errs = pp.servo_command(face, side_b, cfgp)
                v_cmd = np.array([vx, vy])
                if pp.converged(errs, cfgp):
                    t_ok = t_ok or t; v_cmd = np.zeros(2); wz_cmd = 0.0
                    if t - t_ok > 0.5: done_t = t; break
                else:
                    t_ok = None
            if use_filter:
                vb = np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])
                obs = tracker.obstacle_points(t, p)
                v_out, info = sf.choose_velocity(fcfg, taus, grid, v_cmd, prev_out, (p[0], p[1], yaw), vb, obs)
                overrides += int(info['override'])
            else:
                v_out = v_cmd
            prev_out = v_out.copy(); next_ctl += 0.05
        vdes = np.array([c * v_out[0] - s * v_out[1], s * v_out[0] + c * v_out[1]])
        dv = vdes - v; n = np.linalg.norm(dv)
        if n > 2.0 * dt: dv *= 2.0 * dt / n
        v = v + dv
        dw = wz_cmd - wz_cur; wz_cur += float(np.clip(dw, -4.0 * dt, 4.0 * dt))
        p = p + v * dt; yaw += wz_cur * dt; t += dt
        if int(t / dt) % 5 == 0:
            rp = robot_poly(p[0], p[1], yaw)
            for rr in world:
                gx = max(rr[0] - p[0], 0, p[0] - rr[2]); gy = max(rr[1] - p[1], 0, p[1] - rr[3])
                if math.hypot(gx, gy) > 1.0: continue
                d = poly_dist(rp, rect_poly(rr)); min_clear = min(min_clear, d)
                if d <= 0.0: collided = True
    # truth errors
    c, s = math.cos(yaw), math.sin(yaw)
    side_w = np.array([c * side_b[0] - s * side_b[1], s * side_b[0] + c * side_b[1]])
    D_true = float((p - face_pt) @ n_w)
    gap_true = D_true - 0.20
    yaw_err = math.degrees(math.atan2(side_w[0] * (-n_w[1]) - side_w[1] * (-n_w[0]), side_w @ (-n_w)))
    lat_true = float((p - face_pt) @ t_w) - along
    return dict(label=label, parked=done_t is not None, t=None if done_t is None else round(done_t, 1),
                gap_err_mm=round((gap_true - cfgp['standoff']) * 1000, 1), yaw_err_deg=round(yaw_err, 2),
                lat_err_mm=round(lat_true * 1000, 1), min_clear=round(min_clear, 3), collided=collided,
                overrides=overrides, no_face=no_face)

if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    SHELF = (4.6, 2.9, 1.2, 0.4)       # south face at y = 2.7, normal -90 deg
    res = []
    def emit(r):
        res.append(r); print({k: v for k, v in r.items()}, flush=True)
    if which in ('A', 'all'):
        print("== A: side=left, start errors at the pre-dock pose (dx, dy m, yaw deg) ==")
        for e in [(0,0,0), (0.15,0.10,10), (-0.15,-0.10,-10), (0.25,0.0,15), (0.0,0.15,-15)]:
            emit(run_dock(f"left start_err={e}", 'left', SHELF, start_err=e))
    if which in ('B', 'all'):
        print("== B: every side (the chosen robot face ends up parallel to the shelf) ==")
        for sd in ('right', 'front', 'back'):
            emit(run_dock(f"side={sd}", sd, SHELF, start_err=(0.1, 0.05, 8)))
    if which in ('C', 'all'):
        print("== C: wide shelf (2.4 m): ends not visible, lateral not controlled; and an off-centre 'along' offset ==")
        emit(run_dock("wide shelf 2.4 m, width unknown", 'left', (4.6, 2.9, 2.4, 0.4), start_err=(0.1, 0.05, 8)))
        emit(run_dock("wide shelf 2.4 m, face_width=2.4", 'left', (4.6, 2.9, 2.4, 0.4), start_err=(0.1, 0.05, 8), face_width=2.4))
        emit(run_dock("along=+0.30, face_width=1.2", 'left', SHELF, along=0.30, start_err=(0.1, 0.05, 8), face_width=1.2))
        emit(run_dock("along=-0.30, face_width=1.2", 'left', SHELF, along=-0.30, start_err=(-0.1, 0.05, -8), face_width=1.2))
    if which in ('D', 'all'):
        print("== D: clutter next to the shelf + noise seeds ==")
        clutter = [rect(3.3, 1.9, 0.5, 0.5), rect(5.6, 1.7, 0.4, 0.6)]
        for seed in range(3):
            emit(run_dock(f"clutter seed{seed}", 'left', SHELF, extra_world=clutter, start_err=(0.15, 0.1, -12), seed=seed))
    print(f"SUMMARY: parked {sum(r['parked'] for r in res)}/{len(res)} | collisions {sum(r['collided'] for r in res)} | "
          f"worst |gap err| {max(abs(r['gap_err_mm']) for r in res)} mm | worst |yaw err| {max(abs(r['yaw_err_deg']) for r in res)} deg | "
          f"worst |lat err| {max(abs(r['lat_err_mm']) for r in res)} mm")