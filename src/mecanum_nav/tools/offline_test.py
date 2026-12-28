"""Offline closed-loop test for dynamic_safety_filter.py (no ROS, no Gazebo; needs numpy only).

A simulated 2D LiDAR is raycast against moving and static boxes, the real tracker and
velocity chooser run on those scans, and a stand-in "controller" that IGNORES every
obstacle drives the robot. Collision = true footprint-vs-box overlap.

    python3 offline_test.py A          # one group, or several: python3 offline_test.py AE
    python3 offline_test.py all

A crossing box, 9 phases        B box chases a robot that flees along its direction
C head-on box                   D idle robot, a box sweeps through it
E fast (0.5 m/s) crossing box   F two crossing boxes + 0.85 m gate + clutter
G static 0.85 m gate            H yawed robot: 0.85 m gap (passes), 0.60 m gap (held back)
I stand-in drives into a static block (must stop short)    J noise-seed robustness
Limits: kinematic robot, ideal odometry, no wheel slip, no Gazebo contact physics.
"""
import math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import dynamic_safety_filter as sf

DEF = dict(sf.DEFAULTS)

# ---------- geometry helpers ----------
def rect(cx, cy, w, h):
    return (cx - w/2, cy - h/2, cx + w/2, cy + h/2)

def ray_aabb(o, d, r):
    tmin, tmax = 0.0, 1e9
    for i in range(2):
        if abs(d[i]) < 1e-12:
            if o[i] < r[i] or o[i] > r[i+2]: return None
        else:
            t1, t2 = (r[i]-o[i])/d[i], (r[i+2]-o[i])/d[i]
            if t1 > t2: t1, t2 = t2, t1
            tmin, tmax = max(tmin, t1), min(tmax, t2)
            if tmin > tmax: return None
    return tmin if tmin > 0 else None

def scan(rects, lidar, rng, n=360, rmax=12.0, rmin=0.12, noise=0.01):
    ox, oy, yaw = lidar
    inc = 2*math.pi/(n-1)
    ang0 = -math.pi
    out = np.full(n, np.inf)
    for i in range(n):
        a = ang0 + i*inc + yaw
        d = (math.cos(a), math.sin(a))
        best = np.inf
        for r in rects:
            t = ray_aabb((ox, oy), d, r)
            if t is not None and t < best: best = t
        if rmin <= best <= rmax:
            out[i] = best + rng.normal(0, noise)
    return out, ang0, inc, rmin, rmax

def robot_poly(x, y, yaw, hx=0.2, hy=0.2):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(hx,hy),(hx,-hy),(-hx,-hy),(-hx,hy)]
    return [(x + c*px - s*py, y + s*px + c*py) for px, py in pts]

def rect_poly(r):
    return [(r[0],r[1]),(r[2],r[1]),(r[2],r[3]),(r[0],r[3])]

def sat_overlap(A, B):
    for poly in (A, B):
        for i in range(len(poly)):
            p1, p2 = poly[i], poly[(i+1) % len(poly)]
            ax = (-(p2[1]-p1[1]), p2[0]-p1[0])
            pa = [ax[0]*p[0]+ax[1]*p[1] for p in A]
            pb = [ax[0]*p[0]+ax[1]*p[1] for p in B]
            if max(pa) < min(pb) or max(pb) < min(pa): return False
    return True

def boundary(poly, step=0.02):
    pts = []
    for i in range(len(poly)):
        p, q = np.array(poly[i]), np.array(poly[(i+1) % len(poly)])
        n = max(2, int(np.linalg.norm(q-p)/step))
        for k in range(n): pts.append(p + (q-p)*k/n)
    return np.array(pts)

def poly_dist(A, B):
    if sat_overlap(A, B): return 0.0
    a, b = boundary(A), boundary(B)
    d = np.hypot(a[:, None, 0]-b[None, :, 0], a[:, None, 1]-b[None, :, 1])
    return float(d.min())

# ---------- world ----------
WALLS = [rect(0, 4.1, 12.4, 0.2), rect(0, -4.1, 12.4, 0.2), rect(6.1, 0, 0.2, 8), rect(-6.1, 0, 0.2, 8)]

class Mover:
    def __init__(self, cx, cy, w, h, vx, vy, t_start=0.0, lo=None, hi=None, axis=1):
        self.c = np.array([cx, cy], float); self.w, self.h = w, h
        self.v = np.array([vx, vy], float); self.t_start = t_start
        self.lo, self.hi, self.axis = lo, hi, axis
    def step(self, t, dt):
        if t < self.t_start: return
        self.c += self.v*dt
        if self.lo is not None:
            a = self.axis
            if self.c[a] > self.hi and self.v[a] > 0: self.v[a] = -self.v[a]
            if self.c[a] < self.lo and self.v[a] < 0: self.v[a] = -self.v[a]
    def rect(self): return rect(self.c[0], self.c[1], self.w, self.h)

def run(name, statics, movers, stub, start=(0.0, 0.0), yaw=0.0, goal=(5.0, 0.0), T=40.0,
        cfg=None, seed=0, verbose=False):
    cfg = dict(DEF if cfg is None else cfg)
    rng = np.random.default_rng(seed)
    grid, taus = sf.make_grid(cfg), sf.make_taus(cfg)
    tracker = sf.ObstacleTracker(cfg)
    p = np.array(start, float); v = np.zeros(2); prev_out = np.zeros(2)
    dt, t = 0.01, 0.0
    min_clear, overrides, steps_f, max_speed = 1e9, 0, 0, 0.0
    collided, t_goal, next_scan, next_filt = False, None, 0.0, 0.0
    first_override_t = None
    c, s = math.cos(yaw), math.sin(yaw)
    log = []
    v_out = np.zeros(2)
    while t < T:
        for m in movers: m.step(t, dt)
        world = statics + [m.rect() for m in movers]
        if t >= next_scan:
            lid = (p[0] + 0.1*c, p[1] + 0.1*s, yaw)
            r, a0, inc, rmin, rmax = scan(world, lid, rng)
            tracker.update(r, a0, inc, rmin, rmax, lid, t)
            next_scan += 0.1
        if t >= next_filt:
            v_cmd_b = stub(p, yaw, t)
            vb = np.array([c*v[0]+s*v[1], -s*v[0]+c*v[1]])  # world -> body
            obs = tracker.obstacle_points(t, p)
            v_out, info = sf.choose_velocity(cfg, taus, grid, v_cmd_b, prev_out, (p[0], p[1], yaw), vb, obs)
            prev_out = v_out.copy()
            steps_f += 1
            if info['override']:
                overrides += 1
                if first_override_t is None: first_override_t = t
            next_filt += 0.05
        # robot dynamics: body velocity command -> world, accel limited 2 m/s^2
        v_des = np.array([c*v_out[0]-s*v_out[1], s*v_out[0]+c*v_out[1]])
        dv = v_des - v; n = np.linalg.norm(dv)
        if n > 2.0*dt: dv *= 2.0*dt/n
        v = v + dv; p = p + v*dt
        max_speed = max(max_speed, float(np.linalg.norm(v)))
        rp = robot_poly(p[0], p[1], yaw)
        d = None
        if int(t/dt) % 5 == 0:
            d = 1e9
            for r in world:
                gx = max(r[0]-p[0], 0, p[0]-r[2]); gy = max(r[1]-p[1], 0, p[1]-r[3])
                if math.hypot(gx, gy) > 1.2: continue
                d = min(d, poly_dist(rp, rect_poly(r)))
        if d is not None:
            min_clear = min(min_clear, d)
            if d <= 0.0: collided = True
        if goal is not None and t_goal is None and np.hypot(*(p-np.array(goal))) < 0.2:
            t_goal = t
            if stub.__name__ != 'idle': break
        t += dt
    return dict(name=name, collided=collided, min_clear=round(min_clear, 3), overrides=overrides,
                filt_cycles=steps_f, first_override=None if first_override_t is None else round(first_override_t, 1),
                t_goal=None if t_goal is None else round(t_goal, 1), max_speed=round(max_speed, 2),
                final=tuple(np.round(p, 2)))

# ---------- stand-in controllers (they ignore ALL obstacles) ----------
def to_goal(goal, vmax=0.35):
    def stub(p, yaw, t):
        d = np.array(goal) - p; n = np.linalg.norm(d)
        w = d if n < 1e-6 else d/n*min(vmax, 1.5*n)
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([c*w[0]+s*w[1], -s*w[0]+c*w[1]])
    return stub
def through(wps, vmax=0.35):
    state = {'i': 0}
    def stub(p, yaw, t):
        while state['i'] < len(wps)-1 and np.hypot(*(p-np.array(wps[state['i']]))) < 0.25: state['i'] += 1
        return to_goal(wps[state['i']], vmax)(p, yaw, t)
    return stub
def flee_along(vec):
    def stub(p, yaw, t): return np.array(vec, float)
    return stub
def idle(p, yaw, t): return np.zeros(2)


# ---------- scenario groups ----------
def gate(gap, x=3.8):
    h=gap/2; return [rect(x,h+0.7,0.3,1.4), rect(x,-h-0.7,0.3,1.4)]
BASE = WALLS + [rect(2.5,1.5,1,1), rect(3.0,-2.0,0.6,0.6)]

def run_group(which):
    T0 = time.time(); rs = []
    def emit(r):
        rs.append(r)
        print({k: v for k, v in r.items() if k not in ('final', 'filt_cycles')}, flush=True)
    if which=='A':
        for y0 in np.arange(-3.0,1.01,0.5):
            emit(run(f"A y0={y0:+.1f}", WALLS, [Mover(1.5,y0,0.4,0.4,0,0.4,lo=-3,hi=3,axis=1)], to_goal((5,0)), T=25))
    elif which=='B':
        for y0 in (-3.0,-2.5,-2.0,-1.5):
            emit(run(f"B y0={y0}", WALLS, [Mover(0.0,y0,0.4,0.4,0,0.4,lo=-3.5,hi=3.5,axis=1)], flee_along((0.0,0.35)), start=(0.0,-1.0), goal=None, T=12))
    elif which=='C':
        for x0 in (3.0,4.0,5.0):
            emit(run(f"C x0={x0}", WALLS, [Mover(x0,0.0,0.4,0.4,-0.4,0.0,lo=-6,hi=6,axis=0)], to_goal((5.5,0)), T=20, goal=(5.5,0)))
    elif which=='D':
        for y0 in (-3.0,-2.5):
            emit(run(f"D y0={y0}", WALLS, [Mover(1.5,y0,0.4,0.4,0,0.4,lo=-3.5,hi=3.5,axis=1)], idle, start=(1.5,-1.0), goal=None, T=14))
    elif which=='E':
        for y0 in np.arange(-3.0,0.51,0.5):
            emit(run(f"E y0={y0:+.1f}", WALLS, [Mover(1.5,y0,0.4,0.4,0,0.5,lo=-3.5,hi=3.5,axis=1)], to_goal((5,0)), T=25))
    elif which=='F':
        for y1 in (-3.0,-2.0,-1.0):
            for y2 in (3.0,2.0,1.0):
                mv=[Mover(1.5,y1,0.4,0.4,0,0.4,lo=-3,hi=3,axis=1), Mover(0.6,y2,0.4,0.4,0,-0.3,lo=-3,hi=3,axis=1)]
                emit(run(f"F y1={y1:+.0f} y2={y2:+.0f}", BASE+gate(0.8), mv, through([(3.0,0),(5.0,0)]), T=40, goal=(5.0,0)))
    elif which=='G':
        emit(run("G gate 0.85 static", BASE+gate(0.85), [], through([(3.0,0),(5.0,0)]), T=30, goal=(5.0,0)))
    elif which=='H':
        emit(run("H gap0.85 yaw0.5", BASE+gate(0.85), [], through([(3.0,0),(5.0,0)]), yaw=0.5, T=30, goal=(5.0,0)))
        emit(run("H gap0.60 yaw0.5 (must hold back)", BASE+gate(0.60), [], through([(3.0,0),(5.0,0)]), yaw=0.5, T=30, goal=(5.0,0)))
    elif which=='I':
        emit(run("I static block ignored by stub", WALLS+[rect(4.0,0,0.5,0.5)], [], to_goal((5,0)), T=30, goal=(5,0)))
    elif which=='J':
        for y0 in (-2.5,-2.0,-1.5,-1.0):
            for seed in range(3):
                emit(run(f"J y0={y0} s{seed}", WALLS, [Mover(1.5,y0,0.4,0.4,0,0.4,lo=-3,hi=3,axis=1)], to_goal((5,0)), T=25, seed=seed))
    print(f"{which}: collisions {sum(r['collided'] for r in rs)} of {len(rs)} | worst true clearance "
          f"{min(r['min_clear'] for r in rs)} | reached goal {sum(r['t_goal'] is not None for r in rs)} | {time.time()-T0:.0f}s", flush=True)


if __name__ == '__main__':
    arg = sys.argv[1] if len(sys.argv) > 1 else 'all'
    for g in ('ABCDEFGHIJ' if arg == 'all' else arg):
        run_group(g)