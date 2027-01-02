#!/usr/bin/env python3
"""Generate the toy city: world SDF, textures, map, shelf list and vehicle lanes - all from one spec, so they
cannot drift apart - and check the layout.

    python3 make_city.py <package_dir>        # writes worlds/city_world.sdf, models/mecanum_city/textures/*,
                                              #        maps/city.{pgm,yaml}, config/shelves.yaml, config/city_lanes.yaml

Checks: no overlapping obstacles; every shelf's dock zone is free; each moving vehicle's whole sweep is clear;
the spawn point is free; and (on the map inflated by the robot radius) the spawn can REACH every shelf's survey
and pre-dock pose. Everything with a collision is what the LiDAR and the map see; the rest is decoration.
Edit the lists below to change the city.
"""
import math, os, sys
import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import city_textures as ct
import make_map as mm

# ------------------------------------------------------------------ layout spec (metres, map frame)
X0, X1, Y0, Y1 = -9.0, 9.0, -6.0, 6.0            # inner faces of the brick wall
WALL_T, WALL_H = 0.30, 2.6
# name, x0, x1, y0, y1, height, base colour, trim colour, front direction (0:+x 90:+y 180:-x 270:-y)
BUILDINGS = [
    ('t1', -8.6, -5.9, 4.6, 5.6, 1.9, (232, 220, 190), (110, 96, 84), 270), ('t2', -3.2, -0.4, 4.6, 5.6, 2.3, (196, 120, 92), (240, 232, 220), 270),
    ('t3', 0.4, 3.1, 4.6, 5.6, 1.7, (214, 178, 86), (96, 84, 70), 270), ('t4', 5.9, 8.6, 4.6, 5.6, 2.1, (150, 176, 150), (240, 240, 236), 270),
    ('b1', -8.6, -5.9, -5.6, -4.6, 2.0, (120, 140, 165), (235, 235, 240), 90), ('b2', -3.2, -0.4, -5.6, -4.6, 1.8, (232, 220, 190), (150, 90, 70), 90),
    ('b3', 0.4, 3.1, -5.6, -4.6, 2.4, (170, 84, 70), (236, 226, 210), 90), ('b4', 5.9, 8.6, -5.6, -4.6, 1.9, (205, 208, 212), (90, 96, 108), 90),
    ('l1', -8.6, -6.0, -1.8, 1.8, 2.5, (214, 178, 86), (120, 90, 60), 0), ('r1', 6.0, 8.6, -1.8, 1.8, 2.2, (120, 140, 165), (235, 235, 240), 180)]
# name, x, y, yaw_deg, dock_normal_deg (outward normal of the face to dock to)
SHELVES = [('shelf_a', -2.2, 1.5, 0, -90), ('shelf_b', 2.7, -0.1, 90, 180), ('shelf_c', 0.2, -1.45, -30, 60)]
SHELF_W, SHELF_D, SHELF_H = 1.2, 0.4, 0.6
PLANTERS = [(3.3, 1.0), (3.3, -1.0), (-3.3, -0.9)]
BENCHES = [('bench_1', 0.0, 1.75, 0), ('bench_2', -1.3, -1.8, 0)]
LIGHTS = [(-3.3, 1.7, 0), (3.3, 1.7, 180), (-3.3, -1.7, 0), (3.3, -1.7, 180), (-5.7, 4.3, 0), (5.7, 4.3, 180), (-5.7, -4.3, 0), (5.7, -4.3, 180)]
CONES = [(3.8, -2.1), (4.0, -2.1), (4.2, -2.1), (4.4, -2.1), (4.6, -2.1)]
# parked vehicles: name, kind (car|van), x, y, yaw_deg, colour
PARKED = [('car_p1', 'car', -7.4, 4.3, 0, (190, 40, 40)), ('van_p2', 'van', 1.8, 4.3, 0, (235, 235, 235)), ('car_p3', 'car', 7.4, 4.3, 180, (40, 90, 190)),
          ('car_p4', 'car', -1.8, -4.3, 180, (230, 190, 40)), ('van_p5', 'van', 7.2, -4.3, 0, (120, 125, 130)), ('car_p6', 'car', -7.4, -4.3, 0, (50, 150, 80))]
# moving vehicles: name, axis ('x'|'y'), fixed coordinate, start, end, speed, colour   (lanes never cross one another)
LANES = [('car_m1', 'x', 2.5, -3.2, 3.2, 0.40, (200, 50, 50)), ('car_m2', 'x', 3.5, 3.2, -3.2, 0.30, (240, 240, 240)),
         ('car_m3', 'y', 4.0, -1.3, 1.3, 0.35, (50, 100, 200)), ('car_m4', 'y', -5.0, 1.3, -1.3, 0.25, (230, 195, 50)),
         ('car_m5', 'x', -3.5, -3.2, 3.2, 0.30, (60, 160, 90))]
CAR = {'car': (0.90, 0.44, 0.14, 0.11), 'van': (1.20, 0.50, 0.26, 0.12)}      # length, width, body height, cabin height
TEX = '.'
ROBOT_R = 0.35                                                                  # costmap radius + a little

# ------------------------------------------------------------------ geometry helpers
def rectpoly(cx, cy, w, h, yaw=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(cx + c * x - s * y, cy + s * x + c * y) for x, y in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))]

def circpoly(cx, cy, r):
    return [(cx + r * math.cos(t), cy + r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 20, endpoint=False)]

def sat(A, B):
    for P in (A, B):
        for i in range(len(P)):
            p1, p2 = P[i], P[(i + 1) % len(P)]; ax = (-(p2[1] - p1[1]), p2[0] - p1[0])
            pa = [ax[0] * p[0] + ax[1] * p[1] for p in A]; pb = [ax[0] * p[0] + ax[1] * p[1] for p in B]
            if max(pa) < min(pb) or max(pb) < min(pa): return False
    return True

def car_dims(kind): return CAR[kind][0], CAR[kind][1]

def statics():
    """(name, polygon) of every static collision, for the checks."""
    out = []
    for n, x0, x1, y0, y1, h, *_ in BUILDINGS: out.append((n, rectpoly((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)))
    for n, x, y, yaw, _ in SHELVES: out.append((n, rectpoly(x, y, SHELF_W, SHELF_D, math.radians(yaw))))
    for i, (x, y) in enumerate(PLANTERS): out.append((f'planter_{i}', circpoly(x, y, 0.28)))
    for n, x, y, yaw in BENCHES: out.append((n, rectpoly(x, y, 0.9, 0.3, math.radians(yaw))))
    for i, (x, y, _) in enumerate(LIGHTS): out.append((f'light_{i}', circpoly(x, y, 0.04)))
    for i, (x, y) in enumerate(CONES): out.append((f'cone_{i}', circpoly(x, y, 0.07)))
    for n, k, x, y, yaw, _ in PARKED:
        L, W = car_dims(k); out.append((n, rectpoly(x, y, L, W, math.radians(yaw))))
    return out

def check():
    problems, S = [], statics()
    for i in range(len(S)):
        for j in range(i + 1, len(S)):
            if sat(S[i][1], S[j][1]): problems.append(f"overlap: {S[i][0]} / {S[j][0]}")
    for n, x, y, yaw, nd in SHELVES:
        nv = np.array([math.cos(math.radians(nd)), math.sin(math.radians(nd))]); zc = np.array([x, y]) + nv * (SHELF_D / 2 + 0.7)
        zone = rectpoly(zc[0], zc[1], 1.8, 1.4, math.radians(nd) + math.pi / 2)
        for sn, sp in S:
            if sn != n and sat(zone, sp): problems.append(f"dock zone of {n} blocked by {sn}")
    for n, ax, fx, a, b, sp, _ in LANES:
        for u in np.linspace(a, b, 160):
            c = (u, fx) if ax == 'x' else (fx, u)
            bp = rectpoly(c[0], c[1], 0.9, 0.44) if ax == 'x' else rectpoly(c[0], c[1], 0.44, 0.9)
            hit = next((sn for sn, spoly in S if sat(bp, spoly)), None)
            if hit: problems.append(f"{n} sweeps into {hit} near {tuple(round(float(v), 2) for v in c)}"); break
    for i, A in enumerate(LANES):
        for B in LANES[i + 1:]:
            def box(L):
                n, ax, fx, a, b, *_ = L; lo, hi = min(a, b) - 0.5, max(a, b) + 0.5
                return rectpoly((lo + hi) / 2, fx, hi - lo, 0.5) if ax == 'x' else rectpoly(fx, (lo + hi) / 2, 0.5, hi - lo)
            if sat(box(A), box(B)): problems.append(f"lanes {A[0]} and {B[0]} cross")
    for sn, sp in S:
        if sat(rectpoly(0, 0, 0.8, 0.8), sp): problems.append(f"spawn area blocked by {sn}")
    return problems

def reachability(img, bounds):
    """BFS on the map inflated by the robot radius: can the spawn reach every survey / pre-dock pose?"""
    x0, y0, x1, y1 = bounds
    free = img != 0
    dist = ndimage.distance_transform_edt(img != 0) * mm.RES
    ok = dist >= ROBOT_R
    cell = lambda x, y: (int((y1 - y) / mm.RES), int((x - x0) / mm.RES))
    lab, _ = ndimage.label(ok)
    sp = lab[cell(0, 0)]
    msgs = []
    for n, x, y, yaw, nd in SHELVES:
        nv = np.array([math.cos(math.radians(nd)), math.sin(math.radians(nd))])
        for tag, d in (('survey', SHELF_D / 2 + 1.3), ('pre-dock', SHELF_D / 2 + 0.05 + 0.2 + 0.75)):
            p = np.array([x, y]) + nv * d
            r, c = cell(*p)
            if sp == 0 or lab[r, c] != sp: msgs.append(f"{n} {tag} pose ({p[0]:.2f}, {p[1]:.2f}) NOT reachable from the spawn")
    for ix in (-4.5, 4.5):
        for iy in (-3.0, 3.0):
            r, c = cell(ix, iy)
            if lab[r, c] != sp: msgs.append(f"intersection ({ix}, {iy}) not reachable")
    return msgs

# ------------------------------------------------------------------ SDF emission
def col(c): return f"{c[0] / 255:.3f} {c[1] / 255:.3f} {c[2] / 255:.3f} 1"

def mat(rgb, tex=None, emissive=None, rough=0.85):
    s = f"<material><ambient>{col(rgb)}</ambient><diffuse>{col(rgb)}</diffuse><specular>0.1 0.1 0.1 1</specular>"
    if emissive: s += f"<emissive>{col(emissive)}</emissive>"
    if tex: s += f"<pbr><metal><albedo_map>model://mecanum_city/textures/{tex}</albedo_map><roughness>{rough}</roughness><metalness>0.0</metalness></metal></pbr>"
    return s + "</material>"

_n = [0]
def vis(geom, x, y, z, rgb, yaw=0.0, roll=0.0, tex=None, emissive=None):
    _n[0] += 1
    return f'<visual name="v{_n[0]}"><pose>{x:.4f} {y:.4f} {z:.4f} {roll:.4f} 0 {yaw:.4f}</pose><geometry>{geom}</geometry>{mat(rgb, tex, emissive)}</visual>'

def box(sx, sy, sz): return f"<box><size>{sx:.4f} {sy:.4f} {sz:.4f}</size></box>"
def cyl(r, h): return f"<cylinder><radius>{r:.4f}</radius><length>{h:.4f}</length></cylinder>"
def sph(r): return f"<sphere><radius>{r:.4f}</radius></sphere>"
def ccol(geom, x=0.0, y=0.0, z=0.0, yaw=0.0): return f'<collision name="c"><pose>{x:.4f} {y:.4f} {z:.4f} 0 0 {yaw:.4f}</pose><geometry>{geom}</geometry></collision>'

def model(name, x, y, yaw, visuals, collisions, static=True, driver=False):
    link = "<link name=\"l\">" + ("" if static else "<gravity>false</gravity><inertial><mass>10</mass><inertia><ixx>0.667</ixx><iyy>0.667</iyy><izz>0.267</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>") + "".join(collisions) + "".join(visuals) + "</link>"
    plug = '<plugin filename="ignition-gazebo-velocity-control-system" name="ignition::gazebo::systems::VelocityControl"/>' if driver else ""
    return f'    <model name="{name}">{"<static>true</static>" if static else ""}<pose>{x:.4f} {y:.4f} 0 0 0 {yaw:.5f}</pose>{link}{plug}</model>\n'

def rot(px, py, yaw): c, s = math.cos(yaw), math.sin(yaw); return c * px - s * py, s * px + c * py

def car_parts(kind, rgb, yaw):
    """Vehicle visuals + collision in the model frame, rotated by `yaw` (so moving cars keep the model yaw at 0)."""
    L, W, hb, hc = CAR[kind]
    V = []
    def part(g, px, py, z, c, roll=0.0, emissive=None):
        qx, qy = rot(px, py, yaw); V.append(vis(g, qx, qy, z, c, yaw=yaw, roll=roll, emissive=emissive))
    dark, glass = (40, 40, 44), (35, 50, 65)
    part(box(L, W, hb), 0, 0, 0.06 + hb / 2, rgb)
    cl = L * (0.50 if kind == 'car' else 0.80)
    part(box(cl, W - 0.06, hc), -L * 0.05 if kind == 'car' else L * 0.05, 0, 0.06 + hb + hc / 2, tuple(min(255, int(v * 1.08)) for v in rgb))
    part(box(cl * 0.72, W - 0.045, hc * 0.62), -L * 0.05 if kind == 'car' else L * 0.05, 0, 0.06 + hb + hc * 0.5, glass)
    for sx in (-0.3, 0.3) if kind == 'car' else (-0.4, 0.4):
        for sy in (-W / 2 + 0.01, W / 2 - 0.01):
            part(cyl(0.06, 0.05), sx * L / 0.9 * 0.9, sy, 0.06, dark, roll=math.pi / 2)
    for sy in (-W / 2 + 0.07, W / 2 - 0.07):
        part(box(0.02, 0.07, 0.03), L / 2, sy, 0.06 + hb * 0.7, (255, 250, 220), emissive=(255, 245, 200))
        part(box(0.02, 0.07, 0.03), -L / 2, sy, 0.06 + hb * 0.7, (190, 20, 20), emissive=(120, 10, 10))
    part(box(0.03, W, 0.04), L / 2, 0, 0.07, dark); part(box(0.03, W, 0.04), -L / 2, 0, 0.07, dark)
    cx, cy = abs(math.cos(yaw)) * L + abs(math.sin(yaw)) * W, abs(math.sin(yaw)) * L + abs(math.cos(yaw)) * W
    return V, ccol(box(cx, cy, 0.30), 0, 0, 0.15)

def stable(n): return sum((i + 1) * ord(c) for i, c in enumerate(n))


def building(b):
    n, x0, x1, y0, y1, h, base, trim, front = b
    w, d, cx, cy = x1 - x0, y1 - y0, (x0 + x1) / 2, (y0 + y1) / 2
    ct.facade(f'{TEX}/f_{n}_a.png', w, h, base, trim, seed=stable(n) % 97)
    ct.facade(f'{TEX}/f_{n}_b.png', d, h, base, trim, seed=stable(n) % 89 + 3)
    V = [vis(box(w - 0.02, d - 0.02, h), 0, 0, h / 2, base)]
    for sy, tex in ((d / 2 - 0.005, f'f_{n}_a.png'), (-d / 2 + 0.005, f'f_{n}_a.png')):
        V.append(vis(box(w, 0.01, h), 0, sy, h / 2, base, tex=tex))
    for sx, tex in ((w / 2 - 0.005, f'f_{n}_b.png'), (-w / 2 + 0.005, f'f_{n}_b.png')):
        V.append(vis(box(0.01, d, h), sx, 0, h / 2, base, tex=tex))
    V.append(vis(box(w + 0.08, d + 0.08, 0.06), 0, 0, h + 0.03, (72, 72, 78)))                      # roof slab
    rng = np.random.default_rng(stable(n) % 1000)
    for k in range(2):
        V.append(vis(box(0.30, 0.25, 0.16), float(rng.uniform(-w / 2 + 0.3, w / 2 - 0.3)), float(rng.uniform(-d / 4, d / 4)), h + 0.14, (150, 152, 156)))   # rooftop units
    fx, fy = math.cos(math.radians(front)), math.sin(math.radians(front))                          # door + awning on the street side
    off = (w if abs(fx) > 0.5 else d) * 0.0
    if abs(fx) < 0.5:
        V.append(vis(box(0.30, 0.012, 0.42), 0.2, fy * (d / 2 + 0.002), 0.21, (96, 58, 40)))
        V.append(vis(box(0.60, 0.20, 0.03), 0.2, fy * (d / 2 + 0.10), 0.56, (200, 70, 60)))
    else:
        V.append(vis(box(0.012, 0.30, 0.42), fx * (w / 2 + 0.002), 0.2, 0.21, (96, 58, 40)))
        V.append(vis(box(0.20, 0.60, 0.03), fx * (w / 2 + 0.10), 0.2, 0.56, (200, 70, 60)))
    return model(n, cx, cy, 0.0, V, [ccol(box(w, d, h), 0, 0, h / 2)])

def shelf(n, x, y, yaw):
    steel, dark = (108, 124, 140), (64, 74, 86)
    V = [vis(box(SHELF_W, SHELF_D, 0.56), 0, 0, 0.30, steel), vis(box(SHELF_W, SHELF_D, 0.02), 0, 0, 0.01, (40, 40, 44)),
         vis(box(SHELF_W + 0.02, SHELF_D + 0.02, 0.02), 0, 0, 0.61, (190, 194, 198))]
    for z in (0.22, 0.36, 0.50):
        for sy in (SHELF_D / 2 + 0.003, -SHELF_D / 2 - 0.003):
            V.append(vis(box(SHELF_W - 0.04, 0.006, 0.025), 0, sy, z, dark))
    for sy in (SHELF_D / 2 + 0.004, -SHELF_D / 2 - 0.004):
        V.append(vis(box(0.30, 0.008, 0.07), -0.36, sy, 0.45, (240, 200, 40)))                     # hazard label
    blocks = [(-0.46, 0.0, 0.09, (210, 50, 50), 0.2), (-0.30, 0.02, 0.09, (60, 120, 210), -0.3), (-0.14, -0.02, 0.09, (240, 200, 50), 0.1),
              (0.04, 0.0, 0.09, (70, 170, 90), 0.4), (0.20, 0.03, 0.09, (230, 130, 40), -0.2), (0.38, -0.01, 0.09, (150, 80, 190), 0.3),
              (-0.30, 0.02, 0.09, (240, 240, 240), 0.5), (0.04, 0.0, 0.09, (210, 50, 50), 0.1)]
    for i, (bx, by, s, c, by_yaw) in enumerate(blocks):
        V.append(vis(box(s, s, s), bx, by, 0.62 + s / 2 + (s if i >= 6 else 0), c, yaw=by_yaw))
    return model(n, x, y, math.radians(yaw), V, [ccol(box(SHELF_W, SHELF_D, SHELF_H), 0, 0, SHELF_H / 2)])

def streetlight(i, x, y, face):
    a = math.radians(face); ax, ay = math.cos(a) * 0.15, math.sin(a) * 0.15
    V = [vis(cyl(0.07, 0.03), 0, 0, 0.015, (50, 50, 54)), vis(cyl(0.03, 1.3), 0, 0, 0.68, (70, 74, 80)), vis(box(0.30, 0.03, 0.03), ax, ay, 1.33, (70, 74, 80), yaw=a),
         vis(box(0.14, 0.07, 0.03), 2 * ax, 2 * ay, 1.30, (255, 236, 170), yaw=a, emissive=(255, 226, 150))]
    return model(f'streetlight_{i}', x, y, 0.0, V, [ccol(cyl(0.04, 1.3), 0, 0, 0.65)])

def render_world():
    out = []
    # walls: brick with a concrete cap, thick enough to read as "tall brick wall"
    for n, cx, cy, w, h, tex in (('wall_north', 0, Y1 + WALL_T / 2, X1 - X0 + 2 * WALL_T, WALL_T, 'brick_ns.png'), ('wall_south', 0, Y0 - WALL_T / 2, X1 - X0 + 2 * WALL_T, WALL_T, 'brick_ns.png'),
                                 ('wall_east', X1 + WALL_T / 2, 0, WALL_T, Y1 - Y0, 'brick_ew.png'), ('wall_west', X0 - WALL_T / 2, 0, WALL_T, Y1 - Y0, 'brick_ew.png')):
        V = [vis(box(w, h, WALL_H), 0, 0, WALL_H / 2, (158, 74, 56), tex=tex), vis(box(w + 0.04, h + 0.06, 0.07), 0, 0, WALL_H + 0.035, (150, 150, 146))]
        out.append(model(n, cx, cy, 0.0, V, [ccol(box(w, h, WALL_H), 0, 0, WALL_H / 2)]))
    out += [building(b) for b in BUILDINGS]
    out += [shelf(n, x, y, yaw) for n, x, y, yaw, _ in SHELVES]
    for i, (x, y) in enumerate(PLANTERS):
        out.append(model(f'planter_{i}', x, y, 0, [vis(cyl(0.28, 0.30), 0, 0, 0.15, (160, 92, 70)), vis(cyl(0.25, 0.02), 0, 0, 0.31, (74, 52, 38)),
                                                    vis(sph(0.22), 0, 0, 0.55, (58, 130, 62)), vis(sph(0.16), 0.09, 0.05, 0.78, (72, 150, 72))], [ccol(cyl(0.28, 0.30), 0, 0, 0.15)]))
    for n, x, y, yaw in BENCHES:
        out.append(model(n, x, y, math.radians(yaw), [vis(box(0.9, 0.3, 0.36), 0, 0, 0.18, (96, 98, 102)), vis(box(0.92, 0.32, 0.04), 0, 0, 0.38, (150, 100, 60))],
                         [ccol(box(0.9, 0.3, 0.40), 0, 0, 0.20)]))
    out += [streetlight(i, x, y, f) for i, (x, y, f) in enumerate(LIGHTS)]
    for i, (x, y) in enumerate(CONES):
        out.append(model(f'cone_{i}', x, y, 0, [vis(cyl(0.07, 0.28), 0, 0, 0.14, (240, 110, 30)), vis(cyl(0.073, 0.05), 0, 0, 0.17, (240, 240, 240))], [ccol(cyl(0.07, 0.28), 0, 0, 0.14)]))
    for n, k, x, y, yaw, c in PARKED:
        V, C = car_parts(k, c, 0.0)
        out.append(model(n, x, y, math.radians(yaw), V, [C]))
    for n, ax, fx, a, b, sp, c in LANES:
        yaw = (0.0 if ax == 'x' else math.pi / 2) + (math.pi if b < a else 0.0)
        V, C = car_parts('car', c, yaw)                      # model yaw stays 0: velocity commands are unambiguous
        px, py = (a, fx) if ax == 'x' else (fx, a)
        out.append(model(n, px, py, 0.0, V, [C], static=False, driver=True))
    return "".join(out)

HEAD = '''<?xml version="1.0"?>
<sdf version="1.8">
  <!-- Toy city generated by tools/make_city.py: roads, 10 buildings, 3 shelves with blocks, parked and moving vehicles,
       street lights, a brick wall all round. World name stays obstacle_world so the bridge topics do not change.
       Textures are looked up as model://mecanum_city/textures/... (sim.launch.py adds models/ to IGN_GAZEBO_RESOURCE_PATH). -->
  <world name="obstacle_world">
    <physics name="1ms" type="dart"><max_step_size>0.002</max_step_size><real_time_factor>1.0</real_time_factor></physics>
    <plugin filename="ignition-gazebo-physics-system" name="ignition::gazebo::systems::Physics"/>
    <plugin filename="ignition-gazebo-user-commands-system" name="ignition::gazebo::systems::UserCommands"/>
    <plugin filename="ignition-gazebo-scene-broadcaster-system" name="ignition::gazebo::systems::SceneBroadcaster"/>
    <plugin filename="ignition-gazebo-sensors-system" name="ignition::gazebo::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
    <plugin filename="ignition-gazebo-imu-system" name="ignition::gazebo::systems::Imu"/>
    <scene><ambient>0.55 0.55 0.58 1</ambient><background>0.55 0.72 0.92 1</background><shadows>true</shadows></scene>
    <light type="directional" name="sun"><cast_shadows>true</cast_shadows><pose>0 0 10 0 0 0</pose><diffuse>0.95 0.93 0.85 1</diffuse><specular>0.3 0.3 0.3 1</specular><direction>-0.4 0.25 -0.9</direction></light>
    <light type="directional" name="fill"><cast_shadows>false</cast_shadows><pose>0 0 10 0 0 0</pose><diffuse>0.25 0.27 0.32 1</diffuse><specular>0 0 0 1</specular><direction>0.5 -0.3 -0.8</direction></light>
    <model name="ground"><static>true</static><link name="link">
      <collision name="c"><geometry><plane><normal>0 0 1</normal><size>60 60</size></plane></geometry><surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface></collision>
      <visual name="outside"><pose>0 0 -0.05 0 0 0</pose><geometry><plane><normal>0 0 1</normal><size>60 60</size></plane></geometry><material><ambient>0.35 0.45 0.3 1</ambient><diffuse>0.35 0.45 0.3 1</diffuse></material></visual>
      <visual name="city"><pose>0 0 0.001 0 0 0</pose><geometry><plane><normal>0 0 1</normal><size>18.6 12.6</size></plane></geometry>
        <material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse><pbr><metal><albedo_map>model://mecanum_city/textures/ground.png</albedo_map><roughness>0.95</roughness><metalness>0.0</metalness></metal></pbr></material></visual>
    </link></model>
'''

if __name__ == '__main__':
    pkg = sys.argv[1]
    TEX = os.path.join(pkg, 'models', 'mecanum_city', 'textures')
    globals()['TEX'] = TEX
    problems = check()
    print("layout check:", problems if problems else "OK (no overlaps, dock zones free, vehicle sweeps clear, lanes do not cross, spawn free)")
    if problems: sys.exit(1)
    os.makedirs(TEX, exist_ok=True)
    ct.brick(f'{TEX}/brick_ns.png', 18.6, WALL_H, seed=1); ct.brick(f'{TEX}/brick_ew.png', 12.0, WALL_H, seed=2); ct.asphalt_ground(f'{TEX}/ground.png')
    world = HEAD + render_world() + "  </world>\n</sdf>\n"
    os.makedirs(f'{pkg}/worlds', exist_ok=True); open(f'{pkg}/worlds/city_world.sdf', 'w').write(world)
    for d in ('maps', 'config'): os.makedirs(f'{pkg}/{d}', exist_ok=True)
    img, bounds = mm.rasterise(mm.load(f'{pkg}/worlds/city_world.sdf'))
    mm.write(img, bounds, f'{pkg}/maps/city')
    msgs = reachability(img, bounds)
    print("reachability on the inflated map:", msgs if msgs else "OK (spawn reaches every survey pose, pre-dock pose and intersection)")
    rough = {'shelf_a': (0.1, -0.1, 5), 'shelf_b': (-0.1, 0.1, -8), 'shelf_c': (0.1, 0.1, 10)}      # deliberately rough
    with open(f'{pkg}/config/shelves.yaml', 'w') as f:
        f.write("# Rough shelf positions (m, map frame) and the side to dock to. Only approximate (~0.3 m, ~40 deg) is needed:\n"
                "# the robot MEASURES the real face from the LiDAR before docking. dock_normal_deg is the OUTWARD normal of the\n"
                "# wanted face (from the shelf into the free space where the robot parks); omit it to use the side the robot approaches from.\n"
                "defaults:\n  approach_dist: 1.5\n  search_radius: 1.0\nshelves:\n")
        for n, x, y, yaw, nd in SHELVES:
            dx, dy, dn = rough[n]; f.write(f"  {n}: {{x: {x + dx:.2f}, y: {y + dy:.2f}, dock_normal_deg: {nd + dn:.1f}}}\n")
    with open(f'{pkg}/config/city_lanes.yaml', 'w') as f:
        f.write("# Moving vehicles (generated by tools/make_city.py): the car starts at `start` and sweeps to `end` and back.\nlanes:\n")
        for n, ax, fx, a, b, sp, _ in LANES:
            f.write(f"  - {{name: {n}, along_x: {str(ax == 'x').lower()}, direction: {1.0 if b > a else -1.0}, speed: {sp}, half_range: {abs(b - a) / 2:.3f}}}\n")
    print(f"wrote worlds/city_world.sdf ({len(world) // 1024} KB), maps/city.*, textures, config/shelves.yaml, config/city_lanes.yaml")