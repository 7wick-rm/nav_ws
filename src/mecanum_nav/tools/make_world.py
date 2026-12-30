#!/usr/bin/env python3
"""Generate worlds/warehouse_world.sdf and run layout checks: no overlaps, every shelf's dock zone free,
moving boxes never touch anything along their whole sweep, spawn area free.

    python3 make_world.py ../worlds/warehouse_world.sdf     # then: python3 make_map.py ../worlds/warehouse_world.sdf ../maps/warehouse

Edit SHELVES / STATIC / LANES below. Shelf: (name, x, y, yaw_deg, dock_normal_deg). Lane: moving box name,
axis ('x' or 'y'), fixed coordinate, start, end, speed (m/s); the box starts at `start` and sweeps to `end`.
"""
import math, sys
import numpy as np

SHELVES = [('shelf_a', 4.4, 2.9, 0, -90), ('shelf_b', -4.7, 0.6, 90, 0), ('shelf_c', 1.0, -2.9, 30, 120)]
STATIC = [  # kind, name, x, y, w (box) or r (cylinder), h, yaw_deg, height, rgb
    ('box', 'box_1', 2.5, 1.5, 1, 1, 0, 1.0, (0.8, 0.4, 0.1)), ('cyl', 'cylinder_1', -2.5, -1.5, 0.4, 0, 0, 1.0, (0.2, 0.7, 0.3)),
    ('box', 'box_2', -1.0, 2.5, 0.6, 2, math.degrees(0.5), 1.0, (0.6, 0.2, 0.6)), ('cyl', 'pillar_1', 3.0, -2.0, 0.3, 0, 0, 1.0, (0.2, 0.5, 0.8)),
    ('box', 'barrier_1', -3.8, -2.8, 2.5, 0.2, 0, 1.0, (0.8, 0.7, 0.2)),
    ('box', 'crate_1', -1.8, 0.2, 0.6, 0.6, 0, 0.6, (0.7, 0.5, 0.3)), ('box', 'crate_2', 0.2, -0.9, 0.5, 0.5, 0, 0.5, (0.7, 0.5, 0.3)),
    ('box', 'crate_3', 3.2, 0.4, 0.5, 0.8, math.degrees(0.3), 0.6, (0.7, 0.5, 0.3)), ('cyl', 'column_1', -4.6, -1.2, 0.25, 0, 0, 1.2, (0.6, 0.6, 0.7)),
    ('cyl', 'drum_1', 5.2, -1.0, 0.3, 0, 0, 0.8, (0.2, 0.4, 0.7)), ('box', 'partition', -3.6, 3.5, 1.6, 0.2, 0, 1.0, (0.6, 0.6, 0.55))]
LANES = [('dyn_box1', 'y', -0.6, -3.2, 1.2, 0.40), ('dyn_box2', 'y', 2.2, 0.7, -3.2, 0.30),
         ('dyn_box3', 'x', 0.95, -3.0, 1.6, 0.35), ('dyn_box4', 'y', 4.0, -3.4, 0.6, 0.25)]
WALLS = [('wall_north', 0, 4.1, 12.4, 0.2), ('wall_south', 0, -4.1, 12.4, 0.2), ('wall_east', 6.1, 0, 0.2, 8), ('wall_west', -6.1, 0, 0.2, 8)]
SHELF_W, SHELF_D, SHELF_H = 1.2, 0.4, 0.6


def col(c): return f"{c[0]} {c[1]} {c[2]} 1"
def rectpoly(cx, cy, w, h, yaw=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(cx + c * x - s * y, cy + s * x + c * y) for x, y in ((-w/2, -h/2), (w/2, -h/2), (w/2, h/2), (-w/2, h/2))]
def poly(o):
    kind, name, x, y, a, b, yaw, hz, rgb = o
    if kind == 'cyl': return [(x + a * math.cos(t), y + a * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
    return rectpoly(x, y, a, b, math.radians(yaw))
def sat(A, B):
    for P in (A, B):
        for i in range(len(P)):
            p1, p2 = P[i], P[(i + 1) % len(P)]; ax = (-(p2[1] - p1[1]), p2[0] - p1[0])
            pa = [ax[0] * p[0] + ax[1] * p[1] for p in A]; pb = [ax[0] * p[0] + ax[1] * p[1] for p in B]
            if max(pa) < min(pb) or max(pb) < min(pa): return False
    return True


def all_static():
    out = [('box', n, x, y, SHELF_W, SHELF_D, yaw, SHELF_H, (0.55, 0.35, 0.2)) for n, x, y, yaw, _ in SHELVES]
    return out + STATIC


def check():
    problems, S = [], all_static()
    for i in range(len(S)):
        for j in range(i + 1, len(S)):
            if sat(poly(S[i]), poly(S[j])): problems.append(f"overlap: {S[i][1]} / {S[j][1]}")
    for n, x, y, yaw, nd in SHELVES:
        nv = np.array([math.cos(math.radians(nd)), math.sin(math.radians(nd))]); fc = np.array([x, y]) + nv * SHELF_D / 2
        zc = fc + nv * 0.7; zone = rectpoly(zc[0], zc[1], 1.8, 1.4, math.radians(nd) + math.pi / 2)
        for s in S:
            if s[1] != n and sat(zone, poly(s)): problems.append(f"dock zone of {n} blocked by {s[1]}")
    for name, axis, fixed, a, b, sp in LANES:
        for u in np.linspace(a, b, 200):
            c = (fixed, u) if axis == 'y' else (u, fixed)
            bp = rectpoly(c[0], c[1], 0.4, 0.4)
            hit = next((s[1] for s in S if sat(bp, poly(s))), None)
            if hit: problems.append(f"{name} sweep hits {hit} near {tuple(round(float(v), 2) for v in c)}"); break
            if abs(c[0]) > 5.7 or abs(c[1]) > 3.7: problems.append(f"{name} leaves the room"); break
    for s in S:
        if sat(rectpoly(0, 0, 0.8, 0.8), poly(s)): problems.append(f"spawn area blocked by {s[1]}")
    return problems


def model(o):
    kind, name, x, y, a, b, yaw, hz, rgb = o
    g = f'<box><size>{a} {b} {hz}</size></box>' if kind == 'box' else f'<cylinder><radius>{a}</radius><length>{hz}</length></cylinder>'
    return f'''    <model name="{name}">
      <static>true</static><pose>{x} {y} {hz/2} 0 0 {math.radians(yaw):.6f}</pose>
      <link name="l">
        <collision name="c"><geometry>{g}</geometry></collision>
        <visual name="v"><geometry>{g}</geometry>
          <material><ambient>{col(rgb)}</ambient><diffuse>{col(rgb)}</diffuse></material></visual>
      </link>
    </model>
'''


def blocks(n, x, y, yaw):
    yr, s = math.radians(yaw), ""
    for i, (du, c) in enumerate(((-0.35, (0.9, 0.2, 0.2)), (0.0, (0.2, 0.7, 0.2)), (0.35, (0.2, 0.3, 0.9)))):
        s += f'''    <model name="{n}_block_{i+1}">
      <static>true</static><pose>{x + du * math.cos(yr):.3f} {y + du * math.sin(yr):.3f} 0.64 0 0 {yr:.6f}</pose>
      <link name="l"><visual name="v"><geometry><box><size>0.08 0.08 0.08</size></box></geometry>
        <material><ambient>{col(c)}</ambient><diffuse>{col(c)}</diffuse></material></visual></link>
    </model>
'''
    return s


def dyn(name, x, y, rgb):
    return f'''    <model name="{name}">
      <pose>{x} {y} 0.4 0 0 0</pose>
      <link name="l">
        <gravity>false</gravity>
        <inertial><mass>10</mass><inertia><ixx>0.667</ixx><iyy>0.667</iyy><izz>0.267</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
        <collision name="c"><geometry><box><size>0.4 0.4 0.8</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>0.4 0.4 0.8</size></box></geometry>
          <material><ambient>{col(rgb)}</ambient><diffuse>{col(rgb)}</diffuse></material></visual>
      </link>
      <plugin filename="ignition-gazebo-velocity-control-system" name="ignition::gazebo::systems::VelocityControl"/>
    </model>
'''


def build():
    head = '''<?xml version="1.0"?>
<sdf version="1.8">
  <!-- Warehouse: 3 shelves at different orientations, 11 static obstacles, 4 crossing boxes. Generated by tools/make_world.py.
       World name is always obstacle_world so the bridge topics stay the same. -->
  <world name="obstacle_world">
    <physics name="1ms" type="dart">
      <max_step_size>0.002</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="ignition-gazebo-physics-system" name="ignition::gazebo::systems::Physics"/>
    <plugin filename="ignition-gazebo-user-commands-system" name="ignition::gazebo::systems::UserCommands"/>
    <plugin filename="ignition-gazebo-scene-broadcaster-system" name="ignition::gazebo::systems::SceneBroadcaster"/>
    <plugin filename="ignition-gazebo-sensors-system" name="ignition::gazebo::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin filename="ignition-gazebo-imu-system" name="ignition::gazebo::systems::Imu"/>

    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse>
      <direction>-0.5 0.1 -0.9</direction>
    </light>

    <model name="ground">
      <static>true</static>
      <link name="link">
        <collision name="c">
          <geometry><plane><normal>0 0 1</normal><size>40 40</size></plane></geometry>
          <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface>
        </collision>
        <visual name="v">
          <geometry><plane><normal>0 0 1</normal><size>40 40</size></plane></geometry>
          <material><ambient>0.7 0.7 0.7 1</ambient><diffuse>0.7 0.7 0.7 1</diffuse></material>
        </visual>
      </link>
    </model>

    <!-- Room: interior x in [-6, 6], y in [-4, 4] -->
'''
    walls = "".join(model(('box', n, x, y, w, h, 0, 1.0, (0.5, 0.5, 0.55))) for n, x, y, w, h in WALLS)
    body = "".join(model(o) for o in all_static()) + "".join(blocks(n, x, y, yaw) for n, x, y, yaw, _ in SHELVES)
    dyns = "".join(dyn(n, f if ax == 'y' else a, a if ax == 'y' else f, (0.9, 0.6 + 0.1 * i, 0.1)) for i, (n, ax, f, a, b, sp) in enumerate(LANES))
    return head + walls + body + dyns + "  </world>\n</sdf>\n"


if __name__ == '__main__':
    problems = check()
    print("layout check:", problems if problems else "OK (no overlaps, dock zones free, moving-box sweeps clear, spawn area free)")
    if problems:
        sys.exit(1)
    out = sys.argv[1] if len(sys.argv) > 1 else 'warehouse_world.sdf'
    open(out, 'w').write(build())
    print("wrote", out)
