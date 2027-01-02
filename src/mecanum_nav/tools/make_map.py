#!/usr/bin/env python3
"""Rasterise the STATIC collision shapes of an SDF world into a Nav2 map (pgm + yaml).

Non-static models (moving vehicles) are ignored. Handles box and cylinder collisions at any yaw, including a
local pose on the <collision>. Bounds are taken from the geometry; the empty space outside the outermost
walls is marked unknown.

    python3 make_map.py ../worlds/city_world.sdf ../maps/city
"""
import math, sys
import xml.etree.ElementTree as ET
import numpy as np
from scipy import ndimage

RES = 0.05


def _pose(txt):
    v = [float(t) for t in (txt or '0 0 0 0 0 0').split()]
    return v[0], v[1], v[5]


def load(sdf):
    shapes = []
    for m in ET.parse(sdf).getroot().iter('model'):
        if m.findtext('static', 'false').strip().lower() != 'true' or m.get('name') == 'ground':
            continue
        mx, my, myaw = _pose(m.findtext('pose'))
        for col in m.iter('collision'):
            cx, cy, cyaw = _pose(col.findtext('pose'))
            c, s = math.cos(myaw), math.sin(myaw)
            x, y, yaw = mx + c * cx - s * cy, my + s * cx + c * cy, myaw + cyaw
            g = col.find('geometry')
            if g.find('box') is not None:
                w, h, _ = [float(v) for v in g.find('box').findtext('size').split()]
                shapes.append(('box', x, y, yaw, w, h))
            elif g.find('cylinder') is not None:
                shapes.append(('cyl', x, y, 0.0, float(g.find('cylinder').findtext('radius')), 0.0))
    return shapes


def extent(shapes):
    xs, ys = [], []
    for kind, x, y, yaw, a, b in shapes:
        if kind == 'cyl':
            hx = hy = a
        else:
            hx = abs(math.cos(yaw)) * a / 2 + abs(math.sin(yaw)) * b / 2
            hy = abs(math.sin(yaw)) * a / 2 + abs(math.cos(yaw)) * b / 2
        xs += [x - hx, x + hx]; ys += [y - hy, y + hy]
    return min(xs), min(ys), max(xs), max(ys)


def rasterise(shapes, margin=0.3):
    x0, y0, x1, y1 = extent(shapes)
    x0, y0 = math.floor((x0 - margin) / RES) * RES, math.floor((y0 - margin) / RES) * RES
    x1, y1 = math.ceil((x1 + margin) / RES) * RES, math.ceil((y1 + margin) / RES) * RES
    nx, ny = int(round((x1 - x0) / RES)), int(round((y1 - y0) / RES))
    xs = x0 + (np.arange(nx) + 0.5) * RES
    ys = y1 - (np.arange(ny) + 0.5) * RES
    gx, gy = np.meshgrid(xs, ys)
    occ = np.zeros((ny, nx), bool)
    for kind, x, y, yaw, a, b in shapes:
        dx, dy = gx - x, gy - y
        if kind == 'cyl':
            occ |= dx * dx + dy * dy <= a * a
        else:
            c, s = math.cos(-yaw), math.sin(-yaw)
            occ |= (np.abs(c * dx - s * dy) <= a / 2) & (np.abs(s * dx + c * dy) <= b / 2)
    img = np.full((ny, nx), 254, np.uint8)
    img[occ] = 0
    lab, _ = ndimage.label(~occ)                                   # free space connected to the border = outside
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    img[np.isin(lab, list(border))] = 205
    return img, (x0, y0, x1, y1)


def write(img, bounds, out):
    with open(out + '.pgm', 'wb') as f:
        f.write(f'P5\n{img.shape[1]} {img.shape[0]}\n255\n'.encode() + img.tobytes())
    name = out.split('/')[-1]
    open(out + '.yaml', 'w').write(
        f"image: {name}.pgm\nmode: trinary\nresolution: {RES}\norigin: [{bounds[0]:.2f}, {bounds[1]:.2f}, 0]\n"
        f"negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")


if __name__ == '__main__':
    img, bounds = rasterise(load(sys.argv[1]))
    write(img, bounds, sys.argv[2])
    print(f"wrote {sys.argv[2]}.pgm/.yaml: {img.shape[1]}x{img.shape[0]} cells, {int((img == 0).sum())} occupied, "
          f"{int((img == 254).sum())} free, origin ({bounds[0]:.2f}, {bounds[1]:.2f})")