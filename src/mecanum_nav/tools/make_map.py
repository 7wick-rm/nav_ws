#!/usr/bin/env python3
"""Rasterise the STATIC models of an SDF world into a Nav2 map (pgm + yaml). Moving (non-static) models
are ignored, as they should not be in the map. Handles box and cylinder collisions with any yaw.

    python3 make_map.py ../worlds/warehouse_world.sdf ../maps/warehouse
"""
import math, sys
import xml.etree.ElementTree as ET
import numpy as np

RES, X0, Y0, X1, Y1 = 0.05, -6.5, -4.5, 6.5, 4.5


def load(sdf):
    shapes = []
    for m in ET.parse(sdf).getroot().iter('model'):
        if m.findtext('static', 'false').strip().lower() != 'true' or m.get('name') == 'ground':
            continue
        pose = [float(v) for v in m.findtext('pose', '0 0 0 0 0 0').split()]
        for col in m.iter('collision'):
            g = col.find('geometry')
            if g.find('box') is not None:
                w, h, _ = [float(v) for v in g.find('box').findtext('size').split()]
                shapes.append(('box', pose[0], pose[1], pose[5], w, h))
            elif g.find('cylinder') is not None:
                shapes.append(('cyl', pose[0], pose[1], 0.0, float(g.find('cylinder').findtext('radius')), 0))
    return shapes


def rasterise(shapes):
    nx, ny = int(round((X1 - X0) / RES)), int(round((Y1 - Y0) / RES))
    xs = X0 + (np.arange(nx) + 0.5) * RES
    ys = Y1 - (np.arange(ny) + 0.5) * RES                      # row 0 = top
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
    # outside the outer wall faces: unknown
    outer = (np.abs(gx) > 6.25) | (np.abs(gy) > 4.25)
    img[outer & ~occ] = 205
    return img


if __name__ == '__main__':
    sdf, out = sys.argv[1], sys.argv[2]
    img = rasterise(load(sdf))
    with open(out + '.pgm', 'wb') as f:
        f.write(f'P5\n{img.shape[1]} {img.shape[0]}\n255\n'.encode() + img.tobytes())
    name = out.split('/')[-1]
    open(out + '.yaml', 'w').write(f"image: {name}.pgm\nmode: trinary\nresolution: {RES}\norigin: [{X0}, {Y0}, 0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")
    print(f"wrote {out}.pgm/.yaml: {img.shape[1]}x{img.shape[0]} cells, {int((img == 0).sum())} occupied")
