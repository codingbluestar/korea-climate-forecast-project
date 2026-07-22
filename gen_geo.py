# -*- coding: utf-8 -*-
"""Preprocess South Korea provinces GeoJSON into a low-poly mesh (one-time).

Output: korea_geo.json
  {
    "bbox": {"minLon","maxLon","minLat","maxLat"},
    "provinces": [ [[lon,lat],...], ... ],   # simplified outline rings (neon strokes)
    "triangles": [ [[lon,lat],[lon,lat],[lon,lat]], ... ]  # low-poly facets clipped to land
  }
"""
import json
import numpy as np
from scipy.spatial import Delaunay

SRC = "kor_provinces.geojson"
OUT = "korea_geo.json"
DP_TOL = 0.028          # ~3km ring simplification (higher = chunkier/low-poly)
GRID_STEP = 0.22        # interior sample spacing in degrees (controls facet size)
MIN_AREA = 0.010        # drop land polygons smaller than this (deg^2) -> removes tiny islands
MAX_LON = 129.65        # clip far-east islets (Ulleung/Dokdo) that distort the mesh


# ── Douglas-Peucker ring simplification ──────────────────────────
def _dp(points, tol):
    if len(points) < 3:
        return points
    a, b = np.asarray(points[0]), np.asarray(points[-1])
    ab = b - a
    denom = np.hypot(*ab) or 1e-12
    dmax, idx = 0.0, 0
    for i in range(1, len(points) - 1):
        p = np.asarray(points[i])
        d = abs(np.cross(ab, p - a)) / denom
        if d > dmax:
            dmax, idx = d, i
    if dmax > tol:
        left = _dp(points[: idx + 1], tol)
        right = _dp(points[idx:], tol)
        return left[:-1] + right
    return [points[0], points[-1]]


def simplify_ring(ring, tol):
    r = _dp([tuple(p) for p in ring], tol)
    if r[0] != r[-1]:
        r.append(r[0])
    return r


# ── point in polygon (ray casting) ───────────────────────────────
def point_in_ring(x, y, ring):
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def point_in_land(x, y, rings):
    return any(point_in_ring(x, y, r) for r in rings)


def ring_area(ring):
    a = 0.0
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        a += x1 * y2 - x2 * y1
    return abs(a) / 2.0


def main():
    data = json.load(open(SRC, encoding="utf-8"))
    rings = []            # all exterior rings (raw, for point-in-land tests)
    prov_out = []         # simplified rings for rendering
    for feat in data["features"]:
        geom = feat["geometry"]
        polys = geom["coordinates"]
        if geom["type"] == "Polygon":
            polys = [polys]
        for poly in polys:
            ext = poly[0]
            if len(ext) < 4:
                continue
            ring = [(p[0], p[1]) for p in ext]
            # drop tiny islands and far-east islets to keep a clean low-poly shape
            if ring_area(ring) < MIN_AREA:
                continue
            if min(p[0] for p in ring) > MAX_LON:
                continue
            rings.append(ring)
            prov_out.append([[round(p[0], 4), round(p[1], 4)] for p in simplify_ring(ext, DP_TOL)])

    all_pts = np.array([p for r in rings for p in r])
    minLon, minLat = all_pts.min(axis=0)
    maxLon, maxLat = all_pts.max(axis=0)

    # boundary points = simplified ring vertices (dedup)
    bpts = {(round(p[0], 4), round(p[1], 4)) for r in prov_out for p in r}
    # interior grid points inside land
    ipts = []
    x = minLon
    while x <= maxLon:
        y = minLat
        while y <= maxLat:
            if point_in_land(x, y, rings):
                ipts.append((round(x, 4), round(y, 4)))
            y += GRID_STEP
        x += GRID_STEP

    pts = np.array(sorted(bpts) + ipts)
    tri = Delaunay(pts)

    triangles = []
    for simplex in tri.simplices:
        a, b, c = pts[simplex]
        cx, cy = (a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3
        if point_in_land(cx, cy, rings):
            triangles.append([
                [round(float(a[0]), 4), round(float(a[1]), 4)],
                [round(float(b[0]), 4), round(float(b[1]), 4)],
                [round(float(c[0]), 4), round(float(c[1]), 4)],
            ])

    out = {
        "bbox": {"minLon": float(minLon), "maxLon": float(maxLon),
                 "minLat": float(minLat), "maxLat": float(maxLat)},
        "provinces": prov_out,
        "triangles": triangles,
    }
    json.dump(out, open(OUT, "w"), separators=(",", ":"))
    print("provinces:", len(prov_out), "| boundary pts:", len(bpts),
          "| interior pts:", len(ipts), "| triangles:", len(triangles))
    print("bbox:", out["bbox"])


if __name__ == "__main__":
    main()
