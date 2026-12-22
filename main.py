#!/usr/bin/env python3
"""The Cat Clearly Did Not Knock Over That Mug.

Pure standard-library procedural illustration: an orange tabby cat sits
primly beside a freshly tipped-over teal coffee mug, wearing its most
convincing deadpan innocent face.  Rendered with an analytic-coverage
raster canvas (vertical supersampling + exact horizontal span coverage)
and written with a hand-rolled PNG encoder (zlib + struct).

Usage:  python3 main.py [output.png]      (default: /output/entry.png)
"""
import math
import os
import struct
import sys
import zlib

W = H = 1024
N = W * H
R = [0.0] * N
G = [0.0] * N
B = [0.0] * N
SUB = 4  # vertical sub-scanlines per pixel


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
def C(h):
    h = h.lstrip('#')
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def mix(c0, c1, t):
    return (c0[0] + (c1[0] - c0[0]) * t, c0[1] + (c1[1] - c0[1]) * t, c0[2] + (c1[2] - c0[2]) * t)


def lin(c0, c1, x0, y0, x1, y1):
    dx = x1 - x0
    dy = y1 - y0
    inv = 1.0 / (dx * dx + dy * dy)
    return (c0, c1, x0, y0, dx, dy, inv)


def smooth(pts, closed=False, samples=10):
    """Catmull-Rom spline through control points."""
    n = len(pts)
    out = []
    cnt = n if closed else n - 1
    for i in range(cnt):
        p1 = pts[i % n]
        p2 = pts[(i + 1) % n]
        p0 = pts[(i - 1) % n] if (closed or i > 0) else p1
        p3 = pts[(i + 2) % n] if (closed or i + 2 < n) else p2
        for s in range(samples):
            t = s / samples
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (2 * p1[0] + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * (2 * p1[1] + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            out.append((x, y))
    if not closed:
        out.append(pts[-1])
    return out


def ell(cx, cy, rx, ry, rot=0.0, n=72, a0=0.0, a1=None):
    if a1 is None:
        a1 = 2.0 * math.pi
    cs = math.cos(rot)
    sn = math.sin(rot)
    out = []
    for i in range(n):
        t = a0 + (a1 - a0) * i / n
        x = rx * math.cos(t)
        y = ry * math.sin(t)
        out.append((cx + x * cs - y * sn, cy + x * sn + y * cs))
    return out


def offset(poly, d):
    """Outward miter offset of a polygon (orientation auto-detected)."""
    n = len(poly)
    area = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    sgn = 1.0 if area > 0 else -1.0
    out = []
    for i in range(n):
        px, py = poly[(i - 1) % n]
        cx, cy = poly[i]
        nx, ny = poly[(i + 1) % n]
        e1x = cx - px
        e1y = cy - py
        e2x = nx - cx
        e2y = ny - cy
        l1 = math.hypot(e1x, e1y) or 1.0
        l2 = math.hypot(e2x, e2y) or 1.0
        n1x = sgn * e1y / l1
        n1y = -sgn * e1x / l1
        n2x = sgn * e2y / l2
        n2y = -sgn * e2x / l2
        sx = n1x + n2x
        sy = n1y + n2y
        den = 1.0 + n1x * n2x + n1y * n2y
        if den < 0.3:
            den = 0.3
        out.append((cx + sx * d / den, cy + sy * d / den))
    return out


def subpath(pts, f0, f1, step=3):
    """Extract a dense section of a polyline between arc-length fractions."""
    n = len(pts)
    cum = [0.0]
    for i in range(1, n):
        cum.append(cum[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    total = cum[-1] or 1.0
    out = []
    k = 0
    for j in range(int((f1 - f0) * total / step) + 1):
        s = (f0 + (f1 - f0) * j / max(1, int((f1 - f0) * total / step))) * total
        while k < n - 2 and cum[k + 1] < s:
            k += 1
        seg = cum[k + 1] - cum[k] or 1.0
        t = (s - cum[k]) / seg
        out.append((pts[k][0] + (pts[k + 1][0] - pts[k][0]) * t, pts[k][1] + (pts[k + 1][1] - pts[k][1]) * t))
    return out


def path_at(pts, s):
    """Point and unit tangent at arc-length fraction s of a dense polyline."""
    cum = [0.0]
    for i in range(1, len(pts)):
        cum.append(cum[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    target = s * cum[-1]
    k = 0
    while k < len(pts) - 2 and cum[k + 1] < target:
        k += 1
    seg = cum[k + 1] - cum[k] or 1.0
    t = (target - cum[k]) / seg
    x = pts[k][0] + (pts[k + 1][0] - pts[k][0]) * t
    y = pts[k][1] + (pts[k + 1][1] - pts[k][1]) * t
    dx = pts[k + 1][0] - pts[k][0]
    dy = pts[k + 1][1] - pts[k][1]
    l = math.hypot(dx, dy) or 1.0
    return x, y, dx / l, dy / l


# ----------------------------------------------------------------------------
# raster canvas primitives
# ----------------------------------------------------------------------------
def fill(poly, color=None, grad=None, alpha=1.0):
    """Even-odd polygon fill with analytic horizontal coverage, SUB sub-scanlines."""
    n = len(poly)
    xmin = ymin = 1e18
    xmax = ymax = -1e18
    for x, y in poly:
        if x < xmin: xmin = x
        if x > xmax: xmax = x
        if y < ymin: ymin = y
        if y > ymax: ymax = y
    y0 = int(math.floor(ymin))
    y1 = int(math.floor(ymax)) + 1
    x0 = int(math.floor(xmin))
    x1 = int(math.floor(xmax)) + 1
    if y0 < 0: y0 = 0
    if y1 > H: y1 = H
    if x0 < 0: x0 = 0
    if x1 > W: x1 = W
    bw = x1 - x0
    if y1 <= y0 or bw <= 0:
        return -1, -1, -1, -1
    edges = []
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        if ay == by:
            continue
        if ay < by:
            edges.append((ax, ay, bx, by, (bx - ax) / (by - ay)))
        else:
            edges.append((bx, by, ax, ay, (ax - bx) / (ay - by)))
    xr = x0 + bw
    inv_sub = 1.0 / SUB
    scale = alpha * inv_sub
    for y in range(y0, y1):
        acc = [0.0] * bw
        touched = False
        for s in range(SUB):
            sy = y + (s + 0.5) * inv_sub
            inter = []
            for ax, ay, bx, by, dxdy in edges:
                if ay <= sy < by:
                    inter.append(ax + (sy - ay) * dxdy)
            m = len(inter)
            if m < 2:
                continue
            inter.sort()
            for k in range(0, m - 1, 2):
                xa = inter[k]
                xb = inter[k + 1]
                if xa < x0: xa = x0
                if xb > xr: xb = xr
                if xb <= xa:
                    continue
                touched = True
                ia = int(xa)
                ib = int(xb)
                fa = xa - ia
                fb = xb - ib
                if ib >= xr:
                    ib = xr
                    fb = 0.0
                if ia == ib:
                    acc[ia - x0] += xb - xa
                else:
                    if fa > 0.0:
                        acc[ia - x0] += 1.0 - fa
                        ia += 1
                    for p in range(ia - x0, ib - x0):
                        acc[p] += 1.0
                    if fb > 0.0:
                        acc[ib - x0] += fb
        if not touched:
            continue
        base = y * W + x0
        if grad is None:
            cr, cg, cb = color
            for k in range(bw):
                cv = acc[k]
                if cv > 0.0:
                    a = cv * scale
                    ia = base + k
                    R[ia] += (cr - R[ia]) * a
                    G[ia] += (cg - G[ia]) * a
                    B[ia] += (cb - B[ia]) * a
        else:
            c0, c1, gx0, gy0, gdx, gdy, ginv = grad
            r0, g0, b0 = c0
            dr = c1[0] - r0
            dg = c1[1] - g0
            db = c1[2] - b0
            t = ((x0 + 0.5 - gx0) * gdx + (y + 0.5 - gy0) * gdy) * ginv
            dt = gdx * ginv
            for k in range(bw):
                cv = acc[k]
                if cv > 0.0:
                    tt = t
                    if tt < 0.0: tt = 0.0
                    elif tt > 1.0: tt = 1.0
                    a = cv * scale
                    ia = base + k
                    R[ia] += (r0 + dr * tt - R[ia]) * a
                    G[ia] += (g0 + dg * tt - G[ia]) * a
                    B[ia] += (b0 + db * tt - B[ia]) * a
                t += dt
    return x0, y0, x1, y1


def fill_ell(cx, cy, rx, ry, color=None, grad=None, alpha=1.0, rot=0.0, n=72):
    return fill(ell(cx, cy, rx, ry, rot, n), color, grad, alpha)


def outlined(poly, ow, ocol, color=None, grad=None, alpha=1.0, oalpha=1.0):
    """Sticker outline: expanded polygon in outline colour, then fill on top."""
    fill(offset(poly, ow), ocol, alpha=oalpha)
    return fill(poly, color, grad, alpha)


def soft(cx, cy, rx, ry, color, k, inner=0.0, rot=0.0):
    """Soft elliptical falloff (shadows, glows, light pools)."""
    cs = math.cos(rot)
    sn = math.sin(rot)
    ex = abs(rx * cs) + abs(ry * sn)
    ey = abs(rx * sn) + abs(ry * cs)
    x0 = max(0, int(math.floor(cx - ex)))
    x1 = min(W - 1, int(math.ceil(cx + ex)))
    y0 = max(0, int(math.floor(cy - ey)))
    y1 = min(H - 1, int(math.ceil(cy + ey)))
    irx = 1.0 / rx
    iry = 1.0 / ry
    inner2 = inner * inner
    span = 1.0 / (1.0 - inner) if inner < 1.0 else 1e9
    cr, cg, cb = color
    sqrt = math.sqrt
    for y in range(y0, y1 + 1):
        dy = y + 0.5 - cy
        base = y * W
        for x in range(x0, x1 + 1):
            dx = x + 0.5 - cx
            u = (dx * cs + dy * sn) * irx
            v = (-dx * sn + dy * cs) * iry
            d2 = u * u + v * v
            if d2 >= 1.0:
                continue
            if d2 <= inner2:
                cov = 1.0
            else:
                tt = (sqrt(d2) - inner) * span
                cov = 1.0 - tt * tt * (3.0 - 2.0 * tt)
            a = k * cov
            ia = base + x
            R[ia] += (cr - R[ia]) * a
            G[ia] += (cg - G[ia]) * a
            B[ia] += (cb - B[ia]) * a


def stroke(points, width, color, alpha=1.0, closed=False):
    """Round-capped, round-joined thick polyline (union of capsules)."""
    r = width * 0.5
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0 = max(0, int(math.floor(min(xs) - r - 1)))
    x1 = min(W - 1, int(math.ceil(max(xs) + r + 1)))
    y0 = max(0, int(math.floor(min(ys) - r - 1)))
    y1 = min(H - 1, int(math.ceil(max(ys) + r + 1)))
    if x1 < x0 or y1 < y0:
        return
    segs = []
    n = len(points)
    m = n if closed else n - 1
    for i in range(m):
        ax, ay = points[i]
        bx, by = points[(i + 1) % n]
        dx = bx - ax
        dy = by - ay
        l2 = dx * dx + dy * dy
        if l2 < 1e-9:
            continue
        segs.append((ax, ay, dx, dy, 1.0 / l2))
    if not segs:
        return
    cr, cg, cb = color
    lim = r + 0.5
    lim2 = lim * lim
    sqrt = math.sqrt
    for y in range(y0, y1 + 1):
        py = y + 0.5
        base = y * W
        for x in range(x0, x1 + 1):
            px = x + 0.5
            best = 1e30
            for ax, ay, dx, dy, il2 in segs:
                t = ((px - ax) * dx + (py - ay) * dy) * il2
                if t < 0.0: t = 0.0
                elif t > 1.0: t = 1.0
                ex = px - ax - t * dx
                ey = py - ay - t * dy
                d2 = ex * ex + ey * ey
                if d2 < best: best = d2
            if best >= lim2:
                continue
            cov = lim - sqrt(best)
            if cov > 1.0: cov = 1.0
            a = cov * alpha
            ia = base + x
            R[ia] += (cr - R[ia]) * a
            G[ia] += (cg - G[ia]) * a
            B[ia] += (cb - B[ia]) * a


def tapered(x0, y0, x1, y1, w0, w1, n=7):
    """Tapered stripe/leaf polygon from A(width w0) to B(width w1)."""
    dx = x1 - x0
    dy = y1 - y0
    l = math.hypot(dx, dy) or 1.0
    nx = -dy / l
    ny = dx / l
    left = []
    right = []
    for i in range(n):
        t = i / (n - 1)
        px = x0 + dx * t
        py = y0 + dy * t
        w = (w0 + (w1 - w0) * t) * 0.5
        left.append((px + nx * w, py + ny * w))
        right.append((px - nx * w, py - ny * w))
    return left + right[::-1]


def rrect(x0, y0, x1, y1, r, n=8):
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        for i in range(n + 1):
            a = math.radians(a0 + 90.0 * i / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


# ----------------------------------------------------------------------------
# palette
# ----------------------------------------------------------------------------
OUT = C('#4A2A18')          # warm dark-brown outline (cat)
OUT_SOFT = C('#6B4428')
WALL_TOP = C('#FAE8D0')
WALL_BOT = C('#F2CDAB')
FRAME_EDGE = C('#E5CBA9')
FRAME = C('#F8EAD6')
GLASS_TOP = C('#E6EFE4')
GLASS_BOT = C('#CFE0D6')
TABLE_TOP = C('#DBA770')
TABLE_BOT = C('#C2834D')
TABLE_LINE = C('#8E5528')
OR_L = C('#FCB966')
OR_M = C('#F5A24A')
OR_R = C('#DC7C2B')
OR_DK = C('#BC5B1C')
OR_SH = C('#D4752C')
CREAM = C('#FFF4E0')
CREAM_SH = C('#F0D7B5')
PINK = C('#F5ABA2')
PINK_DK = C('#E98F8E')
NOSE = C('#E77F87')
NOSE_DK = C('#BC5A66')
EYE_DARK = C('#2C1A11')
EYE_WARM = C('#5B3822')
IVORY = C('#FFF9EE')
TEAL_L = C('#5ACFC6')
TEAL_M = C('#1FA2A2')
TEAL_D = C('#0D727B')
TEAL_DD = C('#0A5862')
MUG_OUT = C('#083D45')
MUG_CREAM = C('#FDF2DB')
MUG_CREAM_SH = C('#E8CFA8')
COFFEE = C('#1E0F09')
COFFEE_M = C('#4E2914')
COFFEE_L = C('#7A4626')
COFFEE_HL = C('#C89262')
PUD_D = C('#2A130B')
PUD_M = C('#34190D')
PUD_L = C('#5A321C')
PUD_HL = C('#B07C50')
PUD_HI = C('#E9C69C')
SHADOW = C('#3F1C0C')
WHITE = (1.0, 0.995, 0.97)

# ----------------------------------------------------------------------------
# background: wall, window halo, window, hanging plant, table
# ----------------------------------------------------------------------------
HORIZON = 636


def draw_background():
    # wall gradient
    fill([(0, 0), (W, 0), (W, HORIZON), (0, HORIZON)], grad=lin(WALL_TOP, WALL_BOT, 0, 0, 0, HORIZON))
    # warm window-light glow haloing the cat's head
    soft(430, 322, 430, 400, C('#FFF4DF'), 0.62, inner=0.0)
    soft(470, 300, 250, 270, C('#FFF9EA'), 0.45, inner=0.1)

    # arched window (pale, low contrast)
    wcx = 470
    spring = 236
    win_r = 160
    bottom = 566

    def arch(r):
        pts = []
        for i in range(41):
            a = math.pi + math.pi * i / 40.0
            pts.append((wcx + r * math.cos(a), spring + r * math.sin(a)))
        pts.append((wcx + r, bottom))
        pts.append((wcx - r, bottom))
        return pts

    fill(arch(win_r + 22), FRAME_EDGE, alpha=0.85)
    fill(arch(win_r + 12), FRAME)
    gpts = arch(win_r)
    fill(gpts, grad=lin(GLASS_TOP, GLASS_BOT, 0, spring - win_r, 0, bottom))
    # soft luminous interior
    soft(wcx - 10, spring - 10, 180, 180, C('#FFF8E6'), 0.42, inner=0.0)
    # mullions
    fill([(wcx - 7, spring - win_r + 8), (wcx + 7, spring - win_r + 8), (wcx + 7, bottom - 2), (wcx - 7, bottom - 2)], FRAME)
    fill([(wcx - win_r + 2, 392), (wcx + win_r - 2, 392), (wcx + win_r - 2, 404), (wcx - win_r + 2, 404)], FRAME)
    # faint outer arch highlight on left
    arc = [(wcx + (win_r + 6) * math.cos(math.pi + math.radians(a)), spring + (win_r + 6) * math.sin(math.pi + math.radians(a))) for a in range(95, 160, 5)]
    stroke(arc, 5, C('#FFF6E8'), 0.7)
    # sill
    soft(wcx, 600, 215, 16, C('#8A5A3A'), 0.22, inner=0.2)
    fill(rrect(282, 560, 658, 588, 10), C('#F9EDDB'))
    fill(rrect(290, 563, 650, 570, 4), C('#FFF9EF'), alpha=0.8)

    # hanging plant, top-left corner (small, muted)
    stroke([(86, 0), (84, 68)], 5, C('#8C6A4C'), 0.9)
    stroke([(112, 0), (108, 68)], 5, C('#8C6A4C'), 0.9)
    # trailing foliage behind pot
    stem1 = smooth([(72, 100), (56, 132), (46, 168), (56, 206), (46, 236)], samples=8)
    stem2 = smooth([(112, 100), (128, 126), (134, 158), (124, 188)], samples=8)
    stroke(stem1, 5, C('#7E9272'))
    stroke(stem2, 5, C('#7E9272'))
    leaves = [((60, 126), -0.9, 17, 7.5, C('#93A883')), ((46, 156), -0.3, 18, 8, C('#87A07B')), ((40, 186), -1.2, 16, 7, C('#9BB08B')),
              ((56, 214), 0.4, 16, 7, C('#8AA382')), ((48, 238), -0.5, 13, 6, C('#9BB08B')),
              ((126, 124), 0.7, 17, 7.5, C('#93A883')), ((136, 152), 0.2, 17, 7.5, C('#87A07B')), ((126, 182), 1.0, 14, 6.5, C('#9BB08B'))]
    for (lx, ly), ang, rx, ry, col in leaves:
        fill_ell(lx, ly, rx, ry, col, rot=ang)
        fill_ell(lx, ly, rx * 0.9, ry * 0.35, C('#B4C4A4'), alpha=0.45, rot=ang)
    # pot
    pot = smooth([(62, 76), (116, 76), (112, 112), (102, 140), (76, 140), (66, 112)], closed=True, samples=8)
    fill(pot, grad=lin(C('#D8925F'), C('#B56C41'), 60, 80, 120, 140))
    fill(rrect(58, 64, 120, 82, 9), grad=lin(C('#E3A271'), C('#C57D50'), 58, 64, 120, 82))
    fill(rrect(64, 68, 112, 72, 2), C('#F2BE93'), alpha=0.65)
    fill_ell(96, 108, 24, 26, C('#C77F52'), alpha=0.35)

    # table top
    fill([(0, HORIZON), (W, HORIZON), (W, H), (0, H)], grad=lin(TABLE_TOP, TABLE_BOT, 0, HORIZON, 0, H))
    # horizon highlight lip + soft shadow under lip
    fill([(0, HORIZON - 2), (W, HORIZON - 2), (W, HORIZON + 5), (0, HORIZON + 5)], C('#F3C996'), alpha=0.9)
    soft(512, HORIZON + 22, 620, 22, C('#6D3A18'), 0.30, inner=0.1)
    # warm light pool on table, upper-left
    soft(280, 770, 420, 230, C('#FFE3B8'), 0.22, inner=0.0)
    # plank seams (subtle)
    for i, py in enumerate((716, 810, 912)):
        fill([(0, py), (W, py), (W, py + 3.5), (0, py + 3.5)], TABLE_LINE, alpha=0.26)
        fill([(0, py + 3.5), (W, py + 3.5), (W, py + 6), (0, py + 6)], C('#E7B985'), alpha=0.22)
    for sx, sy0, sy1 in ((262, 719, 810), (748, 813, 912), (148, 915, 1024), (612, 915, 1024)):
        fill([(sx, sy0), (sx + 3.5, sy0), (sx + 3.5, sy1), (sx, sy1)], TABLE_LINE, alpha=0.20)
        fill([(sx + 3.5, sy0), (sx + 5.5, sy0), (sx + 5.5, sy1), (sx + 3.5, sy1)], C('#E7B985'), alpha=0.16)
    # gentle table vignette toward bottom corners
    soft(0, 1010, 330, 170, C('#3B1B0C'), 0.28, inner=0.0)
    soft(1024, 1010, 330, 170, C('#3B1B0C'), 0.24, inner=0.0)


# ----------------------------------------------------------------------------
# spill (puddle, highlights, droplets, splash crown, steam, paw prints)
# ----------------------------------------------------------------------------
PUDDLE_PTS = [(690, 842), (660, 818), (626, 812), (594, 822), (570, 838), (548, 852), (520, 862), (500, 880),
              (492, 904), (500, 924), (522, 938), (544, 948), (560, 964), (592, 982), (634, 984), (674, 972),
              (712, 956), (742, 932), (754, 900), (748, 872), (730, 852), (706, 844)]
PUDDLE = smooth(PUDDLE_PTS, closed=True, samples=9)


def draw_puddle():
    soft(622, 900, 190, 104, C('#40200E'), 0.30, inner=0.62)
    fill(offset(PUDDLE, 7), PUD_D)
    fill(PUDDLE, grad=lin(C('#5E351E'), C('#341A0E'), 520, 840, 700, 985))
    # inner depth shading
    fill_ell(642, 922, 74, 38, PUD_L, alpha=0.42, rot=0.22)
    fill_ell(566, 892, 46, 24, PUD_L, alpha=0.38, rot=-0.35)
    soft(584, 886, 52, 26, C('#8A5A38'), 0.38, inner=0.15, rot=-0.3)

    # rim gloss along the left lobe
    stroke(smooth([(492, 908), (492, 892), (506, 876), (528, 864), (554, 852)], samples=8), 5.5, C('#8D5C38'), 0.85)
    stroke(smooth([(494, 902), (502, 886), (522, 872), (546, 860)], samples=8), 3.0, C('#C99466'), 0.85)
    stroke(smooth([(506, 926), (528, 926), (552, 938), (578, 954), (612, 962), (644, 962)], samples=8), 4.5, C('#8A5B37'), 0.7)
    # bright streaks on the wet surface
    stroke(smooth([(556, 898), (578, 884), (606, 876), (634, 870)], samples=8), 7.0, C('#A8764C'), 0.72)
    stroke(smooth([(564, 896), (584, 885), (606, 878), (626, 874)], samples=8), 2.8, C('#F0D0A8'), 0.85)
    fill_ell(600, 918, 20, 5.5, C('#B9885C'), alpha=0.6, rot=-0.18)
    fill_ell(606, 917, 11, 2.2, C('#F3D7B2'), alpha=0.7, rot=-0.18)
    fill_ell(668, 892, 18, 5.0, C('#8E5E3B'), alpha=0.55, rot=0.30)
    fill_ell(704, 930, 15, 4.2, C('#8E5E3B'), alpha=0.5, rot=0.55)
    stroke(smooth([(586, 964), (612, 972), (640, 972), (664, 962)], samples=8), 3.6, C('#8D5E3C'), 0.6)
    fill_ell(520, 895, 11, 4.2, C('#DDB187'), alpha=0.75, rot=-0.9)


def draw_splash_crown():
    col = C('#492412')
    # fingers rising from the puddle top near the mug mouth
    fingers = [([(626, 842), (614, 822), (598, 802)], 15.0),
               ([(636, 840), (632, 816), (628, 790)], 16.0),
               ([(648, 840), (654, 820), (660, 802)], 14.0)]
    fill_ell(634, 842, 34, 13, col, rot=-0.1)
    for pts, wd in fingers:
        stroke(smooth(pts, samples=8), wd + 7, col)
    for pts, wd in fingers:
        stroke(smooth(pts, samples=8), wd, col)
    # lighter inner sheen on fingers
    stroke(smooth([(630, 834), (628, 816), (626, 798)], samples=6), 3.0, C('#7C4D2C'), 0.85)
    stroke(smooth([(620, 830), (610, 816), (601, 806)], samples=6), 2.6, C('#7C4D2C'), 0.75)
    # flying drops at the finger tips and around
    drops = [(596, 794, 7.0, 9.0, -0.35), (626, 780, 7.5, 8.5, 0.0), (662, 796, 5.8, 7.2, 0.45),
             (606, 772, 3.2, 3.6, 0.0), (642, 762, 2.8, 3.2, 0.0)]
    for dx, dy, rx, ry, rt in drops:
        fill_ell(dx, dy, rx + 2.5, ry + 2.5, col, rot=rt, n=28)
        fill_ell(dx, dy, rx, ry, C('#3B1D0E'), rot=rt, n=28)
        fill_ell(dx - rx * 0.28, dy - ry * 0.3, rx * 0.32, ry * 0.32, C('#D8A878'), alpha=0.85, n=16)


def draw_droplets():
    drops = [(786, 938, 12, 9, -0.25), (828, 916, 6.5, 5.5, 0.0), (742, 1000, 8.5, 6.5, 0.15),
             (460, 998, 8.0, 6.2, -0.3), (548, 1004, 5.0, 4.2, 0.0), (692, 1000, 5.0, 4.2, 0.0),
             (858, 948, 4.5, 3.8, 0.0)]
    for dx, dy, rx, ry, rt in drops:
        fill_ell(dx, dy, rx, ry, PUD_D, rot=rt, n=30)
        fill_ell(dx, dy, rx - 1.2, ry - 1.2, C('#432213'), rot=rt, n=30)
        fill_ell(dx - rx * 0.3, dy - ry * 0.32, rx * 0.34, ry * 0.34, C('#C89564'), alpha=0.85, n=14)


def draw_steam():
    curls = [[(556, 858), (542, 822), (562, 786), (546, 748), (558, 712)],
             [(648, 900), (662, 862), (642, 826), (662, 786), (650, 748)],
             [(596, 862), (588, 832), (600, 804), (590, 776)]]
    for pts in curls:
        p = smooth(pts, samples=12)
        stroke(p, 16, WHITE, 0.10)
        stroke(p, 10, WHITE, 0.15)
        stroke(p, 5, WHITE, 0.30)


def paw_print(cx, cy, heading_deg, sc=1.25, col=C('#3A1B0D'), alpha=0.86):
    ang = math.radians(heading_deg)
    ct = math.cos(ang)
    st = math.sin(ang)

    def T(x, y):
        return (cx + (x * ct - y * st) * sc, cy + (x * st + y * ct) * sc)

    pad = smooth([(0, -8), (8, -6), (11.5, 2), (6, 9), (0, 10), (-6, 9), (-11.5, 2), (-8, -6)], closed=True, samples=6)
    fill([T(x, y) for x, y in pad], col, alpha=alpha)
    for tx, ty, tr in ((-11.5, -11.5, 4.3), (-4.2, -16.0, 4.5), (4.2, -16.0, 4.5), (11.5, -11.5, 4.3)):
        p = ell(0, 0, tr, tr * 1.08, 0.0, 20)
        fill([T(tx + x, ty + y) for x, y in p], col, alpha=alpha)


def draw_pawprints():
    # two prints leading from the puddle edge toward the cat's neat clean paws
    paw_print(470, 958, -47, 1.3)
    paw_print(426, 932, -38, 1.2)
    # tiny coffee drops near the prints
    fill_ell(512, 966, 3.6, 2.8, PUD_D, alpha=0.85)
    fill_ell(498, 944, 2.4, 2.0, PUD_D, alpha=0.8)
    fill_ell(441, 962, 2.6, 2.1, PUD_D, alpha=0.8)
    fill_ell(404, 906, 2.2, 1.9, PUD_D, alpha=0.75)


# ----------------------------------------------------------------------------
# mug (side-lying cylinder, opening facing left, handle loop on top)
# ----------------------------------------------------------------------------
MUG_OX = 702.0
MUG_OY = 776.0
MUG_PHI = math.radians(7.0)
MC = math.cos(MUG_PHI)
MS = math.sin(MUG_PHI)


def mg(u, v):
    return (MUG_OX + u * MC - v * MS, MUG_OY + u * MS + v * MC)


def mg_path(pts):
    return [mg(u, v) for u, v in pts]


def draw_mug_shadow():
    soft(800, 862, 208, 40, SHADOW, 0.44, inner=0.25)
    soft(830, 866, 155, 25, SHADOW, 0.40, inner=0.35)
    soft(640, 872, 80, 26, SHADOW, 0.25, inner=0.3)


def draw_mug():
    Rm = 88.0
    Lb = 212.0
    ab = 39.0

    # ---- cylinder body hull ----
    hull_local = [(0, -Rm), (Lb, -Rm)]
    for i in range(1, 24):
        a = -math.pi / 2 + math.pi * i / 24
        hull_local.append((Lb + ab * math.cos(a), Rm * math.sin(a)))
    hull_local += [(Lb, Rm), (0, Rm)]
    hull = mg_path(hull_local)
    fill(offset(hull, 9), MUG_OUT)
    fill(hull, grad=lin(C('#55CCC4'), C('#0C6D76'), mg(0, -Rm)[0], mg(0, -Rm)[1], mg(0, Rm)[0], mg(0, Rm)[1]))
    # lower body shade and base rounding shade
    stroke(mg_path([(24, 70), (120, 72), (205, 66)]), 34, C('#08525B'), 0.30)
    fill(mg_path([(Lb + 6, -60), (Lb + 30 * 0.7, -36), (Lb + ab - 4, 0), (Lb + ab - 4, 44), (Lb + 12, 70), (Lb - 6, 78), (Lb - 6, -64)]), C('#085059'), alpha=0.28)

    # long specular highlight streak along the upper body
    stroke(mg_path([(52, -62), (112, -60), (176, -58)]), 17, C('#A6ECE4'), 0.50)
    stroke(mg_path([(66, -61), (108, -60), (154, -59)]), 5.5, C('#E2FBF7'), 0.70)
    stroke(mg_path([(196, -22), (222, -24), (242, -14)]), 8, C('#8FE0D8'), 0.40)

    # ---- cream band + thin stripe wrapping the cylinder ----
    def band_poly(u0, u1, curve=10.0, vlim=84.0, steps=14):
        left = []
        right = []
        for i in range(steps + 1):
            v = -vlim + 2 * vlim * i / steps
            k = 1.0 - (v / Rm) ** 2
            left.append((u0 - curve * k, v))
            right.append((u1 - curve * k, v))
        return mg_path(right + left[::-1])

    band = band_poly(112, 141)
    fill(band, grad=lin(C('#FFF8E8'), C('#E6CBA2'), mg(0, -Rm)[0], mg(0, -Rm)[1], mg(0, Rm)[0], mg(0, Rm)[1]))
    fill(band_poly(163, 172, curve=8.0), grad=lin(C('#FFF6E4'), C('#E3C79E'), mg(0, -Rm)[0], mg(0, -Rm)[1], mg(0, Rm)[0], mg(0, Rm)[1]))
    # soft shade on the band's lower part
    stroke(mg_path([(104, 66), (132, 68)]), 26, C('#9F7245'), 0.20)

    # ---- opening rim ring ----
    a_rim = 47.0
    rim_out = [mg(a_rim * math.cos(2 * math.pi * i / 72), Rm * math.sin(2 * math.pi * i / 72)) for i in range(72)]
    fill(mg_path(ell(0, 0, a_rim + 9, Rm + 9, 0, 84)), MUG_OUT)
    fill(mg_path(ell(0, 0, a_rim, Rm, 0, 84)), grad=lin(C('#8AE1D8'), C('#1C979C'), mg(-a_rim, -Rm)[0], mg(-a_rim, -Rm)[1], mg(a_rim, Rm)[0], mg(a_rim, Rm)[1]))
    # rim inner shading ring (just outside the hole)
    fill(mg_path(ell(2, 2, 33.5, 75.5, 0, 64)), C('#0F7E86'), alpha=0.75)
    # rim highlight arc (top-left of the ring)
    arc = [mg(39.5 * math.cos(math.radians(a)), 79 * math.sin(math.radians(a))) for a in range(-158, -52, 6)]
    stroke(arc, 6.0, C('#C7F6F0'), 0.85)
    arc2 = [mg(39.5 * math.cos(math.radians(a)), 79 * math.sin(math.radians(a))) for a in range(-80, -56, 5)]
    stroke(arc2, 3.0, C('#F1FCFA'), 0.85)

    # ---- hole and dark coffee inside ----
    fill(mg_path(ell(0, 0, 27.5, 69.5, 0, 72)), C('#170C08'))
    fill(mg_path(ell(4, 8, 19.5, 58.0, 0, 64)), grad=lin(C('#5C3219'), C('#34190C'), mg(4, -50)[0], mg(4, -50)[1], mg(4, 66)[0], mg(4, 66)[1]))
    fill(mg_path(ell(9, 18, 11.0, 40.0, 0, 48)), C('#774424'), alpha=0.9)
    # glossy crescent on the coffee surface
    arc = [mg(9 + 8.0 * math.cos(math.radians(a)), 18 + 33.0 * math.sin(math.radians(a))) for a in range(30, 100, 6)]
    stroke(arc, 4.0, C('#D09A66'), 0.75)
    fill_ell(mg(4, -6)[0], mg(4, -6)[1], 2.6, 6.0, C('#E0B486'), alpha=0.8, rot=MUG_PHI)
    fill_ell(mg(2, -26)[0], mg(2, -26)[1], 1.8, 3.6, C('#C79564'), alpha=0.6, rot=MUG_PHI)

    # ---- bold handle loop welded to the top of the body ----
    hc_u, hc_v = 176.0, -110.0
    hr = 36.0
    hole_r = 24.5
    loop = [mg(hc_u + hr * math.cos(2 * math.pi * i / 48), hc_v + hr * math.sin(2 * math.pi * i / 48)) for i in range(48)]
    # see-through hole: table colour showing through the loop
    hx, hy = mg(hc_u, hc_v)
    hcen = mg(hc_u + hole_r, hc_v + hole_r)
    fill_ell(hx, hy, hole_r + 1.5, hole_r + 1.5, C('#B47C4A'), rot=MUG_PHI, n=48)
    fill_ell(hx, hy, hole_r, hole_r, grad=lin(C('#D8A773'), C('#BC8552'), hcen[0], hcen[1], 2 * hx - hcen[0], 2 * hy - hcen[1]), rot=MUG_PHI, n=48)
    fill_ell(hx - 5, hy - 6, hole_r * 0.62, hole_r * 0.62, C('#E9BF90'), alpha=0.55, rot=MUG_PHI, n=32)
    stroke(loop, 36, MUG_OUT, 1.0, closed=True)
    stroke(loop, 22, C('#1C9C9F'), 1.0, closed=True)
    # handle shading: darker upper-right arc, bright arc on upper-left
    arc_lo = [mg(hc_u + hr * math.cos(math.radians(a)), hc_v + hr * math.sin(math.radians(a))) for a in range(300, 351, 4)]
    stroke(arc_lo, 9, C('#0E747C'), 0.9)
    arc_hi = [mg(hc_u + hr * math.cos(math.radians(a)), hc_v + hr * math.sin(math.radians(a))) for a in range(186, 286, 5)]
    stroke(arc_hi, 6.5, C('#8FE3DA'), 0.88)
    arc_hi2 = [mg(hc_u + hr * math.cos(math.radians(a)), hc_v + hr * math.sin(math.radians(a))) for a in range(214, 268, 5)]
    stroke(arc_hi2, 3.0, C('#E8FBF8'), 0.9)
    # lower lip of the hole blends into the body's top edge line
    lip = [mg(hc_u + (hole_r - 0.5) * math.cos(math.radians(a)), hc_v + (hole_r - 0.5) * math.sin(math.radians(a))) for a in range(30, 151, 5)]
    stroke(lip, 9.0, MUG_OUT, 1.0)


# ----------------------------------------------------------------------------
# cat (tail, body, haunches, bib, legs, paws, head)
# ----------------------------------------------------------------------------
HEAD_X, HEAD_Y = 345.0, 348.0
TILT = math.radians(4.0)
CT = math.cos(TILT)
ST = math.sin(TILT)


def HT(poly):
    return [(HEAD_X + x * CT - y * ST, HEAD_Y + x * ST + y * CT) for x, y in poly]


def HE(cx, cy, rx, ry, rot=0.0, n=72):
    return ell(HEAD_X + cx * CT - cy * ST, HEAD_Y + cx * ST + cy * CT, rx, ry, TILT + rot, n)


TAIL_PATH = smooth([(534, 804), (558, 814), (574, 832), (577, 852), (564, 870), (540, 884), (504, 890)], samples=12)


def draw_tail(front=False):
    """Tail curling from behind the right hip around to the front.
    Back pass draws outline+fill (hidden under the body where it attaches);
    front pass repaints fill, highlights and stripes on the exposed part."""
    if not front:
        stroke(TAIL_PATH, 70, OUT)
        stroke(TAIL_PATH, 52, OR_R)
        return
    seg = subpath(TAIL_PATH, 0.22, 1.0, step=4)
    stroke(seg, 52, OR_R)
    # lighter top light along the outer sweep
    for frac in (0.28, 0.43, 0.56):
        x, y, tx, ty = path_at(TAIL_PATH, frac)
        nx, ny = ty, -tx  # upper/outer side
        stroke([(x + nx * 12, y + ny * 12), (x - nx * 4, y - ny * 4)], 19, OR_M, 0.85)
    # stripes across the tail near the curled tip
    for frac in (0.62, 0.72, 0.81, 0.89, 0.955):
        x, y, tx, ty = path_at(TAIL_PATH, frac)
        nx, ny = -ty, tx
        hl = 20.5
        stroke([(x - nx * hl, y - ny * hl), (x + nx * hl, y + ny * hl)], 15.5 if frac < 0.93 else 12.5, OR_DK)
    # warm cap highlight at the very tip
    x, y, tx, ty = path_at(TAIL_PATH, 0.975)
    stroke([(x, y), (x + tx * 1.5, y + ty * 1.5)], 15, OR_M, 0.55)


BODY_PTS = smooth([(345, 448), (430, 480), (502, 560), (540, 660), (552, 770), (535, 860), (470, 900),
                   (345, 905), (220, 900), (155, 860), (138, 770), (150, 660), (190, 560), (260, 480)], closed=True, samples=10)


def draw_cat_shadow():
    soft(345, 890, 328, 60, SHADOW, 0.24, inner=0.15)
    soft(345, 890, 290, 46, SHADOW, 0.36, inner=0.28)


def draw_body():
    # --- body silhouette ---
    o = offset(BODY_PTS, 9)
    fill(o, OUT)
    fill(BODY_PTS, grad=lin(C('#FBB35F'), C('#D6752A'), 150, 0, 555, 0))
    # soft right-side shading crescent
    fill(smooth([(500, 500), (548, 640), (552, 770), (528, 862), (470, 898), (540, 860), (562, 770), (556, 640)], closed=True, samples=8), C('#B8561A'), alpha=0.30)

    # --- haunches ---
    hl = ell(196, 790, 82, 112, math.radians(11))
    fill(offset(hl, 9), OUT)
    fill(hl, grad=lin(C('#F9AE58'), C('#CE6F28'), 122, 690, 268, 900))
    hr = ell(497, 788, 80, 108, math.radians(-11))
    fill(offset(hr, 9), OUT)
    fill(hr, grad=lin(C('#F09B44'), C('#C46522'), 420, 690, 566, 900))
    # haunch crease arcs
    for pts, col, wd, al in (([(236, 712), (206, 752), (198, 802), (214, 852), (246, 880)], C('#B85B1E'), 7.5, 0.9),
                              ([(188, 706), (158, 746), (150, 800), (166, 852), (196, 884)], C('#B85B1E'), 7.5, 0.9)):
        stroke(smooth(pts, samples=8), wd, col, al)
    # haunch highlights (left-up light)
    stroke(smooth([(150, 742), (154, 712), (176, 698)], samples=8), 9, C('#FFD085'), 0.55)
    stroke(smooth([(452, 696), (478, 694), (500, 712)], samples=8), 8, C('#FFC77A'), 0.4)
    # haunch stripes
    for pts, wd in (([(146, 790), (170, 778), (190, 778)], 14), ([(152, 828), (174, 818), (194, 820)], 13)):
        stroke(smooth(pts, samples=6), wd, OR_DK, 0.85)
    for pts, wd in (([(526, 760), (544, 770), (556, 790)], 13), ([(520, 800), (538, 808), (548, 826)], 12)):
        stroke(smooth(pts, samples=6), wd, C('#A94F1A'), 0.85)

    # --- shoulder/back stripes on body ---
    for pts, wd in (([(236, 548), (222, 580), (214, 612)], 17), ([(282, 522), (264, 550), (254, 578)], 15),
                    ([(452, 546), (468, 576), (476, 606)], 16), ([(408, 518), (424, 548), (432, 574)], 14)):
        p = smooth(pts, samples=8)
        stroke(p, wd, OR_SH, 0.9)

    # --- chin shadow on chest area (under head) ---
    soft(345, 512, 112, 30, C('#A7561F'), 0.42, inner=0.1)

    # --- cream chest / belly bib ---
    bib = smooth([(345, 486), (404, 514), (438, 596), (435, 690), (412, 764), (345, 800), (278, 764), (255, 690),
                  (252, 596), (286, 514)], closed=True, samples=9)
    fill(bib, grad=lin(C('#FFF6E6'), C('#EED3AE'), 0, 500, 0, 800))
    fill_ell(385, 700, 44, 90, C('#E7C8A1'), alpha=0.45, rot=0.18)
    stroke(smooth([(274, 560), (262, 610), (262, 670)], samples=8), 8, C('#FFF9EC'), 0.7)
    soft(345, 505, 108, 26, C('#B45E22'), 0.34, inner=0.15)

    # --- front legs (straight, tidy) ---
    for cx, col, cshade in ((314, C('#F7A950'), C('#E08A38')), (379, C('#EF9B43'), C('#D77F31'))):
        leg = smooth([(cx, 704), (cx - 2, 748), (cx - 1, 796), (cx + 1, 842)], samples=8)
        stroke(leg, 76, OUT)
        stroke(leg, 60, col)
        stroke(smooth([(cx - 13, 716), (cx - 15, 760), (cx - 13, 800)], samples=6), 13, C('#FFD08A'), 0.40)
        stroke(smooth([(cx + 15, 724), (cx + 17, 760), (cx + 15, 800)], samples=6), 14, cshade, 0.5)
        # little tabby leg bands
        stroke([(cx - 20, 770), (cx + 20, 772)], 9, col if col is not None else col, 0.0)
        stroke([(cx - 21, 766), (cx + 21, 768)], 8.5, OR_SH, 0.8)
        stroke([(cx - 21, 796), (cx + 21, 798)], 8.0, OR_SH, 0.7)

    # --- contact shadow right under the paws ---
    soft(347, 900, 104, 18, SHADOW, 0.4, inner=0.35)

    # --- neat cream paws, placed tidily together ---
    paws = ((313.5, 866, 46, 35, math.radians(-4)), (380.5, 866, 46, 35, math.radians(4)))
    for i, (px, py, prx, pry, prot) in enumerate(paws):
        paw = ell(px, py, prx, pry, prot)
        fill(offset(paw, 8.5), OUT)
        fill(paw, grad=lin(C('#FFF8EA'), C('#EACFA9'), px - 20, py - pry, px + 20, py + pry))
        # soft shading on inner/bottom
        fill_ell(px + (8 if i == 0 else -8), py + 12, 30, 13, C('#D9B78E'), alpha=0.55, rot=prot)
        fill_ell(px - 16, py - 14, 20, 9, C('#FFFFFF'), alpha=0.55, rot=prot)
        # toe lines
        for tx in ((-13, 11) if i == 0 else (-11, 13)):
            tpts = smooth([(px + tx * 0.75, py + 6), (px + tx * 0.95, py + 22), (px + tx * 0.8, py + 31)], samples=6)
            stroke(tpts, 4.2, C('#9B6E48'), 0.85)
        # small toe bumps shading at bottom edge
    # tiny shadow between paws
    soft(347, 880, 10, 22, C('#8F5E36'), 0.30, inner=0.2)


def draw_head():
    # ----- ears (behind head) -----
    ear_l = smooth([(-160, 14), (-158, -62), (-153, -108), (-134, -160), (-117, -197), (-104, -190), (-72, -156), (-40, -128), (-20, -102)], closed=True, samples=7)
    ear_r = [(-x, y) for x, y in ear_l][::-1]
    for ear, sgn in ((ear_l, -1), (ear_r, 1)):
        fill(HT(offset(ear, 10)), OUT)
        g = lin(C('#F9B05A'), C('#E28632'), HEAD_X + sgn * 60, HEAD_Y - 200, HEAD_X + sgn * 160, HEAD_Y - 20)
        fill(HT(ear), grad=g)
    inner_l = smooth([(-137, -34), (-132, -96), (-121, -164), (-96, -140), (-64, -112), (-58, -84), (-100, -52)], closed=True, samples=7)
    inner_r = [(-x, y) for x, y in inner_l][::-1]
    for inner, sgn in ((inner_l, -1), (inner_r, 1)):
        fill(HT(inner), grad=lin(C('#F7B3AA'), C('#EA9494'), HEAD_X + sgn * 80, HEAD_Y - 160, HEAD_X + sgn * 125, HEAD_Y - 40))
        # soft inner ear depth + rim light
        fill(HT([(sgn * 132, -88), (sgn * 122, -60), (sgn * 128, -100)]), C('#D98082'), alpha=0.55)
        stroke(HT(smooth([(sgn * 139, -44), (sgn * 133, -100), (sgn * 123, -152)], samples=8)), 5.5, C('#FFD6CC'), 0.75)
    # ear fluff tufts at inner edge
    for sgn in (-1, 1):
        for k in range(3):
            bx = sgn * (148 + 6 * k)
            by = -18 - 24 * k
            tuft = [(bx, by), (bx - sgn * 30, by - 14 - 2 * k), (bx - sgn * 4, by + 12)]
            fill(HT(tuft), C('#F9B45E') if sgn < 0 else C('#EE9A44'))

    # ----- head silhouette -----
    head = ell(0, 0, 170, 152, 0, 96)
    fill(HT(offset(head, 10)), OUT)
    fill(HT(head), grad=lin(C('#FBB55F'), C('#DD7F30'), HEAD_X - 172, HEAD_Y - 30, HEAD_X + 172, HEAD_Y + 30))
    # top-left highlight bloom
    soft(HEAD_X + (-66 * CT + 86 * ST), HEAD_Y + (-66 * ST - 86 * CT), 96, 66, C('#FFD48D'), 0.42, inner=0.0, rot=TILT - 0.48)
    # lower-right cheek gentle shade
    soft(HEAD_X + (120 * CT - 62 * ST), HEAD_Y + (120 * ST + 62 * CT), 78, 72, C('#C46222'), 0.36, inner=0.0)
    # rim light along upper-left edge (inside the outline)
    rim = [(170 * 0.985 * math.cos(math.radians(a)), 152 * 0.985 * math.sin(math.radians(a))) for a in range(186, 252, 4)]
    stroke(HT(rim), 7.5, C('#FFE1AC'), 0.75)
    rim2 = [(170 * 0.985 * math.cos(math.radians(a)), 152 * 0.985 * math.sin(math.radians(a))) for a in range(200, 232, 4)]
    stroke(HT(rim2), 3.5, C('#FFF3DA'), 0.8)

    # ----- forehead tabby stripes -----
    stripes = [((0, -151), (0, -94), 22, 6), ((-42, -136), (-32, -98), 17, 5), ((42, -136), (32, -98), 17, 5)]
    for (x0, y0), (x1, y1), w0, w1 in stripes:
        fill(HT(tapered(x0, y0, x1, y1, w0, w1, 8)), C('#C05E1D'))
        fill(HT(tapered(x0, y0 + 1, x1, y1 - 2, max(2, w0 * 0.35), 2, 6)), C('#D5772F'), alpha=0.65)
    # ----- cheek stripes -----
    for sgn in (-1, 1):
        for (x0, y0), (x1, y1), w0, w1 in (((sgn * 160, 8), (sgn * 116, 21), 14, 5.5), ((sgn * 160, 44), (sgn * 120, 54), 13, 5.5)):
            fill(HT(tapered(x0, y0, x1, y1, w0, w1, 8)), C('#C05E1D'))
            fill(HT(tapered(x0 - sgn * 2, y0 + 1, x1, y1 - 2, max(2, w0 * 0.32), 2, 6)), C('#D5772F'), alpha=0.6)

    # ----- cream muzzle and chin -----
    fill(HE(-30, 65, 52, 41, 0.12), C('#FFF5E3'))
    fill(HE(30, 65, 52, 41, -0.12), C('#FFF5E3'))
    fill(HE(0, 89, 55, 34), grad=lin(C('#FFF6E6'), C('#F1D9B8'), 0, 64, 0, 124))
    soft(HEAD_X + (28 * CT - 100 * ST), HEAD_Y + (28 * ST + 100 * CT), 46, 18, C('#D3AE85'), 0.42, inner=0.1, rot=TILT)
    # small muzzle highlight
    fill(HE(-28, 48, 22, 9, 0.2), C('#FFFFFF'), alpha=0.55)

    # ----- whisker pad dots -----
    for sgn in (-1, 1):
        for dx, dy, r in ((sgn * 47, 54, 3.4), (sgn * 35, 66, 3.2), (sgn * 50, 68, 3.0)):
            cx, cy = HEAD_X + dx * CT - dy * ST, HEAD_Y + dx * ST + dy * CT
            fill_ell(cx, cy, r, r, C('#8D5B38'), alpha=0.75, n=16)

    # ----- nose (rounded pink triangle) -----
    nose = smooth([(-20, 36), (-7, 33), (0, 34), (7, 33), (20, 36), (14, 47), (4, 57), (0, 59), (-4, 57), (-14, 47)], closed=True, samples=7)
    fill(HT(offset(nose, 3.6)), C('#7A3B2E'))
    fill(HT(nose), grad=lin(C('#F29AA0'), C('#DE6E7B'), HEAD_X - 16, HEAD_Y + 34, HEAD_X + 12, HEAD_Y + 60))
    fill(HT(ell(-7, 40, 6.5, 3.2, 0.35, 18)), C('#FFD3D3'), alpha=0.8)
    fill(HT(ell(5, 52, 5.0, 2.2, 0.25, 16)), C('#C25B6A'), alpha=0.7)

    # ----- flat deadpan mouth (no smile) -----
    mcol = C('#4A2A18')
    stroke(HT(smooth([(0, 59), (0, 66), (0, 73)], samples=5)), 5.2, mcol)
    stroke(HT(smooth([(-1, 73), (-9, 75), (-19, 77.5)], samples=6)), 5.0, mcol)
    stroke(HT(smooth([(1, 73), (9, 75), (19, 77.5)], samples=6)), 5.0, mcol)

    # ----- huge wide innocent eyes -----
    for sgn in (-1, 1):
        ex, ey = sgn * 74, -14
        # outline
        fill(HE(ex, ey, 56, 60, 0), C('#38200F'))
        # bright sclera
        fill(HE(ex, ey, 49.5, 53.5, 0, 72), grad=lin(C('#FFFFFF'), C('#F1E2CC'), HEAD_X + ex * CT + 18, HEAD_Y + (ey - 54) * CT, HEAD_X + ex * CT - 8, HEAD_Y + (ey + 54) * CT))
        # subtle top lash-line thickness inside the outline
        arc = [(ex + 48 * math.cos(math.radians(a)), ey + 52 * math.sin(math.radians(a))) for a in range(202, 339, 5)]
        stroke(HT(arc), 4.6, C('#38200F'), 0.95)
        # big dark pupil, centred for a straight deadpan stare at the viewer
        px, py = ex - sgn * 1.0, ey + 2.0
        fill(HE(px, py, 37.5, 42.0, 0, 72), grad=lin(C('#20110B'), C('#33200F'), HEAD_X + ex * CT, HEAD_Y + (ey - 40) * CT, HEAD_X + ex * CT, HEAD_Y + (ey + 44) * CT))
        # warm lower iris glow
        fill(HE(px + sgn * 2, py + 8, 28, 28, 0, 48), C('#6C4526'), alpha=0.45)
        fill(HE(px, py - 2, 32, 36, 0, 48), grad=lin(C('#1D0F0A'), C('#2B1910'), HEAD_X + ex * CT, HEAD_Y + (ey - 38) * CT, HEAD_X + ex * CT, HEAD_Y + (ey + 14) * CT))
        # two crisp white highlights each
        fill(HE(px - 13.5, py - 16.5, 12.5, 13.0, 0, 36), C('#FFFFFF'))
        fill(HE(px + 13.0, py + 14.0, 6.2, 6.2, 0, 28), C('#FFFFFF'))
        fill(HE(px - 15.0, py + 22.0, 3.2, 3.2, 0, 20), C('#FFF2E0'), alpha=0.60)
        # thin eyelid line above the eye
        lid = [(ex - 43, ey - 55), (ex - 16, ey - 70), (ex + 16, ey - 70), (ex + 43, ey - 55)]
        stroke(HT(smooth(lid, samples=8)), 5.0, C('#7C4A28'), 0.95)
        # raised "who, me?" eyebrow, high above the eye
        brow = [(ex - sgn * 22, ey - 100), (ex - sgn * 15, ey - 110), (ex - sgn * 2, ey - 116), (ex + sgn * 12, ey - 111)]
        bp = smooth(brow, samples=8)
        stroke(HT(bp), 8.6, C('#9E4E1D'), 1.0)
        stroke(HT(smooth([(brow[0][0] - sgn * 2, brow[0][1] - 2), (brow[1][0] - sgn * 3, brow[1][1] - 2), (brow[2][0] - sgn * 2, brow[2][1] - 2)], samples=6)), 3.0, C('#D28544'), 0.75)

    # ----- long white whiskers (3 per side), dark under-stroke then white -----
    for sgn in (-1, 1):
        wsets = [([(sgn * 70, 56), (sgn * 142, 44), (sgn * 208, 26), (sgn * 250, 8)], 9.5, 6.4),
                 ([(sgn * 74, 66), (sgn * 150, 68), (sgn * 214, 62), (sgn * 264, 54)], 9.5, 6.4),
                 ([(sgn * 70, 78), (sgn * 142, 92), (sgn * 200, 104), (sgn * 240, 114)], 9.0, 6.0)]
        for pts, w_out, w_in in wsets:
            sp = smooth(pts, samples=9)
            stroke(HT(sp), w_out + 1.5, C('#805030'), 0.62)
            stroke(HT(sp), w_in + 0.3, C('#FFFDF6'), 1.0)
            # warm edge shade under the whisker
            stroke(HT([(x, y + 1.9) for x, y in sp]), w_in * 0.45, C('#D9C2A4'), 0.45)


# ----------------------------------------------------------------------------
# final touches + PNG writer
# ----------------------------------------------------------------------------
def finish():
    # gentle warm vignette
    cx = cy = 512.0
    x0 = y0 = 0
    for y in range(H):
        dy = (y + 0.5 - cy) / 610.0
        dy2 = dy * dy
        base = y * W
        for x in range(W):
            dx = (x + 0.5 - cx) / 610.0
            d = math.sqrt(dx * dx + dy2)
            if d <= 0.62:
                continue
            t = (d - 0.62) / (1.08 - 0.62)
            if t > 1.0:
                t = 1.0
            k = 1.0 - 0.13 * t * t * (3.0 - 2.0 * t)
            ia = base + x
            R[ia] *= k
            G[ia] *= k
            B[ia] *= k


def png_bytes():
    rows = bytearray()
    for y in range(H):
        rows.append(0)
        base = y * W
        for x in range(base, base + W):
            r = R[x]; g = G[x]; b = B[x]
            rows.append(0 if r <= 0.0 else (255 if r >= 1.0 else int(r * 255.0 + 0.5)))
            rows.append(0 if g <= 0.0 else (255 if g >= 1.0 else int(g * 255.0 + 0.5)))
            rows.append(0 if b <= 0.0 else (255 if b >= 1.0 else int(b * 255.0 + 0.5)))

    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack('>IIBBBBB', W, H, 8, 2, 0, 0, 0)
    comp = zlib.compress(bytes(rows), 9)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', comp) + chunk(b'IEND', b'')


def render_scene():
    draw_background()
    # warm light patch so the coffee paw prints read clearly on the wood
    soft(455, 952, 132, 56, C('#FFE3BC'), 0.38, inner=0.25)
    # cat ground shadow
    draw_cat_shadow()
    # spill on the table (cat, tail and mug sit in front of it)
    draw_puddle()
    draw_splash_crown()
    draw_droplets()
    # tail far pass (outline + fill; its root tucks behind the body)
    draw_tail(False)
    # body, haunches, bib, legs, paws
    draw_body()
    # head
    draw_head()
    # tail front pass: stripes + tip resting neatly beside the paws
    draw_tail(True)
    # coffee paw prints leading from the spill toward the cat's neat paws
    draw_pawprints()
    # mug shadow and mug
    draw_mug_shadow()
    draw_mug()
    # faint steam rising from puddle and mouth
    draw_steam()
    finish()


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else '/output/entry.png'
    render_scene()
    data = png_bytes()
    d = os.path.dirname(os.path.abspath(out))
    os.makedirs(d, exist_ok=True)
    with open(out, 'wb') as f:
        f.write(data)


if __name__ == '__main__':
    main()
