import math
import os
import sys
import time

print("renderer based on butterfly.py by @edjonesv", flush=True)
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import numpy as np
import pygame

W, H = 960, 760
FONT_SIZE = 10
FPS_RECORD = 30
DURATION = 16.0
MESSAGE = "ascend "
TYPED = "ascend()"
RAMP = ".:;=+*xo%#&@"
GLITCH = "01<>{}[]#$%&*+=?!ABXZ"
BG = (0, 0, 0)
SCALE = 270
CY = H * 0.50
CAM = 5.0
LIGHT = np.array([-0.55, 0.55, 0.65])
T_CRACK, T_OPEN, T_ARM, T_END = 3.0, 5.0, 8.6, 13.2

RECORD = "--record" in sys.argv
OUT_DIR = "frames"
if RECORD:
    os.makedirs(OUT_DIR, exist_ok=True)

pygame.init()
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("ascend.py")
font = pygame.font.SysFont("consolas,menlo,dejavusansmono,liberationmono,couriernew", FONT_SIZE, bold=True)
cw, ch = font.size("M")
COLS, ROWS = W // cw, H // ch

RAMP_ARR = np.array(list(RAMP))
LETTERS = np.array([c for c in MESSAGE if c != " "])
MSG_GRID = np.array([[MESSAGE[(r * COLS + c) % len(MESSAGE)] for c in range(COLS)] for r in range(ROWS)])
rng = np.random.default_rng(7)
SETTLE = 0.10 + rng.random((ROWS, COLS)) * 0.3
PID = rng.integers(0, 1_000_000, 400_000)
JIT = np.stack([np.sin(PID * 12.9898), np.sin(PID * 78.233), np.sin(PID * 37.719)], -1)


def ss(a, b, x):
    k = np.clip((x - a) / (b - a), 0.0, 1.0)
    return k * k * (3 - 2 * k)


def lerp(a, b, k):
    return a + (b - a) * k


def normals(p):
    n = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1))
    return (n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)).reshape(-1, 3)


def ell(c, r, nu=36, nv=56):
    th = np.linspace(0.02, math.pi - 0.02, nu)[:, None]
    ph = np.linspace(0, 2 * math.pi, nv)[None, :]
    u = np.stack([np.sin(th) * np.cos(ph), np.cos(th) + 0 * ph, np.sin(th) * np.sin(ph)], -1).reshape(-1, 3)
    n = u / np.array(r)
    return u * np.array(r) + np.array(c), n / np.linalg.norm(n, axis=1, keepdims=True)


def tube(a, b, r0, r1, ns=40, na=24):
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    d /= np.linalg.norm(d)
    ref = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
    e1 = np.cross(d, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    s = np.linspace(0, 1, ns)[:, None]
    ph = np.linspace(0, 2 * math.pi, na, endpoint=False)[None, :]
    n = np.cos(ph)[..., None] * e1 + np.sin(ph)[..., None] * e2
    n = np.broadcast_to(n, (ns, na, 3))
    rad = (r0 + (r1 - r0) * s)[:, :, None]
    P = (a + (b - a) * s)[:, None, :] + rad * n
    return P.reshape(-1, 3), n.reshape(-1, 3)


# ---------------------------------------------------------------- static body
COAT_C, SKIN_C, HAIR_C = np.array([0.20, 0.22, 0.30]), np.array([0.55, 0.52, 0.52]), np.array([0.80, 0.85, 0.93])
BODY = []


def body(pn, col, ao=0.9):
    BODY.append((pn[0], pn[1], np.array(col, float), ao))


body(ell((0.02, 0.82, 0.0), (0.082, 0.10, 0.088)), HAIR_C, 1.0)           # head + hair cap
body(tube((0, 0.72, 0), (0, 0.60, 0), 0.035, 0.045, 8, 14), SKIN_C)       # neck
body(ell((0, 0.54, 0), (0.17, 0.11, 0.09)), COAT_C)                       # shoulders
body(tube((0, 0.55, 0), (0, 0.18, 0), 0.105, 0.075, 30, 24), COAT_C)      # torso
body(tube((0.16, 0.52, 0.0), (0.17, 0.24, 0.03), 0.042, 0.034, 20, 14), COAT_C)   # far arm
body(tube((0.17, 0.24, 0.03), (0.16, -0.02, 0.06), 0.034, 0.03, 20, 14), COAT_C)
body(ell((0.16, -0.04, 0.06), (0.032, 0.04, 0.03), 12, 16), (0.1, 0.1, 0.12))
for sx in (-0.07, 0.07):
    body(ell((sx, -0.93, 0.04), (0.055, 0.035, 0.10), 14, 20), (0.12, 0.12, 0.15))
COAT = tube((0, 0.22, 0), (0, -0.90, 0), 0.095, 0.23, 70, 40)

# ------------------------------------------------------------------ feather bud / wing
K, SS_, SW_ = 16, 120, 9
SV = np.linspace(0, 1, SS_)[:, None] * np.ones((1, SW_))
WV = np.ones((SS_, 1)) * np.linspace(-1, 1, SW_)[None, :]
PROF = np.sin(np.pi * np.clip(SV, 0, 1) ** 0.7) ** 0.7 * (1 - 0.3 * SV)
RIB = 0.75 + 0.55 * np.exp(-(WV / 0.25) ** 2)
STRIP_R = rng.random((K, SS_ * SW_))
FEATHER_C = np.array([0.22, 0.25, 0.36])
SEAM_C = np.array([0.65, 0.95, 1.0])


def strip(k, u, t, wscale, flap):
    phi = 2 * math.pi * k / K
    rad = np.array([math.sin(phi), 0, math.cos(phi)])
    tang = np.array([math.cos(phi), 0, -math.sin(phi)])
    s = SV
    r = 0.10 * (1 - s) + 0.20 * np.sin(np.pi * s) ** 0.9
    Pw = np.stack([rad[0] * r, -0.95 + 1.95 * s, rad[2] * r], -1)
    if k < K // 2:
        j = k / 7
        beta = math.radians(50 + 68 * j) + flap
        D = np.array([math.sin(beta), math.cos(beta), -0.1])
        L = (0.85 + 0.40 * math.sin(math.pi * (0.2 + 0.6 * j))) * wscale
        root, hw1, curv = np.array([0.12, 0.50, -0.14]), 0.15, -0.15
    else:
        j = (k - 8) / 7
        g = math.radians(25 + 55 * j)
        D = np.array([-math.sin(g), math.cos(g), 0.25])
        L, root, hw1, curv = 1.2, np.array([-0.35 - 0.5 * j, 0.7, 0.2]), 0.09, 0.2
    D = D / np.linalg.norm(D)
    perp = np.array([-D[1], D[0], 0.0])
    perp /= np.linalg.norm(perp)
    Pf = root + D * (L * s)[..., None] + perp * (curv * s ** 2)[..., None]
    peel = 0.28 * math.sin(math.pi * u) * np.sin(np.pi * s * 0.9 + 0.2)
    P = (1 - u) * Pw + u * Pf + peel[..., None] * rad
    B = (1 - u) * tang + u * perp
    B = B / (np.linalg.norm(B) + 1e-9)
    hw = (1 - u) * 0.085 + u * hw1
    P = P + (WV * hw * PROF)[..., None] * B
    N = normals(P)
    ge = float(ss(T_CRACK, T_OPEN, t)) * (1 - u) ** 0.5
    glow = ss(0.55, 1.0, np.abs(WV)) * ge
    col = FEATHER_C * RIB[..., None] * (1 - glow[..., None]) + SEAM_C * glow[..., None]
    ao = 0.5 + 0.5 * s ** 0.5
    reveal = (SV <= float(ss(1.0, 3.0, t)) * 1.001).reshape(-1)
    fade, fly = reveal.astype(float), np.zeros(SS_ * SW_, bool)
    if k >= K // 2:
        fade = fade * (STRIP_R[k] < 1 - ss(0.45, 1.0, u))
        fly = STRIP_R[k] < ss(0.3, 0.8, u) * 0.9
    return P.reshape(-1, 3), N, col.reshape(-1, 3), ao.reshape(-1), fade, fly, glow.reshape(-1)


# ------------------------------------------------------------------ scene
def scene(t):
    P, N, C, A, F, Y, G = [], [], [], [], [], [], []

    def add(p, n, c, a=0.9, f=1.0, y=False, g=0.0):
        m = len(p)
        P.append(p); N.append(n)
        C.append(np.broadcast_to(c, (m, 3)))
        A.append(np.broadcast_to(a, (m,)))
        F.append(np.broadcast_to(np.asarray(f, float), (m,)))
        Y.append(np.broadcast_to(np.asarray(y, bool), (m,)))
        G.append(np.broadcast_to(np.asarray(g, float), (m,)))

    if t > 1.0:
        flap = math.radians(4) * math.sin(1.5 * t) * float(ss(8, 9, t))
        wscale = (1 + 0.10 * float(ss(9.0, 10.8, t))) * (1 + 0.015 * math.sin(2 * t))
        for k in range(K):
            u = float(ss(T_OPEN + 0.07 * k, T_OPEN + 0.07 * k + 2.2, t))
            p, n, c, a, f, y, g = strip(k, u, t, wscale, flap)
            add(p, n, c, a, f, y, g)

    ff = float(ss(4.3, 5.5, t))
    if ff > 0:
        for p, n, c, a in BODY:
            add(p, n, c, a, ff)
        cp = COAT[0].copy()
        low = np.clip((0.2 - cp[:, 1]) / 1.1, 0, 1)
        cp[:, 2] += 0.06 * np.sin(t * 1.6 + cp[:, 1] * 4) * low
        cp[:, 0] += (0.08 + 0.03 * math.sin(t * 1.1)) * low ** 1.5
        add(cp, COAT[1], COAT_C, 0.9, ff)

        # hair ribbons
        s = np.linspace(0, 1, 60)[:, None]
        for i, a in enumerate(np.linspace(-0.9, 0.9, 14)):
            root = np.array([0.05, 0.84 + 0.06 * a, 0.07 * a])
            d = np.array([0.45, -0.9]); d /= np.linalg.norm(d)
            Ls = 1.1 + 0.25 * math.cos(3 * a)
            x = root[0] + d[0] * Ls * s + 0.28 * s ** 1.5 + 0.05 * np.sin(5 * s - t * 2.2 + 3 * a) * s
            y = root[1] + d[1] * Ls * s
            z = root[2] + 0.08 * np.sin(4 * s - t * 1.8 + 5 * a) * s
            w = np.array([-1, 0, 1])[None, :] * 0.011 * (1 - 0.6 * s)
            pts = np.stack([x + w * 0.9, y + w * 0.45, z + 0 * w], -1).reshape(-1, 3)
            add(pts, np.tile([0.0, 0.0, 1.0], (len(pts), 1)), HAIR_C * 0.75, 0.8, ff)

        # sword arm + blade
        p = float(ss(T_ARM, T_ARM + 2.8, t))
        pe, ph = float(ss(0.0, 0.8, p)), float(ss(0.1, 1.0, p))
        Sh = np.array([-0.15, 0.52, 0.0])
        E = lerp(np.array([-0.19, 0.24, 0.04]), np.array([-0.38, 0.52, 0.06]), pe)
        Hd = lerp(np.array([-0.18, 0.0, 0.07]), np.array([-0.62, 0.50, 0.10]), ph)
        add(*tube(Sh, E, 0.045, 0.040, 24, 14), COAT_C, 0.9, ff)
        add(*tube(E, Hd, 0.040, 0.032, 24, 14), COAT_C, 0.9, ff)
        add(*ell(Hd, (0.035, 0.035, 0.035), 12, 16), (0.1, 0.1, 0.12), 0.9, ff)
        ang = math.radians(lerp(-100, 172, ph))
        d = np.array([math.cos(ang), math.sin(ang), 0.0])
        pr = np.array([-d[1], d[0], 0.0])
        rev = float(ss(0.2, 0.75, p))
        Lb = 1.25 * rev
        if Lb > 0.02:
            sv = np.linspace(0, 1, 900)[:, None]
            wv = np.linspace(-1, 1, 7)[None, :]
            hw = 0.05 * (1 - sv ** 10) + 0.004
            pts = (Hd + d * (Lb * sv)[..., None] + pr * (hw * wv)[..., None]).reshape(-1, 3)
            glint = float(ss(10.8, 11.3, t)) * (1 - float(ss(11.3, 12.4, t)))
            g = np.broadcast_to((sv > 0.93) * glint * 1.2 + 0 * wv, (900, 7)).reshape(-1)
            add(pts, np.tile([0.0, 0.0, 1.0], (len(pts), 1)), np.array([0.9, 0.95, 1.0]), 1.35, ff, False, g)
        add(*tube(Hd - d * 0.2, Hd, 0.018, 0.018, 10, 8), (0.1, 0.1, 0.14), 0.9, ff)
        add(*tube(Hd + d * 0.01 + pr * 0.05, Hd + d * 0.01 - pr * 0.05, 0.012, 0.012, 10, 8), (0.7, 0.75, 0.8), 1.0, ff)

    if not P:
        return None
    pos, nrm, col, ao, fade, fly, glow = [np.concatenate(x) for x in (P, N, C, A, F, Y, G)]
    n = len(pos)
    pid, jit = PID[:n], JIT[:n]
    dd = float(ss(T_END, T_END + 2.2, t))
    if dd > 0:
        fade = fade * ((pid % 100) < 100 - 97 * float(ss(T_END + 0.6, T_END + 2.1, t)))
        fly = fly | ((pid % 1000) / 1000 < float(ss(T_END, T_END + 1.4, t)))
        pos = pos + jit * np.array([0.25, 0.3, 0.3]) * dd ** 1.3 + np.array([0, 0.5 * dd ** 2, 0])
    return pos, nrm, col, ao, fade, fly, pid, glow


def rasterize(t):
    res = scene(t)
    if res is None:
        sh = (ROWS, COLS)
        return np.zeros(sh), np.zeros(sh + (3,)), np.full(sh, -3.0), np.zeros(sh, bool), np.zeros(sh, int)
    pos, nrm, col, ao, fade, flying, pid, glow = res
    cam_y = -0.50 + 0.62 * float(ss(1.0, 10.0, t))
    cam_x = -0.2 * float(ss(6.0, 11.0, t))
    depth, nd = pos[:, 2], nrm[:, 2]
    nrm = np.where((nd < 0)[:, None], -nrm, nrm)
    nd = np.abs(nd)
    diff = np.maximum(nrm @ LIGHT_N, 0)
    spec = np.maximum(nrm @ HALF, 0) ** 22
    lum = (0.30 + 0.95 * diff + 0.9 * (1 - nd) ** 2) * (0.25 + 0.75 * ao) + 0.6 * glow
    dof = 0.55 + 0.45 * np.clip((depth + 0.8) / 1.6, 0, 1)
    sheen = (0.45 * spec * np.clip(ao, 0, 1))[:, None]
    rgb = (col * lum[:, None] * 1.25 + sheen) * (dof * fade)[:, None]
    lumt = np.clip((lum * (0.35 + 0.65 * col.max(1)) + 0.45 * spec * ao) * dof * fade, 0, 1)

    k = CAM / np.maximum(CAM - depth, 0.1)
    c = np.floor((W / 2 + (pos[:, 0] - cam_x) * k * SCALE) / cw).astype(int)
    r = np.floor((CY - (pos[:, 1] - cam_y) * k * SCALE) / ch).astype(int)
    ok = (depth < CAM - 0.12) & (c >= 0) & (c < COLS) & (r >= 0) & (r < ROWS) & (fade > 0)
    idx = np.nonzero(ok)[0]
    ids = r[idx] * COLS + c[idx]
    order = np.argsort(-depth[idx], kind="stable")
    uid, first = np.unique(ids[order], return_index=True)
    win = idx[order[first]]

    m = ROWS * COLS
    Lg, Cg, Dg = np.zeros(m), np.zeros((m, 3)), np.full(m, -3.0)
    Fg, Pg = np.zeros(m, bool), np.zeros(m, int)
    Lg[uid], Cg[uid], Dg[uid], Fg[uid], Pg[uid] = lumt[win], rgb[win], depth[win], flying[win], pid[win]
    sh = (ROWS, COLS)
    return Lg.reshape(sh), Cg.reshape(sh + (3,)), Dg.reshape(sh), Fg.reshape(sh), Pg.reshape(sh)


LIGHT_N = LIGHT / np.linalg.norm(LIGHT)
HALF = (LIGHT_N + np.array([0, 0, 1.0])) / np.linalg.norm(LIGHT_N + np.array([0, 0, 1.0]))


def edge_chars(filled, D):
    F = np.where(filled, D, -3.0)
    Fp = np.pad(F, 1, constant_values=-3.0)
    nbs = [Fp[1:-1, 2:], Fp[1:-1, :-2], Fp[2:, 1:-1], Fp[:-2, 1:-1]]
    jump = np.max([np.abs(F - nb) for nb in nbs], axis=0)
    edge = filled & (jump > 0.28) & ((jump > 1.8) | (F >= np.max(nbs, axis=0)))
    gx = (Fp[1:-1, 2:] - Fp[1:-1, :-2]) / cw
    gy = (Fp[2:, 1:-1] - Fp[:-2, 1:-1]) / ch
    a = np.degrees(np.arctan2(-gx, -gy)) % 180
    ech = np.select([(a < 22.5) | (a >= 157.5), a < 67.5, a < 112.5], ["-", "/", "|"], "\\")
    return edge, ech


XG = (np.arange(COLS)[None, :] * cw) / W * 3.0
YG = (np.arange(ROWS)[:, None] * ch) / H * 2.2


def clouds(t):
    n = (np.sin(XG * 2.1 + YG * 1.3 + t * 0.15) + 0.7 * np.sin(XG * 3.7 - YG * 2.2 - t * 0.22)
         + 0.4 * np.sin(XG * 6.3 + YG * 5.1 + t * 0.31) + 0.6 * np.sin(YG * 3.0 + XG * 0.8 - t * 0.1) + 0.35 * np.sin(XG * 11.0 - YG * 7.0 + t * 0.4))
    n = (n + 3.05) / 6.1
    b = np.clip((n - 0.35) * 1.7, 0, 1) ** 1.4 * (0.25 + 0.5 * (1 - YG / 2.2))
    b = b * float(ss(1.0, 2.5, t)) * (1 - float(ss(T_END + 0.5, T_END + 2.2, t)))
    return b


def text_layer(t, gen):
    row = int(CY / ch)
    out, blink = [], (t * 2.2) % 1 < 0.55
    c0 = COLS // 2 - len(TYPED) // 2
    if t < 0.3:
        if blink:
            out.append(("_", COLS // 2, row, TXT))
    elif t < 1.0:
        n = int((t - 0.3) / 0.6 * len(TYPED)) + 1
        for i, c in enumerate(TYPED[:n] + "_"):
            out.append((c, c0 + i, row, TXT))
    elif t < 1.4:
        f = 1 - (t - 1.0) / 0.4
        for i, c in enumerate(TYPED):
            if gen.random() < 0.6:
                c = GLITCH[gen.integers(len(GLITCH))]
            if gen.random() < f:
                v = int(255 * f)
                out.append((c, c0 + i, row, (int(v * 0.5), int(v * 0.8), v)))
    elif t > T_END + 2.3 and blink:
        out.append(("_", COLS // 2, row, TXT))
    return out


TXT = (220, 230, 255)
glyph_cache = {}


def glyph(c, rgb):
    key = (c, rgb)
    s = glyph_cache.get(key)
    if s is None:
        s = glyph_cache[key] = font.render(c, True, rgb)
    return s


def main():
    gen = np.random.default_rng(5)
    first_on = np.full((ROWS, COLS), np.inf)
    start = time.perf_counter()
    frame, last_t = 0, 0.0
    clock = pygame.time.Clock()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                start = time.perf_counter()
        t = frame / FPS_RECORD if RECORD else (time.perf_counter() - start) % DURATION
        if t < last_t:
            first_on[:] = np.inf
        last_t = t

        screen.fill(BG)
        blits = []
        Lg, Cg, Dg, Fg, Pg = rasterize(t)
        filled = Lg > 0.03

        cb = clouds(t)
        for rr, cc in zip(*(a.tolist() for a in np.nonzero((cb > 0.07) & ~filled))):
            b = float(cb[rr, cc])
            rgb = tuple(int(min(255, v * b * 0.9) // 16 * 16) for v in (150, 170, 200))
            blits.append((glyph(RAMP[min(len(RAMP) - 1, int(b * 9))], rgb), (cc * cw, rr * ch)))

        edge, ech = edge_chars(filled, Dg)
        edge &= ~Fg
        chars = RAMP_ARR[np.clip((Lg * (len(RAMP) - 1)).astype(int), 0, len(RAMP) - 1)]
        chars = np.where(Lg > 0.80, MSG_GRID, chars)
        chars = np.where(edge, ech, chars)
        chars = np.where(Fg, LETTERS[Pg % len(LETTERS)], chars)
        colr = np.where(edge[..., None], Cg * 1.4 + np.array([0.10, 0.16, 0.24]), Cg)
        if t < 7.0:
            first_on[filled & np.isinf(first_on)] = t
            first_on[~filled] = np.inf
            glitching = filled & ~Fg & ((t - first_on) < SETTLE)
            colr = np.where(glitching[..., None], colr * 0.5 + 0.45, colr)
        else:
            glitching = np.zeros_like(filled)
        colr = (np.clip(colr, 0, 1) * 255 // 10 * 10).astype(int)
        for rr, cc in zip(*(a.tolist() for a in np.nonzero(filled))):
            c = GLITCH[gen.integers(len(GLITCH))] if glitching[rr, cc] else str(chars[rr, cc])
            rgb = tuple(colr[rr, cc].tolist())
            if c == " " or rgb == (0, 0, 0):
                continue
            blits.append((glyph(c, rgb), (cc * cw, rr * ch)))
        for c, cc, rr, rgb in text_layer(t, gen):
            blits.append((glyph(c, rgb), (cc * cw, rr * ch)))
        screen.blits(blits, doreturn=False)

        for div in (5, 18):
            small = pygame.transform.smoothscale(screen, (W // div, H // div))
            screen.blit(pygame.transform.smoothscale(small, (W, H)), (0, 0), special_flags=pygame.BLEND_ADD)
        pygame.display.flip()

        if RECORD:
            pygame.image.save(screen, f"{OUT_DIR}/f_{frame:04d}.png")
            if frame + 1 >= int(DURATION * FPS_RECORD):
                pygame.quit()
                return
        else:
            clock.tick(60)
        frame += 1


if __name__ == "__main__":
    main()
