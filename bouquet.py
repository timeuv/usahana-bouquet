"""High-Detail Procedural 3D White & Pink Rose Bouquet with Usahana.

Pure Python + NumPy 3D geometry generator designed to run directly in the web
browser via Pyodide WebAssembly.
"""

from __future__ import annotations

import math
import numpy as np

TAU = 2.0 * math.pi

# --- Material IDs ------------------------------------------------------------
EMPTY_M = 0
ROSE_PINK_M = 1
ROSE_WHITE_M = 2
LEAF_M = 3
PAPER_M = 4
RIBBON_M = 5
USAHANA_M = 6
FACE_M = 7
SPARKLE_M = 8

# --- Color Palette (RGB 0..255) ----------------------------------------------
# Pink Roses (deep raspberry throat -> romantic pink -> pearl blush rim)
PINK_DEEP = np.array([156, 22, 74], dtype=np.float32)
PINK_MID = np.array([242, 98, 148], dtype=np.float32)
PINK_SOFT = np.array([255, 168, 200], dtype=np.float32)
PINK_RIM = np.array([255, 228, 238], dtype=np.float32)

# White / Ivory Roses (warm blush-champagne core -> porcelain white -> pure rim)
WHITE_DEEP = np.array([196, 156, 166], dtype=np.float32)
WHITE_MID = np.array([247, 239, 235], dtype=np.float32)
WHITE_PURE = np.array([255, 255, 255], dtype=np.float32)
WHITE_BLUSH = np.array([255, 228, 238], dtype=np.float32)

# Foliage & Baby's Breath
LEAF_DARK = np.array([18, 56, 28], dtype=np.float32)
LEAF_MID = np.array([54, 122, 62], dtype=np.float32)
LEAF_LIGHT = np.array([118, 170, 78], dtype=np.float32)
BABY_WHITE = np.array([255, 250, 242], dtype=np.float32)

# Kraft Wrapping Paper & Satin Pink Ribbon
PAPER_DARK = np.array([142, 100, 70], dtype=np.float32)
PAPER_LIGHT = np.array([248, 224, 190], dtype=np.float32)
PAPER_EDGE = np.array([255, 246, 224], dtype=np.float32)
RIBBON_DARK = np.array([186, 70, 108], dtype=np.float32)
RIBBON_LIGHT = np.array([255, 178, 200], dtype=np.float32)

# Usahana Official Palette
USA_CREAM = np.array([255, 248, 200], dtype=np.float32)
USA_BLUE = np.array([0, 126, 214], dtype=np.float32)
USA_PINK = np.array([240, 66, 134], dtype=np.float32)
USA_ORANGE = np.array([250, 144, 10], dtype=np.float32)
USA_YELLOW = np.array([255, 228, 48], dtype=np.float32)
USA_SKY = np.array([108, 204, 252], dtype=np.float32)
USA_PURPLE = np.array([162, 146, 208], dtype=np.float32)
USA_GREEN = np.array([88, 192, 98], dtype=np.float32)
USA_TAIL = np.array([255, 250, 228], dtype=np.float32)

# Studio Lighting Constants
KEY_LIGHT = np.array([-0.55, 0.56, 0.62], dtype=np.float32)
KEY_LIGHT /= np.linalg.norm(KEY_LIGHT)
SUN_TINT = np.array([255.0, 244.0, 232.0], dtype=np.float32) / 255.0
SHADE_TINT = np.array([232.0, 214.0, 228.0], dtype=np.float32) / 255.0
OUTLINE = 0.42
OCCLUSION = 0.50
TRANSLUCENCY = 0.40


# --- Math, Curves & Uniform Surface Samplers ---------------------------------
def smoothstep(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mixcolor(a, b, t):
    t_arr = np.asarray(t, dtype=np.float32)
    if t_arr.ndim == 0:
        return a * (1.0 - t_arr) + b * t_arr
    return a + (b - a) * t_arr[..., None]


def normalize(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def basis_from_up(up):
    up = normalize(up)
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(np.dot(up, ref))) > 0.94:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    right = normalize(np.cross(up, ref))
    fwd = normalize(np.cross(right, up))
    return np.stack([right, up, fwd], axis=0)


def rot_xyz(rx=0.0, ry=0.0, rz=0.0):
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return (mz @ my @ mx).astype(np.float32)


def bezier(points, n: int) -> np.ndarray:
    p = np.asarray(points, dtype=np.float32)
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    return (
        (1 - t) ** 3 * p[0]
        + 3 * t * (1 - t) ** 2 * p[1]
        + 3 * t ** 2 * (1 - t) * p[2]
        + t ** 3 * p[3]
    )


def path_length(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def resample(path: np.ndarray, n: int) -> np.ndarray:
    old = np.linspace(0.0, 1.0, len(path), dtype=np.float32)
    new = np.linspace(0.0, 1.0, n, dtype=np.float32)
    return np.stack([np.interp(new, old, path[:, k]) for k in range(3)], axis=1).astype(np.float32)


def surface_grid(x, y, z) -> np.ndarray:
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1).astype(np.float32)


def sheet_normals(grid: np.ndarray) -> np.ndarray:
    return normalize(np.cross(np.gradient(grid, axis=0), np.gradient(grid, axis=1)))


def fib_ellipsoid(center, radii, spacing=0.010, rot=None):
    """Area-uniform Fibonacci-lattice ellipsoid (zero slits or polar bunching)."""
    rx, ry, rz = float(radii[0]), float(radii[1]), float(radii[2])
    p = 1.6075
    area = 4.0 * math.pi * (
        ((rx * ry) ** p + (rx * rz) ** p + (ry * rz) ** p) / 3.0
    ) ** (1.0 / p)
    n_pts = max(90, int(area / (spacing * spacing)))

    idx = np.arange(n_pts, dtype=np.float32) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_pts)
    theta = idx * (math.pi * (1.0 + math.sqrt(5.0)))

    sx = np.sin(phi) * np.cos(theta)
    sy = np.cos(phi)
    sz = np.sin(phi) * np.sin(theta)

    pts = np.stack([sx * rx, sy * ry, sz * rz], axis=-1)
    nrm = normalize(np.stack([sx / rx, sy / ry, sz / rz], axis=-1))
    if rot is not None:
        pts = pts @ rot.T
        nrm = nrm @ rot.T
    return (pts + np.asarray(center, dtype=np.float32)).astype(np.float32), nrm.astype(np.float32)


def solid_capsule(p0, p1, r0, r1=None, spacing=0.010, flatten_z=1.0, bend=None):
    """Waterproof plush capsule with optional gentle curve & rounded endcaps."""
    p0 = np.asarray(p0, dtype=np.float32)
    p1 = np.asarray(p1, dtype=np.float32)
    if r1 is None:
        r1 = r0
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    frame = basis_from_up(axis)
    r_max = max(float(r0), float(r1))

    n_ax = max(18, int(length / spacing) + 1)
    n_th = max(32, int(TAU * r_max / spacing) + 1)
    t = np.linspace(0.0, 1.0, n_ax, dtype=np.float32)[:, None]
    th = np.linspace(0.0, TAU, n_th, endpoint=False, dtype=np.float32)[None, :]
    # Subtle organic plush swell in the middle-upper body of ears/limbs
    swell = 1.0 + 0.08 * np.sin(t * math.pi)
    rad = (r0 + (r1 - r0) * t) * swell
    lx = rad * np.cos(th)
    ly = np.broadcast_to(t * length, lx.shape)
    lz = rad * np.sin(th) * flatten_z
    shaft = p0 + np.stack([lx, ly, lz], axis=-1) @ frame
    if bend is not None:
        bend_v = np.asarray(bend, dtype=np.float32)
        shaft = shaft + (np.sin(t * math.pi)[:, :, None] * bend_v[None, None, :])

    snrm = normalize(
        surface_grid(np.cos(th), np.zeros_like(lx), np.sin(th) / max(flatten_z, 0.2)) @ frame
    )

    rot_m = frame.T
    c0_pts, c0_nrm = fib_ellipsoid(p0, (r0, r0, r0 * flatten_z), spacing=spacing, rot=rot_m)
    c1_pts, c1_nrm = fib_ellipsoid(p1, (r1, r1, r1 * flatten_z), spacing=spacing, rot=rot_m)
    return (
        np.concatenate([shaft.reshape(-1, 3), c0_pts, c1_pts], axis=0),
        np.concatenate([snrm.reshape(-1, 3), c0_nrm, c1_nrm], axis=0),
    )


def box_blur(field: np.ndarray, radius: int, axis: int) -> np.ndarray:
    widths = [(radius + 1, radius) if k == axis else (0, 0) for k in range(2)]
    total = np.cumsum(np.pad(field, widths, mode="edge"), axis=axis, dtype=np.float64)
    size, span = field.shape[axis], 2 * radius + 1
    return (
        np.take(total, np.arange(span, span + size), axis)
        - np.take(total, np.arange(size), axis)
    ) / span


# --- High-Detail 3D Scene Builder --------------------------------------------
class RoseUsahanaScene:
    """High-detail 3D White & Pink Rose Bouquet + Seated Usahana."""

    def __init__(self, seed=7, spacing=0.0125):
        self.rng = np.random.default_rng(seed)
        self.spacing = spacing
        self._pos = []
        self._nrm = []
        self._col = []
        self._mat = []
        self._grp = []      # 0=bouquet, 1=usahana, 2=bouquet sparkles, 3=usahana sparkles
        self._grow = []
        self._sparkle = []

    def _add(self, pts, nrm, col, mat=ROSE_PINK_M, group=0, grow=None, jitter=2.8):
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
        nrm = np.asarray(nrm, dtype=np.float32).reshape(-1, 3)
        col = np.asarray(col, dtype=np.float32).reshape(-1, 3)
        n = pts.shape[0]
        if col.shape[0] == 1:
            col = np.repeat(col, n, axis=0)
        if grow is None:
            grow_arr = np.clip((pts[:, 1] + 1.42) / 2.24, 0.0, 1.0).astype(np.float32)
        else:
            grow_arr = np.broadcast_to(np.asarray(grow, dtype=np.float32).ravel(), (n,)).astype(np.float32)

        if jitter > 0.0:
            col = np.clip(col + self.rng.uniform(-jitter, jitter, size=(n, 1)).astype(np.float32), 0.0, 255.0)

        self._pos.append(pts)
        self._nrm.append(nrm)
        self._col.append(col)
        self._mat.append(np.full(n, mat, dtype=np.uint8))
        self._grp.append(np.full(n, group, dtype=np.uint8))
        self._grow.append(grow_arr)
        self._sparkle.append(self.rng.uniform(0.0, TAU, size=n).astype(np.float32))

    # --- 1. High-Detail 24-Petal Golden-Angle Spiral Rose --------------------
    def _rose(self, center, direction, scale=1.0, is_white=False, warm_shift=0.0):
        """Sculpt an intricate 24-petal spiral rose with delicate veins & dew highlights."""
        frame = basis_from_up(direction)
        base_rot = float(self.rng.uniform(0.0, TAU))
        mat = ROSE_WHITE_M if is_white else ROSE_PINK_M
        n_petals = 24

        if is_white:
            c_deep = mixcolor(WHITE_DEEP, PINK_SOFT, 0.14 + 0.12 * warm_shift)
            c_mid = WHITE_MID
            c_soft = WHITE_PURE
            c_rim = WHITE_PURE
        else:
            c_deep = PINK_DEEP
            c_mid = mixcolor(PINK_MID, PINK_SOFT, 0.25 * warm_shift)
            c_soft = PINK_SOFT
            c_rim = PINK_RIM

        # Tightly coiled center rosebud core
        bud_pts, bud_nrm = fib_ellipsoid(
            center + frame[1] * (0.078 * scale),
            (0.080 * scale, 0.098 * scale, 0.080 * scale),
            spacing=self.spacing * 0.85,
            rot=frame.T,
        )
        local_b = (bud_pts - center) @ frame.T
        bud_h = np.clip(local_b[:, 1] / (0.17 * scale), 0.0, 1.0)
        swirl = 0.5 + 0.5 * np.sin(np.arctan2(local_b[:, 2], local_b[:, 0]) * 3.5 + bud_h * 11.0)
        bud_col = mixcolor(c_deep, c_mid, smoothstep(0.10, 0.92, bud_h) * (0.42 + 0.58 * swirl))
        self._add(bud_pts, bud_nrm, bud_col, mat=mat, group=0, jitter=2.2)

        # Layered golden-angle rose petals with crisp veins & rolled-back outer lips
        for i in range(n_petals):
            layer = i / float(n_petals - 1)
            phi = base_rot + i * 2.3999632 + float(self.rng.uniform(-0.035, 0.035))

            n_s = max(24, int((0.38 * scale) / self.spacing))
            n_u = max(26, int((0.54 * scale * (0.68 + 0.62 * layer)) / self.spacing))
            s = np.linspace(0.0, 1.0, n_s, dtype=np.float32)[:, None]
            u = np.linspace(-1.0, 1.0, n_u, dtype=np.float32)[None, :]

            # Broad heart-rounded rose petal outline
            sin_s = np.maximum(np.sin(math.pi * (0.10 + 0.86 * s)), 0.0)
            width_prof = (sin_s ** 0.54) * (0.78 + 0.28 * smoothstep(0.16, 0.80, s))
            petal_arc = (0.76 + 0.34 * (1.0 - layer * 0.32)) * width_prof
            angle = phi + petal_arc * u

            # Cupped belly + graceful outward-curling rose petal lip + subtle ruffle
            r_base = (0.044 + 0.164 * (layer ** 1.05)) * scale
            flare = (0.028 + 0.146 * (layer ** 1.22)) * (s ** 1.12) * scale
            cup = 0.044 * scale * np.sin(s * math.pi) * (1.0 - 0.52 * u * u)
            lip_curl = (
                (0.032 + 0.082 * (layer ** 1.05))
                * (smoothstep(0.56, 1.0, s) ** 1.32)
                * (0.58 + 0.42 * (1.0 - 0.32 * u * u))
                * scale
            )
            ruffle = 0.011 * scale * np.sin(3.4 * u + i * 1.1) * smoothstep(0.48, 1.0, s)
            r = r_base + flare + cup + lip_curl + ruffle

            h_max = (0.205 + 0.048 * np.sin(layer * math.pi) - 0.040 * layer) * scale
            edge_drop = -0.026 * scale * (u * u) * smoothstep(0.42, 1.0, s)
            lip_roll = -0.038 * scale * (layer ** 1.14) * (smoothstep(0.72, 1.0, s) ** 2.0)
            cleft = -0.012 * scale * np.exp(-((u * 3.8) ** 2)) * smoothstep(0.70, 1.0, s)
            y_base = (0.034 * (1.0 - layer)) * scale
            height = y_base + h_max * (s ** 0.84) + edge_drop + lip_roll + cleft

            grid = center + surface_grid(r * np.cos(angle), height, r * np.sin(angle)) @ frame
            nrm = sheet_normals(grid)

            # Velvety gradient + delicate petal veins + luminous curled rim
            throat = smoothstep(0.08, 0.64, s) * (0.44 + 0.56 * layer)
            rim_glow = smoothstep(0.60, 0.98, s) * (0.78 + 0.22 * (1.0 - u * u))
            top_edge = smoothstep(0.84, 1.0, s)
            vein = (0.5 + 0.5 * np.cos(u * 16.0 * (1.0 - 0.15 * s) + 0.4 * np.sin(5.0 * s + i))) ** 2

            col = mixcolor(c_deep, c_mid, throat)
            col = mixcolor(col, c_soft, rim_glow * (0.56 + 0.40 * layer))
            col = mixcolor(col, c_rim, top_edge * (0.78 + 0.22 * layer))
            col = mixcolor(col, c_deep, 0.10 * vein * (1.0 - top_edge))
            if is_white and warm_shift > 0.2:
                col = mixcolor(col, WHITE_BLUSH, smoothstep(0.0, 0.42, s) * 0.24)

            # Occasional sparkling dewdrop highlight on outer petals
            if layer > 0.65 and i % 3 == 0:
                ds = s - float(self.rng.uniform(0.45, 0.84))
                du = u - float(self.rng.uniform(-0.55, 0.55))
                drop = np.exp(-((ds * 11.0) ** 2 + (du * 7.5) ** 2))
                col = mixcolor(col, WHITE_PURE, 0.82 * drop)

            crevice_ao = 0.56 + 0.44 * smoothstep(0.0, 0.56, s) * (0.68 + 0.32 * layer)
            col = np.clip(col * crevice_ao[..., None], 0.0, 255.0)
            self._add(grid, nrm, col, mat=mat, group=0, jitter=2.0)

        # Green sepal calyx cup underneath each rose
        c_pts, c_nrm = fib_ellipsoid(
            center - frame[1] * (0.042 * scale),
            (0.11 * scale, 0.068 * scale, 0.11 * scale),
            spacing=self.spacing * 1.05,
            rot=frame.T,
        )
        self._add(c_pts, c_nrm, LEAF_DARK, mat=LEAF_M, group=0, jitter=2.2)

    # --- 2. Pointed Rose Leaves & Baby's Breath Sprays -----------------------
    def _leaf(self, base, direction, length=0.40, width=0.18, droop=0.15):
        frame = basis_from_up(direction)
        n_s = max(22, int(length / self.spacing))
        n_u = max(16, int((2.0 * width) / self.spacing))
        s = np.linspace(0.0, 1.0, n_s, dtype=np.float32)[:, None]
        u = np.linspace(-1.0, 1.0, n_u, dtype=np.float32)[None, :]

        sin_s = np.maximum(np.sin(math.pi * (s ** 0.78)), 0.0)
        # Subtle serrated rose leaf margin
        serrate = 1.0 + 0.045 * np.sin(s * 24.0 * math.pi) * smoothstep(0.15, 0.85, s)
        w = width * (sin_s ** 0.85) * (1.0 - 0.12 * s) * serrate
        lx = w * u
        ly = length * s
        lz = -droop * (s ** 1.85) + 0.030 * np.abs(u) * np.sin(math.pi * s)

        grid = base + surface_grid(lx, ly, lz) @ frame
        nrm = sheet_normals(grid)
        midrib = np.exp(-((u * 4.6) ** 2))
        vein = 0.5 + 0.5 * np.sin((s * 14.0 - np.abs(u) * 5.0) * math.pi)
        col = mixcolor(LEAF_DARK, LEAF_MID, smoothstep(0.10, 0.85, s))
        col = mixcolor(col, LEAF_LIGHT, midrib * 0.48 + vein * 0.16)
        self._add(grid, nrm, col, mat=LEAF_M, group=0, jitter=2.2)

    def _babys_breath(self, base_pos, direction, length=0.30):
        frame = basis_from_up(direction)
        for k in range(6):
            ang = k * TAU / 6.0 + float(self.rng.uniform(-0.32, 0.32))
            rad = float(self.rng.uniform(0.03, 0.10))
            h = length * float(self.rng.uniform(0.68, 1.06))
            bud_pos = base_pos + (
                np.array([rad * math.cos(ang), h, rad * math.sin(ang)], dtype=np.float32) @ frame
            )
            pts, nrm = fib_ellipsoid(bud_pos, (0.028, 0.028, 0.028), spacing=self.spacing * 0.9)
            self._add(pts, nrm, BABY_WHITE, mat=ROSE_WHITE_M, group=0, jitter=1.5)

    # --- 3. Layered Scalloped Florist Kraft Paper ----------------------------
    def _paper(self):
        y_knot = -0.74
        for layer, (corners, turn) in enumerate(((5, 0.5), (7, 0.1))):
            n_a = max(280, int(TAU * 0.96 / (self.spacing * 0.88)))
            n_s = max(125, int(1.45 / (self.spacing * 0.88)))
            a = np.linspace(-math.pi, math.pi, n_a, endpoint=False, dtype=np.float32)[None, :]
            s = np.linspace(0.0, 1.0, n_s, dtype=np.float32)[:, None]

            side = np.abs(a) / math.pi
            wedge = np.abs(((a / TAU * corners + turn) % 1.0) * 2.0 - 1.0)
            limit = 0.56 + 0.34 * smoothstep(0.0, 0.55, side) + 0.12 * smoothstep(0.50, 1.0, side)
            q = s * (limit + 0.11 * wedge * smoothstep(0.05, 0.32, side) - 0.04 * layer)
            fold = np.sin(a * 9.0 + 1.4 * layer) + 0.5 * np.sin(a * 16.0 + 2.0)
            lip = smoothstep(0.80, 1.0, s) * (1.0 - smoothstep(0.35, 0.75, side))

            r = 0.19 + 0.72 * (q ** 0.82) + 0.035 * layer * smoothstep(0.10, 0.50, q) + 0.045 * lip
            r = r + 0.022 * fold * smoothstep(0.0, 0.22, q) * (1.0 - 0.55 * q)
            y = y_knot + 1.38 * q - 0.055 * (lip ** 2)

            grid = surface_grid(r * np.sin(a), y, r * np.cos(a))
            tone = 0.62 + 0.18 * fold * (1.0 - 0.55 * q) + 0.12 * s - 0.36 * np.exp(-((q / 0.075) ** 2))
            color = mixcolor(PAPER_DARK, PAPER_LIGHT, np.clip(tone, 0.0, 1.0))
            color = mixcolor(color, PAPER_EDGE, 0.86 * smoothstep(0.968, 0.992, s))
            self._add(grid, sheet_normals(grid), color, mat=PAPER_M, group=0, jitter=2.5)

        # Pleated flared lower wrapper skirt
        n_a = max(185, int(TAU * 0.42 / (self.spacing * 0.88)))
        n_s = max(62, int(0.68 / (self.spacing * 0.88)))
        a = np.linspace(0.0, TAU, n_a, endpoint=False, dtype=np.float32)[None, :]
        s = np.linspace(0.0, 1.0, n_s, dtype=np.float32)[:, None]
        fold = np.sin(a * 7.0) + 0.5 * np.sin(a * 12.0 + 1.0)
        r = (0.195 + 0.215 * np.sin(math.pi * 0.5 * (s ** 0.82))) * (1.0 + 0.095 * fold * (1.0 - 0.35 * s))
        y = y_knot - 0.64 * s + 0.018 * fold * s
        grid = surface_grid(r * np.sin(a), y, r * np.cos(a))
        tone = np.clip(0.54 + 0.26 * fold + 0.14 * s, 0.0, 1.0)
        self._add(grid, sheet_normals(grid), mixcolor(PAPER_DARK, PAPER_LIGHT, tone), mat=PAPER_M, group=0, jitter=2.5)

    # --- 4. Sculpted Bezier Satin Pink Ribbon & Bow --------------------------
    def _ribbon(self):
        y_knot = -0.74
        n_a = max(150, int(TAU * 0.28 / self.spacing))
        n_h = max(18, int(0.14 / self.spacing))
        a = np.linspace(0.0, TAU, n_a, endpoint=False, dtype=np.float32)[None, :]
        h = np.linspace(-1.0, 1.0, n_h, dtype=np.float32)[:, None]
        r = 0.228 + 0.010 * np.cos(h * math.pi * 0.5)
        band = surface_grid(r * np.sin(a), y_knot + 0.064 * h, r * np.cos(a))
        tone = 0.55 + 0.35 * np.cos(h * 2.5) * np.ones_like(a)
        self._add(band, sheet_normals(band), mixcolor(RIBBON_DARK, RIBBON_LIGHT, tone), mat=RIBBON_M, group=0, grow=0.36, jitter=2.0)

        front = np.array([0.0, y_knot + 0.01, 0.255], dtype=np.float32)
        for sign in (-1.0, 1.0):
            loop = bezier(
                [(0, 0, 0), (sign * 0.42, 0.32, 0.07), (sign * 0.58, -0.22, 0.12), (0, 0, 0.035)],
                84,
            )
            tail = bezier(
                [(0, 0, 0.02), (sign * 0.12, -0.17, 0.14), (sign * 0.17, -0.39, 0.23), (sign * 0.32, -0.66, 0.24)],
                68,
            )
            for path, width, g_start in ((loop, 0.056, 0.38), (tail, 0.058, 0.44)):
                n = max(48, int(path_length(path) / self.spacing * 1.25))
                t = np.linspace(0.0, 1.0, n, dtype=np.float32)
                center = resample(path, n)
                flat = normalize(np.cross(np.gradient(center, axis=0), np.array([0.0, 0.0, 1.0], dtype=np.float32)))
                across = normalize(0.78 * flat + np.array([0.0, 0.0, 0.52], dtype=np.float32))
                n_v = max(14, int(2.0 * width / self.spacing * 1.25))
                v = np.linspace(-1.0, 1.0, n_v, dtype=np.float32)
                w = width * (0.38 + 0.62 * smoothstep(0.0, 0.22, t))
                grid = front + center[:, None] + across[:, None] * (w[:, None] * v[None])[..., None]
                tone = np.clip(0.55 + 0.34 * np.sin(8.5 * t + sign)[:, None] + 0.24 * (np.abs(v)[None] ** 4), 0.0, 1.0)
                g_arr = np.broadcast_to((g_start + 0.14 * t)[:, None], (n, n_v))
                self._add(grid, sheet_normals(grid), mixcolor(RIBBON_DARK, RIBBON_LIGHT, tone), mat=RIBBON_M, group=0, grow=g_arr, jitter=2.0)

        k_pts, k_nrm = fib_ellipsoid(
            front + np.array([0.0, 0.0, 0.032], dtype=np.float32),
            (0.068, 0.062, 0.048),
            spacing=self.spacing * 0.78,
        )
        self._add(k_pts, k_nrm, RIBBON_LIGHT, mat=RIBBON_M, group=0, grow=0.38, jitter=1.5)

    # --- 5. Assemble Full Pink & White Rose Bouquet --------------------------
    def build_bouquet(self):
        self._paper()
        self._ribbon()

        # 12 lush spiral roses (6 Pink + 6 White) arranged in a balanced dome
        roses = []
        # Outer ring: 7 generous roses alternating Pink & White all around 360 deg
        for i in range(7):
            ang = i * TAU / 7.0 + 0.30
            rad = 0.58
            x = rad * math.cos(ang)
            z = rad * math.sin(ang)
            y = 0.34 + 0.035 * math.sin(ang * 2.0)
            is_white = (i % 2 == 1)
            roses.append((x, y, z, 0.78, 1.12, is_white, (i % 3) * 0.35))

        # Upper crown ring: 4 lush roses cradling Usahana's cozy seat
        for i in range(4):
            ang = i * TAU / 4.0 + 0.78
            rad = 0.34
            x = rad * math.cos(ang)
            z = rad * math.sin(ang)
            y = 0.56 + (0.04 if z < 0.0 else -0.04)
            is_white = (i % 2 == 0)
            roses.append((x, y, z, 0.40, 1.06, is_white, (i % 2) * 0.45))

        # Center cushion rose directly under where Usahana lands
        roses.append((0.0, 0.59, -0.02, 0.06, 0.94, True, 0.30))

        for x, y, z, tilt, sc, is_white, warm in roses:
            center = np.array([x, y, z], dtype=np.float32)
            horiz = np.array([x, 0.0, z], dtype=np.float32)
            h_len = float(np.linalg.norm(horiz))
            horiz = horiz / h_len if h_len > 1e-4 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
            direction = normalize(
                np.array([0.0, math.cos(tilt), 0.0], dtype=np.float32) + horiz * math.sin(tilt)
            )
            self._rose(center, direction, scale=sc, is_white=is_white, warm_shift=warm)

        # Emerald rose leaves tucked neatly in the 7 angular gaps between outer roses
        for i in range(7):
            gap_ang = (i + 0.5) * TAU / 7.0 + 0.30
            for d_ang, y_off, l_len in ((-0.10, 0.16, 0.38), (0.10, 0.20, 0.34)):
                ang = gap_ang + d_ang
                rad = 0.68
                base = np.array([rad * math.cos(ang), y_off, rad * math.sin(ang)], dtype=np.float32)
                dir_v = normalize(
                    np.array([math.cos(ang) * 0.94, 0.36, math.sin(ang) * 0.94], dtype=np.float32)
                )
                self._leaf(base, dir_v, length=l_len, width=0.16, droop=0.18)

        # Delicate white baby's breath sprays in the outer gaps
        for i in range(7):
            gap_ang = (i + 0.5) * TAU / 7.0 + 0.30
            rad = 0.63
            pos = np.array([rad * math.cos(gap_ang), 0.34, rad * math.sin(gap_ang)], dtype=np.float32)
            dir_v = normalize(np.array([math.cos(gap_ang) * 0.62, 0.78, math.sin(gap_ang) * 0.62], dtype=np.float32))
            self._babys_breath(pos, dir_v, length=0.28)

    # --- 6. High-Detail 3D Usahana Seated Atop the Bouquet -------------------
    def build_usahana(self):
        """Sculpt silky high-detail 3D Usahana perched on top of the roses."""
        seat_y = 0.90
        sp = self.spacing * 0.68

        # 1) Plump Creamy Pale-Yellow Head
        head_c = np.array([0.0, seat_y + 0.44, 0.04], dtype=np.float32)
        head_r = (0.375, 0.298, 0.285)
        h_pts, h_nrm = fib_ellipsoid(head_c, head_r, spacing=sp)
        self._add(h_pts, h_nrm, USA_CREAM, mat=USAHANA_M, group=1, grow=0.0, jitter=1.8)

        # Ultra-crisp facial features projected cleanly onto head front (+z)
        def project_on_head(fx, fy, relief=0.014):
            rx, ry, rz = head_r
            valid = (fx / rx) ** 2 + (fy / ry) ** 2 < 0.94
            fx, fy = fx[valid], fy[valid]
            fz = rz * np.sqrt(np.maximum(1.0 - (fx / rx) ** 2 - (fy / ry) ** 2, 0.0))
            nrm = normalize(np.stack([fx / rx, fy / ry, fz / rz], axis=-1))
            pts = head_c + np.stack([fx, fy, fz], axis=-1) + nrm * relief
            return pts, nrm

        # Wide-set vertical oval cerulean-blue eyes
        gx, gy = np.meshgrid(
            np.linspace(-0.044, 0.044, 22, dtype=np.float32),
            np.linspace(-0.068, 0.068, 28, dtype=np.float32),
        )
        eye_mask = (gx / 0.036) ** 2 + (gy / 0.061) ** 2 <= 1.0
        for ex in (-0.158, 0.158):
            pts, nrm = project_on_head(ex + gx[eye_mask], -0.020 + gy[eye_mask], relief=0.014)
            self._add(pts, nrm, USA_BLUE, mat=FACE_M, group=1, grow=0.0, jitter=1.0)

        # Small oval hot-pink nose
        nx_g, ny_g = np.meshgrid(
            np.linspace(-0.036, 0.036, 18, dtype=np.float32),
            np.linspace(-0.028, 0.028, 16, dtype=np.float32),
        )
        nose_mask = (nx_g / 0.030) ** 2 + (ny_g / 0.022) ** 2 <= 1.0
        pts, nrm = project_on_head(nx_g[nose_mask], -0.040 + ny_g[nose_mask], relief=0.015)
        self._add(pts, nrm, USA_PINK, mat=FACE_M, group=1, grow=0.0, jitter=1.0)

        # Crisp hot-pink 'w' (omega) bunny smile directly under the nose
        mx_g, my_g = np.meshgrid(
            np.linspace(-0.098, 0.098, 52, dtype=np.float32),
            np.linspace(-0.126, -0.044, 34, dtype=np.float32),
        )
        arc_l = np.hypot(mx_g + 0.036, my_g + 0.064)
        arc_r = np.hypot(mx_g - 0.036, my_g + 0.064)
        m_w = (my_g < -0.055) & (my_g > -0.114) & (
            ((np.abs(arc_l - 0.035) < 0.0135) & (mx_g <= 0.004) & (mx_g >= -0.078))
            | ((np.abs(arc_r - 0.035) < 0.0135) & (mx_g >= -0.004) & (mx_g <= 0.078))
        )
        m_mid = (np.abs(mx_g) < 0.0115) & (my_g < -0.044) & (my_g > -0.074)
        smile_m = m_w | m_mid
        pts, nrm = project_on_head(mx_g[smile_m], my_g[smile_m], relief=0.015)
        self._add(pts, nrm, USA_PINK, mat=FACE_M, group=1, grow=0.0, jitter=1.0)

        # 2) Left Ear (-x): Organic gently arched floppy Cerulean Blue ear
        ear_l_pts, ear_l_nrm = solid_capsule(
            head_c + np.array([-0.27, 0.13, -0.01], dtype=np.float32),
            head_c + np.array([-0.71, 0.24, -0.04], dtype=np.float32),
            r0=0.094,
            r1=0.112,
            spacing=sp,
            flatten_z=0.60,
            bend=(0.0, 0.035, 0.0),
        )
        self._add(ear_l_pts, ear_l_nrm, USA_BLUE, mat=USAHANA_M, group=1, grow=0.0, jitter=1.8)

        # 3) Right Ear (+x): Organic gently curved perked Hot-Pink ear
        ear_r_pts, ear_r_nrm = solid_capsule(
            head_c + np.array([0.23, 0.19, -0.01], dtype=np.float32),
            head_c + np.array([0.55, 0.55, -0.03], dtype=np.float32),
            r0=0.092,
            r1=0.110,
            spacing=sp,
            flatten_z=0.60,
            bend=(-0.025, 0.025, 0.0),
        )
        self._add(ear_r_pts, ear_r_nrm, USA_PINK, mat=USAHANA_M, group=1, grow=0.0, jitter=1.8)

        # 4) Signature 5-Petal Orange Flower with Sculpted Yellow Heart Center
        fl_center = head_c + np.array([0.265, 0.205, 0.176], dtype=np.float32)
        fl_rot = rot_xyz(rx=-0.28, ry=0.40, rz=-0.12)
        for k in range(5):
            ang = k * TAU / 5.0 + 0.18
            local_off = np.array([0.084 * math.cos(ang), 0.084 * math.sin(ang), 0.0], dtype=np.float32)
            p_pos = fl_center + local_off @ fl_rot.T
            p_pts, p_nrm = fib_ellipsoid(p_pos, (0.058, 0.058, 0.040), spacing=sp * 0.9, rot=fl_rot)
            self._add(p_pts, p_nrm, USA_ORANGE, mat=USAHANA_M, group=1, grow=0.0, jitter=1.8)

        # Parametric sculpted yellow heart in flower center!
        hx_g, hy_g = np.meshgrid(
            np.linspace(-0.062, 0.062, 28, dtype=np.float32),
            np.linspace(-0.062, 0.062, 28, dtype=np.float32),
        )
        # Implicit heart curve (x^2 + y^2 - 1)^3 - x^2 y^3 <= 0
        ux, uy = hx_g / 0.045, (hy_g + 0.005) / 0.045
        heart_val = (ux * ux + uy * uy - 1.0) ** 3 - (ux * ux) * (uy ** 3)
        hm = heart_val <= 0.0
        hz = 0.046 + 0.014 * np.clip(-heart_val[hm], 0.0, 1.0) ** 0.35
        h_local = np.stack([hx_g[hm], hy_g[hm], hz], axis=-1)
        h_world = fl_center + h_local @ fl_rot.T
        h_nrm_f = np.repeat((np.array([0.0, 0.0, 1.0], dtype=np.float32) @ fl_rot.T)[None, :], len(h_world), axis=0)
        self._add(h_world, h_nrm_f, USA_YELLOW, mat=FACE_M, group=1, grow=0.0, jitter=1.0)

        # 5) Plump Sky-Blue Torso perched visibly atop the rose crown
        body_c = np.array([0.0, seat_y + 0.05, 0.03], dtype=np.float32)
        b_pts, b_nrm = fib_ellipsoid(body_c, (0.225, 0.195, 0.190), spacing=sp)
        self._add(b_pts, b_nrm, USA_SKY, mat=USAHANA_M, group=1, grow=0.0, jitter=1.8)

        # Cute fluffy cream bunny tail on back (-z)
        tail_pts, tail_nrm = fib_ellipsoid(
            body_c + np.array([0.0, -0.02, -0.205], dtype=np.float32),
            (0.082, 0.078, 0.078),
            spacing=sp,
        )
        self._add(tail_pts, tail_nrm, USA_TAIL, mat=USAHANA_M, group=1, grow=0.0, jitter=1.5)

        # 6) Left Arm (-x): Sunny Yellow
        arm_l_pts, arm_l_nrm = solid_capsule(
            body_c + np.array([-0.165, 0.055, 0.04], dtype=np.float32),
            body_c + np.array([-0.345, -0.055, 0.14], dtype=np.float32),
            r0=0.075,
            r1=0.065,
            spacing=sp,
        )
        self._add(arm_l_pts, arm_l_nrm, USA_YELLOW, mat=USAHANA_M, group=1, grow=0.0, jitter=1.8)

        # 7) Right Arm (+x): Soft Lavender Purple
        arm_r_pts, arm_r_nrm = solid_capsule(
            body_c + np.array([0.165, 0.055, 0.04], dtype=np.float32),
            body_c + np.array([0.345, -0.055, 0.14], dtype=np.float32),
            r0=0.075,
            r1=0.065,
            spacing=sp,
        )
        self._add(arm_r_pts, arm_r_nrm, USA_PURPLE, mat=USAHANA_M, group=1, grow=0.0, jitter=1.8)

        # 8) Seated Legs extending FORWARD (+z) resting clearly on top of front roses
        leg_l_pts, leg_l_nrm = solid_capsule(
            body_c + np.array([-0.105, -0.105, 0.09], dtype=np.float32),
            body_c + np.array([-0.155, -0.145, 0.34], dtype=np.float32),
            r0=0.092,
            r1=0.082,
            spacing=sp,
        )
        self._add(leg_l_pts, leg_l_nrm, USA_ORANGE, mat=USAHANA_M, group=1, grow=0.0, jitter=1.8)

        leg_r_pts, leg_r_nrm = solid_capsule(
            body_c + np.array([0.105, -0.105, 0.09], dtype=np.float32),
            body_c + np.array([0.155, -0.145, 0.34], dtype=np.float32),
            r0=0.092,
            r1=0.082,
            spacing=sp,
        )
        self._add(leg_r_pts, leg_r_nrm, USA_GREEN, mat=USAHANA_M, group=1, grow=0.0, jitter=1.8)

    # --- 7. Drifting Rose-Petal & Pastel Sparkles ----------------------------
    def build_sparkles(self):
        bouquet_palette = [PINK_SOFT, PINK_RIM, WHITE_BLUSH, PAPER_LIGHT, RIBBON_LIGHT]
        for _ in range(44):
            ang = float(self.rng.uniform(0.0, TAU))
            rad = float(self.rng.uniform(0.76, 1.38))
            y = float(self.rng.uniform(-1.30, 1.15))
            c = bouquet_palette[int(self.rng.integers(0, len(bouquet_palette)))]
            cluster_n = int(self.rng.integers(2, 5))
            base = np.array([rad * math.cos(ang), y, rad * math.sin(ang)], dtype=np.float32)
            pts = np.stack(
                [base + self.rng.uniform(-0.022, 0.022, size=3).astype(np.float32) for _ in range(cluster_n)],
                axis=0,
            )
            nrm = np.repeat(np.array([[0.0, 0.3, 0.95]], dtype=np.float32), cluster_n, axis=0)
            self._add(pts, nrm, c, mat=SPARKLE_M, group=2, grow=float(self.rng.uniform(0.0, 1.0)), jitter=2.0)

        usa_palette = [USA_CREAM, USA_BLUE, USA_PINK, USA_ORANGE, USA_YELLOW, USA_SKY, USA_PURPLE, USA_GREEN]
        for _ in range(34):
            ang = float(self.rng.uniform(0.0, TAU))
            rad = float(self.rng.uniform(0.38, 1.02))
            y = float(self.rng.uniform(0.85, 1.98))
            c = usa_palette[int(self.rng.integers(0, len(usa_palette)))]
            base = np.array([rad * math.cos(ang), y, rad * math.sin(ang)], dtype=np.float32)
            pts = np.stack([base, base + np.array([0.018, 0.014, 0.0], dtype=np.float32)], axis=0)
            nrm = np.repeat(np.array([[0.0, 0.3, 0.95]], dtype=np.float32), 2, axis=0)
            self._add(pts, nrm, c, mat=SPARKLE_M, group=3, grow=float(self.rng.uniform(0.0, 1.0)), jitter=1.5)

    def finalize(self):
        return {
            "count": int(sum(len(p) for p in self._pos)),
            "pos": np.concatenate(self._pos, axis=0).astype(np.float32),
            "nrm": np.concatenate(self._nrm, axis=0).astype(np.float32),
            "col": np.clip(np.concatenate(self._col, axis=0), 0.0, 255.0).astype(np.uint8),
            "mat": np.concatenate(self._mat, axis=0).astype(np.uint8),
            "grp": np.concatenate(self._grp, axis=0).astype(np.uint8),
            "grow": np.concatenate(self._grow, axis=0).astype(np.float32),
            "sparkle": np.concatenate(self._sparkle, axis=0).astype(np.float32),
        }


def cull_visible(scene, grid_w: int = 224, grid_h: int = 256, views: int = 18):
    """Keep only facets visible from any 360 deg turntable angle (fast 60 FPS!)."""
    pos = scene["pos"]
    grp = scene["grp"]
    keep = grp != 0  # Always keep Usahana & all sparkles intact
    bouq_idx = np.flatnonzero(grp == 0)
    bp = pos[bouq_idx]

    cam_z = 6.9
    fov = 400.0 * (grid_w / 224.0)
    pitch = 0.19
    cp, sp_ang = math.cos(pitch), math.sin(pitch)
    total = grid_w * grid_h

    for k in range(views):
        ang = k * TAU / views
        ca, sa = math.cos(ang), math.sin(ang)
        x1 = bp[:, 0] * ca + bp[:, 2] * sa
        z1 = -bp[:, 0] * sa + bp[:, 2] * ca
        y1 = bp[:, 1]
        y2 = y1 * cp - z1 * sp_ang
        z2 = y1 * sp_ang + z1 * cp
        depth = cam_z - z2
        inv_z = 1.0 / np.maximum(depth, 0.8)
        sx = np.floor(grid_w * 0.50 + x1 * fov * inv_z).astype(np.int32)
        sy = np.floor(grid_h * 0.55 - (y2 - 0.22) * fov * inv_z).astype(np.int32)
        inside = (sx >= 0) & (sx < grid_w) & (sy >= 0) & (sy < grid_h)
        cell = np.where(inside, sy * grid_w + sx, 0)
        near = np.full(total, np.inf, dtype=np.float32)
        np.minimum.at(near, cell[inside], depth[inside])
        vis = inside & (depth <= near[cell] + 0.038)
        keep[bouq_idx[vis]] = True

    idx = np.flatnonzero(keep)
    return {
        "count": int(idx.size),
        "pos": scene["pos"][idx],
        "nrm": scene["nrm"][idx],
        "col": scene["col"][idx],
        "mat": scene["mat"][idx],
        "grp": scene["grp"][idx],
        "grow": scene["grow"][idx],
        "sparkle": scene["sparkle"][idx],
    }


def build_scene(seed=7, spacing=0.0125, cull=True):
    """Entry point called by Pyodide in the web browser."""
    scene = RoseUsahanaScene(seed=seed, spacing=spacing)
    scene.build_bouquet()
    scene.build_usahana()
    scene.build_sparkles()
    data = scene.finalize()
    return cull_visible(data) if cull else data


def animation_pose(t: float):
    """Choreograph bouquet bloom -> Usahana floating down -> smooth 360 deg spin."""
    b_prog = min(max((t - 0.02) / 2.38, 0.0), 1.0)
    b_ease = 1.0 - (1.0 - b_prog) ** 3
    b_lift = 0.24 * (1.0 - b_ease)

    u_raw = min(max((t - 2.20) / 2.80, 0.0), 1.0)
    u_ease = 1.0 - (1.0 - u_raw) ** 2.6
    sway_amp = math.sin(u_raw * math.pi) * (1.0 - 0.35 * u_raw)
    u_dx = 0.22 * math.sin(u_raw * math.pi * 2.0) * sway_amp
    u_dy = 2.15 * (1.0 - u_ease)
    u_tilt = 0.15 * math.cos(u_raw * math.pi * 2.0) * sway_amp

    land_t = max(t - 4.92, 0.0)
    cushion = -0.055 * math.exp(-land_t * 4.4) * math.sin(land_t * 10.5) if 0.0 < land_t < 1.3 else 0.0
    seated_blend = min(max((t - 4.90) / 0.8, 0.0), 1.0)
    idle_bob = 0.016 * math.sin((t - 5.0) * 2.6) * seated_blend

    if t < 5.1:
        spin = -0.18 + 0.036 * t
    else:
        spin = -0.18 + 0.036 * 5.1 + 0.42 * (t - 5.1)

    return {
        "b_ease": float(b_ease),
        "b_lift": float(b_lift + cushion * 0.50),
        "u_raw": float(u_raw),
        "u_dx": float(u_dx),
        "u_dy": float(u_dy + cushion + idle_bob),
        "u_tilt": float(u_tilt),
        "spin": float(spin),
    }


def render_frame_np(scene, t: float, grid_w: int = 224, grid_h: int = 256):
    """High-detail two-pass renderer for optional CLI PNG previews."""
    pose = animation_pose(t)
    pos, nrm = scene["pos"], scene["nrm"]
    col = scene["col"].astype(np.float32)
    mat, grp, grow, sparkle = scene["mat"], scene["grp"], scene["grow"], scene["sparkle"]

    m_b, m_u, m_sb, m_su = grp == 0, grp == 1, grp == 2, grp == 3
    vis = np.zeros(pos.shape[0], dtype=bool)
    p, n = pos.copy(), nrm.copy()

    b_cut = 0.14 + 0.90 * pose["b_ease"]
    vis |= m_b & (grow <= b_cut)
    p[m_b, 1] += pose["b_lift"]

    if pose["u_raw"] > 0.004:
        vis |= m_u
        ct, st = math.cos(pose["u_tilt"]), math.sin(pose["u_tilt"])
        ux, uy = p[m_u, 0], p[m_u, 1] - 1.18
        p[m_u, 0] = ux * ct - uy * st + pose["u_dx"]
        p[m_u, 1] = ux * st + uy * ct + 1.18 + pose["u_dy"]
        nx_u, ny_u = n[m_u, 0], n[m_u, 1]
        n[m_u, 0] = nx_u * ct - ny_u * st
        n[m_u, 1] = nx_u * st + ny_u * ct

    vis |= m_sb
    drift_y = ((t * 0.11 + grow * 2.4) % 2.4) - 1.25
    p[m_sb, 1] = drift_y[m_sb]
    p[m_sb, 0] += np.sin(t * 1.2 + sparkle[m_sb]) * 0.07

    if pose["u_raw"] > 0.01:
        vis |= m_su
        p[m_su, 1] += pose["u_dy"] * 0.78 + np.sin(t * 2.1 + sparkle[m_su]) * 0.06
        p[m_su, 0] += pose["u_dx"] * 0.85 + np.cos(t * 1.8 + sparkle[m_su]) * 0.06

    p, n, c, mt, gr, sp, is_bouq = p[vis], n[vis], col[vis], mat[vis], grow[vis], sparkle[vis], m_b[vis]

    ca, sa = math.cos(pose["spin"]), math.sin(pose["spin"])
    x1 = p[:, 0] * ca + p[:, 2] * sa
    z1 = -p[:, 0] * sa + p[:, 2] * ca
    y1 = p[:, 1]
    nx1 = n[:, 0] * ca + n[:, 2] * sa
    nz1 = -n[:, 0] * sa + n[:, 2] * ca
    ny1 = n[:, 1]

    pitch = 0.19
    cp, sp_ang = math.cos(pitch), math.sin(pitch)
    y2 = y1 * cp - z1 * sp_ang
    z2 = y1 * sp_ang + z1 * cp
    ny2 = ny1 * cp - nz1 * sp_ang
    nz2 = ny1 * sp_ang + nz1 * cp

    cam_z = 6.9
    fov = 400.0 * (grid_w / 224.0)
    depth = cam_z - z2
    inv_z = 1.0 / np.maximum(depth, 0.8)
    sx = np.floor(grid_w * 0.50 + x1 * fov * inv_z).astype(np.int32)
    sy = np.floor(grid_h * 0.55 - (y2 - 0.22) * fov * inv_z).astype(np.int32)

    inside = (sx >= 0) & (sx < grid_w) & (sy >= 0) & (sy < grid_h)
    sx, sy, depth = sx[inside], sy[inside], depth[inside]
    cell = sy * grid_w + sx
    total = grid_w * grid_h

    near = np.full(total, np.inf, dtype=np.float32)
    np.minimum.at(near, cell, depth)

    front = np.flatnonzero(depth <= near[cell] + 0.048)
    f_cell = cell[front]
    f_depth = depth[front]
    f_idx = np.flatnonzero(inside)[front]

    fn = np.stack([nx1[f_idx], ny2[f_idx], nz2[f_idx]], axis=1)
    fp = np.stack([x1[f_idx], y2[f_idx], z2[f_idx]], axis=1)
    fc, fmt, fsp = c[f_idx], mt[f_idx], sp[f_idx]

    view = normalize(np.array([0.0, 0.0, cam_z], dtype=np.float32) - fp)
    facing = np.einsum("ij,ij->i", fn, view)
    fn = fn * np.where(facing < 0.0, -1.0, 1.0)[:, None]

    ndotl = fn @ KEY_LIGHT
    diffuse = np.maximum((ndotl + 0.34) / 1.34, 0.0)
    half_v = normalize(KEY_LIGHT + view)
    spec = np.maximum(np.einsum("ij,ij->i", fn, half_v), 0.0) ** 18

    amb_tbl = np.array([0.0, 0.46, 0.54, 0.34, 0.42, 0.48, 0.66, 0.78, 0.85], dtype=np.float32)
    shine_tbl = np.array([0.0, 0.14, 0.16, 0.10, 0.08, 0.42, 0.14, 0.06, 0.25], dtype=np.float32)
    translucent = np.isin(fmt, (ROSE_PINK_M, ROSE_WHITE_M, LEAF_M))
    through = np.maximum(-ndotl, 0.0) * translucent

    ambient, shine = amb_tbl[fmt], shine_tbl[fmt]
    light = ambient + (1.08 - ambient) * diffuse + TRANSLUCENCY * through
    tint = mixcolor(SHADE_TINT, SUN_TINT, smoothstep(-0.2, 0.8, ndotl))

    glow = np.zeros(len(front), dtype=np.float32)
    if pose["b_ease"] < 0.995:
        fg, fb = gr[f_idx], is_bouq[f_idx]
        glow = np.where(fb, np.exp(-np.maximum(b_cut - fg, 0.0) / 0.08) * (1.0 - pose["b_ease"]) * 0.55, 0.0)

    twinkle = (np.clip(np.sin(fsp + pose["spin"] * 3.0 + t * 2.1), 0.0, 1.0) ** 9) * 30.0
    shaded = fc * light[:, None] * tint + (255.0 * shine * spec + twinkle)[:, None]
    shaded += np.array([255.0, 212.0, 152.0], dtype=np.float32) * glow[:, None]

    cnt = np.maximum(np.bincount(f_cell, minlength=total), 1).astype(np.float32)
    rgb_img = np.stack(
        [np.bincount(f_cell, weights=shaded[:, k], minlength=total) / cnt for k in range(3)],
        axis=1,
    ).reshape(grid_h, grid_w, 3)

    mat_map = np.zeros(total, dtype=np.uint8)
    first = f_depth <= near[f_cell] + 1e-4
    mat_map[f_cell[first]] = fmt[first]
    mat_grid = mat_map.reshape(grid_h, grid_w)

    near_2d = near.reshape(grid_h, grid_w)
    is_sparkle = mat_grid == SPARKLE_M
    is_face = mat_grid == FACE_M
    filled = np.where(np.isfinite(near_2d) & ~is_sparkle, near_2d, 99.0)
    padded = np.pad(filled, 1, constant_values=99.0)
    closest = np.minimum.reduce(
        [padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]]
    )
    depth_clamped = np.minimum(filled, cam_z + 2.5)
    around = box_blur(box_blur(depth_clamped, 4, 1), 4, 0)
    soft_ao = 1.0 - OCCLUSION * smoothstep(0.03, 0.72, depth_clamped - around)
    edge_out = 1.0 - OUTLINE * smoothstep(0.05, 0.30, filled - closest)
    contact = np.where(is_sparkle | is_face, 1.0, soft_ao * edge_out)

    rgb_img = rgb_img * contact[..., None] * 1.12
    return np.clip(rgb_img, 0.0, 255.0).astype(np.uint8)


def export_binary(out_path: str = "scene.bin", seed: int = 7, spacing: float = 0.0162):
    """Export tightly packed 16-byte GPU vertices for 60 FPS mobile WebGL rendering."""
    import struct

    scene = build_scene(seed=seed, spacing=spacing, cull=True)
    n = scene["count"]
    pos_scale = 3.0

    # Pack into 16 bytes/vertex aligned for direct gl.bufferData() upload
    buf = np.empty((n, 16), dtype=np.uint8)
    pos_q = np.clip(np.rint(scene["pos"] / pos_scale * 32767.0), -32767, 32767).astype("<i2")
    buf[:, 0:6] = pos_q.view(np.uint8).reshape(n, 6)
    buf[:, 6] = np.clip(np.rint(scene["grow"] * 255.0), 0, 255).astype(np.uint8)
    buf[:, 7] = np.clip(np.rint((scene["sparkle"] % TAU) / TAU * 255.0), 0, 255).astype(np.uint8)

    nrm_q = np.clip(np.rint(scene["nrm"] * 127.0), -127, 127).astype(np.int8)
    buf[:, 8:11] = nrm_q.view(np.uint8).reshape(n, 3)
    buf[:, 11] = (scene["mat"].astype(np.uint8) & 0x0F) | ((scene["grp"].astype(np.uint8) & 0x0F) << 4)
    buf[:, 12:15] = scene["col"]
    buf[:, 15] = 255

    header = struct.pack("<IIfI", 0x55534148, n, pos_scale, 0)
    with open(out_path, "wb") as fh:
        fh.write(header)
        fh.write(buf.tobytes())
    print(f"Exported {out_path}: {n:,} facets ({len(header) + buf.nbytes:,} bytes)")


if __name__ == "__main__":
    export_binary("scene.bin")
