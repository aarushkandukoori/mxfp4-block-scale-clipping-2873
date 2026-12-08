"""Toy illustration on synthetic data: clipping versus rounding error when an
MXFP4-style quantizer picks a power-of-two (E8M0) block scale.

Inspired by Frumkin et al., MXFP4 for LLM Inference: Complementary Post-Training
Quantization Techniques and Their Interactions (arXiv:2611.32873).

This is NOT a reproduction of that paper. Every number comes from synthetic data
generated below with a fixed seed. The quantizer, the distributions, the block
count and the sweep range are all choices of this toy.

Setup (the toy's own):
  * Blocks of 32 values share one power-of-two scale s = 2**e.
  * Elements are rounded to the FP4 E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6}
    (with sign). Values beyond 6 after scaling are clipped to 6.
  * The exponent is e = ceil(log2(amax / theta)). This puts the block max
    amax / s inside (theta/2, theta]. For theta <= 6 nothing clips. For theta
    above 6 the block max may clip, but every other value gets finer steps.
  * theta = 8 gives the same exponent as the floor rule
    e = floor(log2(amax)) - 2 (2 is the largest E2M1 exponent), except when
    log2(amax) is an exact integer.

Requirements: Python 3 standard library only (no numpy, no matplotlib).
The figure is drawn by a small built-in rasterizer and saved as a PNG with
zlib, so the demo runs on a bare Python install.

Run from the repo root:  python3 src/run_demo.py
"""

import bisect
import json
import math
import os
import random
import struct
import zlib

SEED = 0
BLOCK = 32
N_BLOCKS = 4096
E2M1_EMAX = 2
FP4_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
FP4_MAX = 6.0
FP4_MIDS = tuple((a + b) / 2.0 for a, b in zip(FP4_GRID[:-1], FP4_GRID[1:]))
THETAS = [round(3.0 + 0.1 * i, 2) for i in range(51)]  # 3.0 .. 8.0
VARIANTS = ["gauss", "laplace", "t3", "t3_rot"]
LABELS = {
    "gauss": "Gaussian",
    "laplace": "Laplace",
    "t3": "Student-t (3 dof)",
    "t3_rot": "Student-t + 32-pt Hadamard",
}
FIG_LABELS = {
    "gauss": "GAUSSIAN",
    "laplace": "LAPLACE",
    "t3": "STUDENT-T (3 DOF)",
    "t3_rot": "STUDENT-T + HADAMARD",
}
# (gray level 0..255, dash pattern or None, marker kind)
STYLES = {
    "gauss": (0, None, "o"),
    "laplace": (90, (12, 6), "s"),
    "t3": (0, (3, 5), "^"),
    "t3_rot": (140, (12, 5, 3, 5), "D"),
}

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "results")


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------

def laplace(rng):
    """Standard Laplace sample as the difference of two unit exponentials."""
    return rng.expovariate(1.0) - rng.expovariate(1.0)


def student_t3(rng):
    """Student-t sample with 3 degrees of freedom: z / sqrt(chi2_3 / 3)."""
    z = rng.gauss(0.0, 1.0)
    a = rng.gauss(0.0, 1.0)
    b = rng.gauss(0.0, 1.0)
    c = rng.gauss(0.0, 1.0)
    return z / math.sqrt((a * a + b * b + c * c) / 3.0)


def hadamard(v):
    """Orthonormal Sylvester-Hadamard transform of a length-2^k list."""
    a = list(v)
    n = len(a)
    h = 1
    while h < n:
        for i in range(0, n, 2 * h):
            for j in range(i, i + h):
                x, y = a[j], a[j + h]
                a[j], a[j + h] = x + y, x - y
        h *= 2
    s = 1.0 / math.sqrt(n)
    return [x * s for x in a]


def make_data(rng):
    """Build synthetic blocks for each variant.

    Each block gets a random log-normal gain so block maxima spread over
    many binades, which avoids artifacts from a single fixed magnitude.
    """
    data = {"gauss": [], "laplace": [], "t3": []}
    for _ in range(N_BLOCKS):
        g = math.exp(0.5 * rng.gauss(0.0, 1.0))
        data["gauss"].append([g * rng.gauss(0.0, 1.0) for _ in range(BLOCK)])
        data["laplace"].append([g * laplace(rng) for _ in range(BLOCK)])
        data["t3"].append([g * student_t3(rng) for _ in range(BLOCK)])
    # The rotation is orthonormal, so error measured in the rotated domain
    # equals error after rotating back.
    data["t3_rot"] = [hadamard(b) for b in data["t3"]]
    return data


# ---------------------------------------------------------------------------
# Quantizer
# ---------------------------------------------------------------------------

def block_amax(block):
    """Block absolute maximum, kept strictly positive."""
    return max(max(abs(x) for x in block), 1e-30)


def block_errors(block, e):
    """Squared clipping and rounding error of one block at scale 2**e.

    Elements are rounded to the nearest E2M1 value (ties go to the smaller
    magnitude) and magnitudes above 6 are clipped to 6. The grid is symmetric,
    so working on magnitudes gives the same error as working on signed values.
    """
    clip = 0.0
    rnd = 0.0
    for x in block:
        y = math.ldexp(abs(x), -e)  # exact division by a power of two
        if y > FP4_MAX:
            d = y - FP4_MAX
            clip += d * d
        else:
            d = y - FP4_GRID[bisect.bisect_left(FP4_MIDS, y)]
            rnd += d * d
    # Back to the original domain: squared error scales by s**2 = 2**(2e).
    return math.ldexp(clip, 2 * e), math.ldexp(rnd, 2 * e)


def sweep(blocks):
    """Sweep theta; return lists of total, clipping and rounding error.

    Each value is a fraction of total signal energy. Across the sweep a block
    only takes 2-3 distinct exponents, so errors are cached per exponent.
    """
    n = len(THETAS)
    clp = [0.0] * n
    rnd = [0.0] * n
    energy = 0.0
    for b in blocks:
        energy += sum(x * x for x in b)
        amax = block_amax(b)
        cache = {}
        for i, theta in enumerate(THETAS):
            e = math.ceil(math.log2(amax / theta))
            if e not in cache:
                cache[e] = block_errors(b, e)
            c, r = cache[e]
            clp[i] += c
            rnd[i] += r
    clp = [c / energy for c in clp]
    rnd = [r / energy for r in rnd]
    tot = [c + r for c, r in zip(clp, rnd)]
    return tot, clp, rnd


def floor_rule_error(blocks):
    """Total error with the floor-based exponent e = floor(log2(amax)) - 2."""
    energy = 0.0
    err = 0.0
    for b in blocks:
        energy += sum(x * x for x in b)
        e = math.floor(math.log2(block_amax(b))) - E2M1_EMAX
        c, r = block_errors(b, e)
        err += c + r
    return err / energy


def to_db(v):
    """Convert an energy ratio to decibels."""
    return 10.0 * math.log10(v)


# ---------------------------------------------------------------------------
# Minimal grayscale rasterizer and PNG writer (standard library only)
# ---------------------------------------------------------------------------

_GLYPH_SRC = {
    "A": ".###.|#...#|#...#|#####|#...#|#...#|#...#",
    "B": "####.|#...#|#...#|####.|#...#|#...#|####.",
    "C": ".###.|#...#|#....|#....|#....|#...#|.###.",
    "D": "####.|#...#|#...#|#...#|#...#|#...#|####.",
    "E": "#####|#....|#....|####.|#....|#....|#####",
    "F": "#####|#....|#....|####.|#....|#....|#....",
    "G": ".###.|#...#|#....|#.###|#...#|#...#|.####",
    "H": "#...#|#...#|#...#|#####|#...#|#...#|#...#",
    "I": ".###.|..#..|..#..|..#..|..#..|..#..|.###.",
    "J": "..###|...#.|...#.|...#.|...#.|#..#.|.##..",
    "K": "#...#|#..#.|#.#..|##...|#.#..|#..#.|#...#",
    "L": "#....|#....|#....|#....|#....|#....|#####",
    "M": "#...#|##.##|#.#.#|#.#.#|#...#|#...#|#...#",
    "N": "#...#|#...#|##..#|#.#.#|#..##|#...#|#...#",
    "O": ".###.|#...#|#...#|#...#|#...#|#...#|.###.",
    "P": "####.|#...#|#...#|####.|#....|#....|#....",
    "Q": ".###.|#...#|#...#|#...#|#.#.#|#..#.|.##.#",
    "R": "####.|#...#|#...#|####.|#.#..|#..#.|#...#",
    "S": ".####|#....|#....|.###.|....#|....#|####.",
    "T": "#####|..#..|..#..|..#..|..#..|..#..|..#..",
    "U": "#...#|#...#|#...#|#...#|#...#|#...#|.###.",
    "V": "#...#|#...#|#...#|#...#|#...#|.#.#.|..#..",
    "W": "#...#|#...#|#...#|#.#.#|#.#.#|#.#.#|.#.#.",
    "X": "#...#|#...#|.#.#.|..#..|.#.#.|#...#|#...#",
    "Y": "#...#|#...#|.#.#.|..#..|..#..|..#..|..#..",
    "Z": "#####|....#|...#.|..#..|.#...|#....|#####",
    "0": ".###.|#...#|#..##|#.#.#|##..#|#...#|.###.",
    "1": "..#..|.##..|..#..|..#..|..#..|..#..|.###.",
    "2": ".###.|#...#|....#|...#.|..#..|.#...|#####",
    "3": "#####|...#.|..#..|...#.|....#|#...#|.###.",
    "4": "...#.|..##.|.#.#.|#..#.|#####|...#.|...#.",
    "5": "#####|#....|####.|....#|....#|#...#|.###.",
    "6": "..##.|.#...|#....|####.|#...#|#...#|.###.",
    "7": "#####|....#|...#.|..#..|.#...|.#...|.#...",
    "8": ".###.|#...#|#...#|.###.|#...#|#...#|.###.",
    "9": ".###.|#...#|#...#|.####|....#|...#.|.##..",
    " ": ".....|.....|.....|.....|.....|.....|.....",
    ".": ".....|.....|.....|.....|.....|.##..|.##..",
    ",": ".....|.....|.....|.....|.##..|..#..|.#...",
    "-": ".....|.....|.....|.###.|.....|.....|.....",
    "+": ".....|..#..|..#..|#####|..#..|..#..|.....",
    "(": "...#.|..#..|.#...|.#...|.#...|..#..|...#.",
    ")": ".#...|..#..|...#.|...#.|...#.|..#..|.#...",
    "[": ".###.|.#...|.#...|.#...|.#...|.#...|.###.",
    "]": ".###.|...#.|...#.|...#.|...#.|...#.|.###.",
    "/": ".....|....#|...#.|..#..|.#...|#....|.....",
    ":": ".....|.##..|.##..|.....|.##..|.##..|.....",
    "%": "##...|##..#|...#.|..#..|.#...|#..##|...##",
    "=": ".....|.....|#####|.....|#####|.....|.....",
}
GLYPHS = {k: v.split("|") for k, v in _GLYPH_SRC.items()}


class Canvas:
    """8-bit grayscale pixel buffer with a few drawing primitives."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray([255]) * (w * h)

    def set(self, x, y, v):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = v

    def dot(self, x, y, v, size=1):
        x0 = int(round(x)) - size // 2
        y0 = int(round(y)) - size // 2
        for yy in range(y0, y0 + size):
            for xx in range(x0, x0 + size):
                self.set(xx, yy, v)

    @staticmethod
    def _dash_on(d, pattern, period):
        d %= period
        for i, seg in enumerate(pattern):
            if d < seg:
                return i % 2 == 0
            d -= seg
        return False

    def polyline(self, pts, v, width=1, pattern=None):
        """Draw connected segments; the dash pattern runs continuously."""
        period = float(sum(pattern)) if pattern else 0.0
        travelled = 0.0
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            dx, dy = x1 - x0, y1 - y0
            length = math.hypot(dx, dy)
            n = max(1, int(length * 2))
            for k in range(n + 1):
                t = k / n
                if pattern and not self._dash_on(travelled + t * length,
                                                 pattern, period):
                    continue
                self.dot(x0 + t * dx, y0 + t * dy, v, width)
            travelled += length

    def marker(self, x, y, kind, r, v):
        x, y = int(round(x)), int(round(y))
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if kind == "o":
                    ok = dx * dx + dy * dy <= r * r + r
                elif kind == "s":
                    ok = abs(dx) < r and abs(dy) < r
                elif kind == "^":
                    ok = 2 * abs(dx) <= dy + r
                else:  # diamond
                    ok = abs(dx) + abs(dy) <= r
                if ok:
                    self.set(x + dx, y + dy, v)

    def text(self, x, y, s, v=0, scale=2, align="left", vertical=False):
        """Draw text with the 5x7 font.

        Horizontal: y is the top edge, align is relative to x.
        Vertical (reads bottom to top): x is the left edge, align is relative
        to y.
        """
        x, y = int(round(x)), int(round(y))
        width = len(s) * 6 * scale - scale
        if align == "center":
            off = -(width // 2)
        elif align == "right":
            off = -width
        else:
            off = 0
        for ci, ch in enumerate(s):
            rows = GLYPHS.get(ch, GLYPHS[" "])
            for gy, row in enumerate(rows):
                for gx, bit in enumerate(row):
                    if bit != "#":
                        continue
                    u = off + (ci * 6 + gx) * scale
                    for sy in range(scale):
                        for sx in range(scale):
                            if vertical:
                                self.set(x + gy * scale + sy, y - (u + sx), v)
                            else:
                                self.set(x + u + sx, y + gy * scale + sy, v)

    def save_png(self, path):
        raw = b"".join(b"\x00" + bytes(self.px[r * self.w:(r + 1) * self.w])
                        for r in range(self.h))

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h,
                                            8, 0, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw, 9))
               + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)


def nice_ticks(lo, hi, target=5):
    """Round tick positions (multiples of 1, 2 or 5 x 10^k) inside [lo, hi]."""
    span = hi - lo
    mag = 10.0 ** math.floor(math.log10(span / target))
    step = 10.0 * mag
    for m in (1.0, 2.0, 5.0, 10.0):
        if span / (m * mag) <= target + 1:
            step = m * mag
            break
    k0 = math.ceil(lo / step - 1e-9)
    k1 = math.floor(hi / step + 1e-9)
    return [k * step for k in range(k0, k1 + 1)], step


def fmt_tick(t, step):
    decimals = max(0, -int(math.floor(math.log10(step) + 1e-9)))
    s = "%.*f" % (decimals, t)
    return s[1:] if s.strip("-0.") == "" and s.startswith("-") else s


GRID_GRAY = 225


class Axes:
    """A rectangular plot region with linear x and y axes."""

    def __init__(self, cv, box, xticks, ydata_range):
        self.cv = cv
        self.l, self.t, self.r, self.b = box
        self.xticks = xticks
        self.x0, self.x1 = xticks[0], xticks[-1]
        lo, hi = ydata_range
        span = (hi - lo) or 1.0
        self.y0, self.y1 = lo - 0.05 * span, hi + 0.05 * span
        self.yticks, self.ystep = nice_ticks(self.y0, self.y1)

    def px(self, x):
        return self.l + (x - self.x0) / (self.x1 - self.x0) * (self.r - self.l)

    def py(self, y):
        return self.b - (y - self.y0) / (self.y1 - self.y0) * (self.b - self.t)

    def draw(self, title, xlabel, ylabel):
        cv, l, t, r, b = self.cv, self.l, self.t, self.r, self.b
        for xt in self.xticks:
            X = self.px(xt)
            cv.polyline([(X, t), (X, b)], GRID_GRAY)
            cv.polyline([(X, b), (X, b + 5)], 0)
            cv.text(X, b + 10, "%g" % xt, align="center")
        for yt in self.yticks:
            Y = self.py(yt)
            cv.polyline([(l, Y), (r, Y)], GRID_GRAY)
            cv.polyline([(l - 5, Y), (l, Y)], 0)
            cv.text(l - 10, Y - 7, fmt_tick(yt, self.ystep), align="right")
        cv.polyline([(l, t), (r, t), (r, b), (l, b), (l, t)], 0, 2)
        cv.text((l + r) / 2, t - 26, title, align="center")
        cv.text((l + r) / 2, b + 38, xlabel, align="center")
        cv.text(l - 95, (t + b) / 2, ylabel, align="center", vertical=True)

    def plot(self, xs, ys, v, width=2, pattern=None, marker=None, markevery=5):
        pts = [(self.px(x), self.py(y)) for x, y in zip(xs, ys)]
        self.cv.polyline(pts, v, width, pattern)
        if marker:
            for X, Y in pts[::markevery]:
                self.cv.marker(X, Y, marker, 4, v)

    def vline(self, x, v=128, pattern=(6, 4)):
        X = self.px(x)
        self.cv.polyline([(X, self.t), (X, self.b)], v, 1, pattern)


def draw_legend(cv, x, y, entries):
    """entries: (label, gray, width, pattern, marker) tuples, one per row."""
    for i, (label, v, width, pattern, marker) in enumerate(entries):
        yy = y + i * 28
        cv.polyline([(x, yy + 7), (x + 44, yy + 7)], v, width, pattern)
        if marker:
            cv.marker(x + 22, yy + 7, marker, 4, v)
        cv.text(x + 56, yy, label)


def make_figure(curves, parts, path):
    """Two panels: error vs theta per variant, and the clip/round split for t3."""
    cv = Canvas(1200, 680)
    cv.text(600, 14, "SYNTHETIC DATA: MXFP4-STYLE POWER-OF-TWO BLOCK SCALE SWEEP",
            align="center")
    xticks = [3, 4, 5, 6, 7, 8]

    db = {v: [to_db(e) for e in curves[v]] for v in VARIANTS}
    all_db = [d for v in VARIANTS for d in db[v]]
    ax1 = Axes(cv, (110, 80, 560, 470), xticks, (min(all_db), max(all_db)))
    ax1.draw("ERROR VS THETA, PER VARIANT",
             "THETA: BLOCK MAX IN (THETA/2, THETA]",
             "ERROR (DB, LOWER IS BETTER)")
    ax1.vline(FP4_MAX)
    ax1.text_x = ax1.px(FP4_MAX) - 8
    cv.text(ax1.text_x, ax1.b - 44, "NO CLIPPING", v=90, align="right")
    cv.text(ax1.text_x, ax1.b - 24, "TO THE LEFT", v=90, align="right")
    for v in VARIANTS:
        gray, pattern, marker = STYLES[v]
        ax1.plot(THETAS, db[v], gray, 2, pattern, marker)
    draw_legend(cv, 110, 540, [(FIG_LABELS[v], STYLES[v][0], 2, STYLES[v][1],
                                STYLES[v][2]) for v in VARIANTS])

    tot, clp, rnd = ([100.0 * e for e in seq] for seq in parts)
    ax2 = Axes(cv, (700, 80, 1150, 470), xticks, (0.0, max(tot)))
    ax2.draw("SPLIT FOR STUDENT-T (NO ROTATION)", "THETA",
             "ERROR ENERGY (% OF SIGNAL)")
    ax2.vline(FP4_MAX)
    ax2.plot(THETAS, tot, 0, 2)
    ax2.plot(THETAS, rnd, 100, 2, (12, 6))
    ax2.plot(THETAS, clp, 150, 3, (3, 5))
    draw_legend(cv, 700, 540, [("TOTAL", 0, 2, None, None),
                               ("ROUNDING PART", 100, 2, (12, 6), None),
                               ("CLIPPING PART", 150, 3, (3, 5), None)])
    cv.save_png(path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Run the toy sweep, print a summary, write results.json and figure.png."""
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = random.Random(SEED)
    data = make_data(rng)

    curves, t3_parts = {}, None
    results = {}
    best_db = {}
    print("Toy MXFP4-style scale sweep on synthetic data (block size %d, %d blocks)"
          % (BLOCK, N_BLOCKS))
    print("%-28s %10s %10s %8s %10s" % ("variant", "floor dB", "theta=6 dB",
                                         "best th", "best dB"))
    i6 = min(range(len(THETAS)), key=lambda i: abs(THETAS[i] - 6.0))
    for v in VARIANTS:
        tot, clp, rnd = sweep(data[v])
        curves[v] = tot
        ib = min(range(len(tot)), key=lambda i: tot[i])
        if v == "t3":
            t3_parts = (tot, clp, rnd)
            results["t3_clip_share_at_best"] = round(clp[ib] / tot[ib], 4)
        floor_db = to_db(floor_rule_error(data[v]))
        best_db[v] = to_db(tot[ib])
        print("%-28s %10.2f %10.2f %8.1f %10.2f" % (
            LABELS[v], floor_db, to_db(tot[i6]), THETAS[ib], best_db[v]))
        results["best_theta_" + v] = float(THETAS[ib])
        results["gain_db_" + v] = round(floor_db - best_db[v], 3)

    results["rot_gain_db_t3"] = round(best_db["t3"] - best_db["t3_rot"], 3)
    results["block_size"] = BLOCK
    results["n_blocks"] = N_BLOCKS
    print("gain_db = floor-rule error minus best-theta error (positive means the")
    print("best theta in this sweep has lower error than the floor rule).")
    print("rot_gain_db_t3 = best Student-t error minus best rotated error: %.3f dB"
          % results["rot_gain_db_t3"])
    print("t3_clip_share_at_best = clipping share of Student-t error at its best "
          "theta: %.4f" % results["t3_clip_share_at_best"])

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2, sort_keys=True)
    make_figure(curves, t3_parts, os.path.join(OUT_DIR, "figure.png"))
    print("Wrote results/results.json and results/figure.png")


if __name__ == "__main__":
    main()
