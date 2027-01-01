"""
Animated figures for the SYR2K report (doc/benchmarks/syr2k.md).

Usage (from the repository root):
    python3 benchmarks/syr2k_animations.py [out_dir]          # default out_dir: doc/benchmarks/syr2k

Writes one looping GIF per idea: the kernel and its triangle, loop order and memory strides, fastmath
partial sums, the prange race, loop jamming, cache reuse from tiling, the 4 x 2 micro-kernel and the np.dot tiles.
Only Pillow and matplotlib (for its bundled DejaVu fonts) are needed.
"""
import os
import sys

import matplotlib.font_manager as fm
from PIL import Image, ImageDraw, ImageFont

BG, INK, INK2, INK3, RULE, CELL = "#FFFFFF", "#131C26", "#465262", "#6A7584", "#D2D8E0", "#ECEFF4"
ACC, ACC_SOFT, AMB, AMB_SOFT, AMB_INK = "#2A43C2", "#E3E8FA", "#E3A33A", "#FAEFD6", "#8F5B00"
GOOD, GOOD_SOFT, BAD, BAD_SOFT = "#1B784C", "#DCEFE4", "#B03824", "#F7E0DA"
THREADS = ["#2A43C2", "#E3A33A", "#1B784C", "#8A2E9E"]

_FONTS = {}


def font(size, bold=False, mono=False):
    key = (size, bold, mono)
    if key not in _FONTS:
        family = "DejaVu Sans Mono" if mono else "DejaVu Sans"
        path = fm.findfont(fm.FontProperties(family=family, weight="bold" if bold else "normal"))
        _FONTS[key] = ImageFont.truetype(path, size)
    return _FONTS[key]


def canvas(w, h):
    im = Image.new("RGB", (w, h), BG)
    return im, ImageDraw.Draw(im)


def text(d, xy, s, size=14, color=INK, bold=False, mono=False, anchor="la"):
    d.text(xy, s, fill=color, font=font(size, bold, mono), anchor=anchor)


def box(d, x, y, w, h, fill=CELL, outline=None, width=2, r=3):
    d.rounded_rectangle([x, y, x + w - 1, y + h - 1], radius=r, fill=fill, outline=outline, width=width)


def hatch(d, x, y, w, h, color=RULE, step=6):
    """Diagonal hatching clipped to the box (marks cells that are never written)."""
    for t in range(-h, w, step):
        x0, y0, x1, y1 = x + t, y + h, x + t + h, y
        if x0 < x:
            y0 -= x - x0
            x0 = x
        if x1 > x + w:
            y1 += x1 - (x + w)
            x1 = x + w
        if x1 > x0:
            d.line([x0, y0, x1, y1], fill=color, width=1)


def arrow(d, x0, y0, x1, y1, color=INK2, width=2):
    d.line([x0, y0, x1, y1], fill=color, width=width)
    import math
    a = math.atan2(y1 - y0, x1 - x0)
    for s in (-0.45, 0.45):
        d.line([x1, y1, x1 - 9 * math.cos(a + s), y1 - 9 * math.sin(a + s)], fill=color, width=width)


def save(frames, durations, path):
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(f"wrote {path} ({len(frames)} frames, {os.path.getsize(path) // 1024} KB)")


# ---------------------------------------------------------------------------------------------------
# 1. The kernel: every cell of the lower triangle is two dot products between rows i and j
# ---------------------------------------------------------------------------------------------------
def anim_kernel(path):
    N, M, S = 8, 3, 30
    cells = [(i, j) for i in range(N) for j in range(i + 1)]
    frames, durs = [], []
    for t in range(len(cells) + 1):
        im, d = canvas(900, 400)
        text(d, (30, 18), "C := α·A·Bᵀ + α·B·Aᵀ + β·C   (lower triangle only, j ≤ i)", 17, bold=True)
        cur = cells[t] if t < len(cells) else None
        ax, bx, cx, y0 = 40, 170, 330, 86
        text(d, (ax, y0 - 26), "A  (N × M)", 13, INK2, bold=True)
        text(d, (bx, y0 - 26), "B  (N × M)", 13, INK2, bold=True)
        text(d, (cx, y0 - 26), "C  (N × N)", 13, INK2, bold=True)
        for r in range(N):
            for k in range(M):
                for base, mat in ((ax, "A"), (bx, "B")):
                    fill, out = CELL, None
                    if cur:
                        i, j = cur
                        first = (mat == "A" and r == i) or (mat == "B" and r == j)    # A_i · B_j
                        second = (mat == "B" and r == i) or (mat == "A" and r == j)   # B_i · A_j
                        if first and second:
                            fill, out = ACC_SOFT, AMB
                        elif first:
                            fill, out = ACC_SOFT, ACC
                        elif second:
                            fill, out = AMB_SOFT, AMB
                    box(d, base + k * (S + 2), y0 + r * (S + 2), S, S, fill, out)
            text(d, (ax - 8, y0 + r * (S + 2) + S // 2), str(r), 11, INK3, anchor="rm")
        for r in range(N):
            for c in range(N):
                x, y = cx + c * (S + 2), y0 + r * (S + 2)
                if c > r:
                    box(d, x, y, S, S, BG, RULE, 1)
                    hatch(d, x + 1, y + 1, S - 2, S - 2)
                    continue
                done = (r, c) in cells[:t]
                fill = ACC if cur == (r, c) else (GOOD_SOFT if done else CELL)
                box(d, x, y, S, S, fill)
        px = 630
        if cur:
            i, j = cur
            text(d, (px, y0), f"cell ({i}, {j})", 16, bold=True)
            text(d, (px, y0 + 34), f"C[{i}][{j}] = β·C[{i}][{j}]", 14, mono=True)
            first = f"   + α·( A{i}·B{j} "
            text(d, (px, y0 + 58), first, 14, ACC, mono=True)
            text(d, (px + font(14, mono=True).getlength(first), y0 + 58), f"+ B{i}·A{j} )", 14, AMB_INK, mono=True)
        else:
            text(d, (px, y0), "all 36 cells done", 16, bold=True)
        text(d, (px, y0 + 104), "each cell: two dot products", 13, INK2)
        text(d, (px, y0 + 124), "of length M, 4M flops", 13, INK2)
        text(d, (px, y0 + 164), f"cells: {min(t, len(cells))} / {len(cells)}", 13, INK2, mono=True)
        text(d, (px, y0 + 190), "N = 1200: 720,600 of", 13, INK2)
        text(d, (px, y0 + 210), "1,440,000 cells, 2.88 GFLOP", 13, INK2)
        text(d, (30, 372), "blue: A_i · B_j      amber: B_i · A_j      green: finished      hatched: upper triangle, left untouched", 12, INK3)
        frames.append(im)
        durs.append(900 if t == 0 else (2200 if t == len(cells) else 230))
    save(frames, durs, path)


# ---------------------------------------------------------------------------------------------------
# 2. Loop order: i,k,j (PolyBench) walks down columns of A; i,j,k walks along rows
# ---------------------------------------------------------------------------------------------------
def anim_loop_order(path):
    N, M = 5, 4
    orders = {
        "i, k, j  (PolyBench, baseline 1)": [(i, j, k) for i in range(N) for k in range(M) for j in range(i + 1)],
        "i, j, k  (baseline 2, k innermost)": [(i, j, k) for i in range(N) for j in range(i + 1) for k in range(M)],
    }
    steps = len(next(iter(orders.values())))
    frames, durs = [], []
    for t in range(steps + 1):
        im, d = canvas(900, 430)
        for p, (title, seq) in enumerate(orders.items()):
            ox = 20 + p * 450
            text(d, (ox, 14), title, 15, bold=True)
            progress = {}
            for (i, j, k) in seq[:t]:
                progress[(i, j)] = progress.get((i, j), 0) + 1
            cur = seq[t] if t < steps else None
            prev = seq[t - 1] if 0 < t <= steps else None
            S = 30
            text(d, (ox, 44), "C (lower triangle)", 12, INK2)
            for r in range(N):
                for c in range(r + 1):
                    x, y = ox + c * (S + 3), 62 + r * (S + 3)
                    n = progress.get((r, c), 0)
                    box(d, x, y, S, S, GOOD_SOFT if n == M else CELL)
                    if 0 < n < M:
                        h = int(S * n / M)
                        d.rectangle([x, y + S - h, x + S - 1, y + S - 1], fill=ACC_SOFT)
                    if cur and (r, c) == (cur[0], cur[1]):
                        box(d, x, y, S, S, None, ACC, 3)
            ax = ox + 200
            text(d, (ax, 44), "A  (reads A[j, k])", 12, INK2)
            for r in range(N):
                for k in range(M):
                    x, y = ax + k * (S + 3), 62 + r * (S + 3)
                    fill = ACC if cur and (r, k) == (cur[1], cur[2]) else CELL
                    box(d, x, y, S, S, fill, AMB if prev and (r, k) == (prev[1], prev[2]) and fill == CELL else None)
            # A as it sits in memory: row after row
            my = 250
            text(d, (ox, my - 22), "A in memory (row-major): one row after another", 12, INK2)
            W = 20
            for a in range(N * M):
                x = ox + a * W
                r, k = divmod(a, M)
                fill = ACC if cur and a == cur[1] * M + cur[2] else (CELL if r % 2 == 0 else "#E1E6ED")
                d.rectangle([x, my, x + W - 2, my + 22], fill=fill)
            for r in range(N):
                text(d, (ox + r * M * W + (M * W) // 2, my + 28), f"row {r}", 10, INK3, anchor="ma")
            jumps = sum(1 for a, b in zip(seq[:t], seq[1:t]) if a[0] == b[0] and abs((b[1] * M + b[2]) - (a[1] * M + a[2])) >= M)
            if cur and prev and cur[0] == prev[0]:
                a0, a1 = prev[1] * M + prev[2], cur[1] * M + cur[2]
                delta = a1 - a0
                col = GOOD if abs(delta) == 1 else BAD
                x0, x1 = ox + a0 * W + W // 2, ox + a1 * W + W // 2
                if x0 != x1:
                    d.line([x0, my - 4, x0, my - 12, x1, my - 12], fill=col, width=2)
                    arrow(d, x1, my - 12, x1, my - 3, col)
                label = "+1: next element, same cache line" if abs(delta) == 1 else f"{delta:+d}: a whole row away, a new cache line"
                text(d, (ox, my + 52), f"address step {label}", 12, col, bold=True)
            text(d, (ox, my + 78), f"row-sized jumps so far: {jumps}", 13, INK2, mono=True)
            text(d, (ox, my + 100), f"reads so far: {t}", 13, INK2, mono=True)
        text(d, (20, 404), "At N = 1200, M = 1000 a row is 8 KB: i,k,j takes a new cache line on every read of A[j, k] and B[j, k].  1.30 → 4.19 GFLOP/s", 12, INK3)
        frames.append(im)
        durs.append(900 if t == 0 else (2500 if t == steps else 160))
    save(frames, durs, path)


# ---------------------------------------------------------------------------------------------------
# 3. fastmath: a reduction in strict order is one long chain; reassociation gives 4 partial sums
# ---------------------------------------------------------------------------------------------------
def anim_fastmath(path):
    P = 16
    frames, durs = [], []
    T = 16
    for t in range(T + 1):
        im, d = canvas(900, 360)
        text(d, (20, 14), "One cell’s dot product (k innermost): 16 products p0 … p15 added into one sum", 15, bold=True)
        # strict
        text(d, (20, 52), "strict IEEE order (no fastmath): one accumulator, each add waits for the previous one", 13, INK2, bold=True)
        for k in range(P):
            box(d, 20 + k * 40, 76, 36, 30, GOOD_SOFT if k < t else CELL, ACC if k == t - 1 else None)
            text(d, (38 + k * 40, 91), f"p{k}", 11, INK, mono=True, anchor="mm")
        box(d, 700, 74, 170, 34, ACC_SOFT)
        text(d, (785, 91), f"sum of {min(t, P)} products", 12, INK, anchor="mm")
        text(d, (20, 118), f"adds done one after another: {min(t, P)}", 13, INK2, mono=True)
        # fastmath
        text(d, (20, 160), "fastmath: reassociation allowed, 4 partial sums in one 256-bit AVX2 register", 13, INK2, bold=True)
        lane_steps = min(t, 4)
        for lane in range(4):
            y = 186 + lane * 30
            for s in range(4):
                k = s * 4 + lane
                box(d, 20 + s * 40, y, 36, 26, GOOD_SOFT if s < lane_steps else CELL, THREADS[0] if s == lane_steps - 1 and t <= 4 else None)
                text(d, (38 + s * 40, y + 13), f"p{k}", 11, INK, mono=True, anchor="mm")
            box(d, 200, y, 110, 26, ACC_SOFT)
            text(d, (255, y + 13), f"lane {lane}", 11, anchor="mm")
        if t >= 5:
            for lane in range(0, 4, 2):
                arrow(d, 312, 199 + lane * 30 + 15, 360, 214 + lane * 30, INK3)
            box(d, 362, 200, 100, 26, ACC_SOFT)
            box(d, 362, 260, 100, 26, ACC_SOFT)
            text(d, (412, 213), "lane 0 + 1", 11, anchor="mm")
            text(d, (412, 273), "lane 2 + 3", 11, anchor="mm")
        if t >= 6:
            arrow(d, 464, 213, 510, 238, INK3)
            arrow(d, 464, 273, 510, 248, INK3)
            box(d, 512, 230, 110, 26, GOOD_SOFT)
            text(d, (567, 243), "final sum", 11, bold=True, anchor="mm")
        text(d, (660, 200), f"adds in sequence: {min(t, 4) + max(0, min(t, 6) - 4)}", 13, INK2, mono=True)
        text(d, (660, 224), "M = 1000: 1000 → 252", 13, INK2, mono=True)
        text(d, (20, 330), "Floating-point + is not associative, so strict mode must keep the chain. fastmath: 4.19 → 8.17 GFLOP/s (2.0×).", 12, INK3)
        frames.append(im)
        durs.append(900 if t == 0 else (2500 if t == T else 380))
    save(frames, durs, path)


# ---------------------------------------------------------------------------------------------------
# 4. The race: prange over k, every thread read-modify-writes the same C[i, j]
# ---------------------------------------------------------------------------------------------------
def anim_race(path):
    phases = [
        ("C[i, j] starts at 0; 4 threads each own 1/4 of the k loop (each part adds 10)", 0, [None] * 4, [None] * 4, 0, None),
        ("all threads read C[i, j] into a register", 0, [0] * 4, [0] * 4, 0, None),
        ("each adds its share in its own register", 0, [10] * 4, [10] * 4, 0, None),
        ("T2 writes back", 10, [10] * 4, [10] * 4, 10, 2),
        ("T0 writes back: overwrites T2’s value", 10, [10] * 4, [10] * 4, 20, 0),
        ("T3 writes back", 10, [10] * 4, [10] * 4, 30, 3),
        ("T1 writes back: last writer wins", 10, [10] * 4, [10] * 4, 40, 1),
        ("result 10 instead of 40: three updates lost;  reduction: correct", 10, [10] * 4, [10] * 4, 40, None),
    ]
    frames, durs = [], []
    for n, (cap, race_c, regs, accs, red_c, writer) in enumerate(phases):
        im, d = canvas(900, 390)
        text(d, (20, 14), cap, 14, bold=True)
        for p, title in enumerate(("prange over k, C[i, j] += …   (race)", "prange over k into a scalar acc   (reduction)")):
            ox = 20 + p * 450
            text(d, (ox, 50), title, 13, BAD if p == 0 else GOOD, bold=True)
            final = n == len(phases) - 1
            val = race_c if p == 0 else (red_c if n >= 3 else 0)
            col = BAD_SOFT if (p == 0 and final) else (GOOD_SOFT if (p == 1 and final) else ACC_SOFT)
            box(d, ox + 150, 82, 130, 48, col)
            text(d, (ox + 215, 96), "C[i, j]" if p == 0 else "C[i, j]", 11, INK2, anchor="ma")
            text(d, (ox + 215, 112), str(val), 16, bold=True, anchor="ma")
            for th in range(4):
                tx = ox + 10 + th * 105
                box(d, tx, 200, 95, 70, BG, THREADS[th], 2)
                text(d, (tx + 47, 208), f"T{th}", 12, THREADS[th], bold=True, anchor="ma")
                v = regs[th] if p == 0 else accs[th]
                label = "register" if p == 0 else "private acc"
                text(d, (tx + 47, 228), label, 10, INK3, anchor="ma")
                text(d, (tx + 47, 244), "–" if v is None else str(v), 15, bold=True, anchor="ma")
                if p == 0 and n == 1:
                    arrow(d, ox + 215, 132, tx + 47, 198, INK3)
                if p == 0 and writer == th:
                    arrow(d, tx + 47, 198, ox + 215, 132, BAD, 3)
            if p == 1 and 3 <= n <= 6:
                th = n - 3
                arrow(d, ox + 10 + th * 105 + 47, 198, ox + 215, 132, GOOD, 3)
                text(d, (ox + 215, 150), "partial sums added once, at the end", 11, GOOD, anchor="ma")
        text(d, (20, 300), "Each thread read the old value once, added its share in a register, and wrote back: whoever writes last", 12, INK2)
        text(d, (20, 318), "erases the others. With acc += …, Numba gives every thread a private copy and adds the copies at the end.", 12, INK2)
        text(d, (20, 356), "Numba does not check this: the racy loop compiles and runs, and the answer is wrong and changes from run to run.", 12, INK3)
        frames.append(im)
        durs.append(2600 if n == len(phases) - 1 else 1100)
    save(frames, durs, path)


# ---------------------------------------------------------------------------------------------------
# 4b. Loop jamming: one loop over the cells of the triangle, split evenly between the threads
# ---------------------------------------------------------------------------------------------------
def anim_loop_jamming(path):
    import math
    N, P, S = 8, 4, 30
    cells = [(i, j) for i in range(N) for j in range(i + 1)]
    # prange over i, static split: equal numbers of rows per thread
    rows = {th: [c for c in cells if c[0] * P // N == th] for th in range(P)}
    # loop jamming, static split: equal numbers of cells per thread
    per = len(cells) // P
    jam = {th: cells[th * per:(th + 1) * per] for th in range(P)}
    end = max(len(v) for v in rows.values())
    frames, durs = [], []
    for t in range(end + 1):
        im, d = canvas(900, 476)
        text(d, (20, 12), "4 threads, one cell per thread per time step (every cell costs the same 2M multiply-adds)", 14, bold=True)
        for p, (title, split) in enumerate((("prange over i: equal rows per thread", rows),
                                            ("loop jamming: equal cells per thread", jam))):
            ox = 20 + p * 450
            text(d, (ox, 44), title, 14, bold=True)
            owner = {c: th for th, lst in split.items() for c in lst}
            done = {c for th, lst in split.items() for c in lst[:t]}
            cur = {lst[t]: th for th, lst in split.items() if t < len(lst)}
            for (i, j) in cells:
                x, y = ox + j * (S + 3), 72 + i * (S + 3)
                col = THREADS[owner[(i, j)]]
                if (i, j) in cur:
                    box(d, x, y, S, S, col)
                elif (i, j) in done:
                    box(d, x, y, S, S, BG, col, 2)
                    d.rectangle([x + 4, y + 4, x + S - 5, y + S - 5], fill=col)
                else:
                    box(d, x, y, S, S, CELL, col, 1)
                if p == 1:
                    q = i * (i + 1) // 2 + j
                    text(d, (x + S // 2, y + S // 2), str(q), 10, BG if ((i, j) in cur or (i, j) in done) else INK3, anchor="mm")
            for th in range(P):
                n_done = min(t, len(split[th]))
                text(d, (ox + 300, 90 + th * 24), f"T{th}: {n_done:2d} / {len(split[th]):2d}", 12, THREADS[th], bold=True, mono=True)
            finish = max(len(v) for v in split.values())
            text(d, (ox + 300, 196), f"done at t = {finish}", 12, INK2, mono=True)
        # index recovery for the cell T1 is working on in the jammed loop
        text(d, (20, 356), f"time step: {t}", 13, INK2, mono=True)
        if t < per:
            q = per + t
            i = int((math.sqrt(8 * q + 1) - 1) / 2)
            j = q - i * (i + 1) // 2
            text(d, (20, 384), f"T1 at p = {q}:   i = int((√(8·{q} + 1) − 1) / 2) = int({(math.sqrt(8 * q + 1) - 1) / 2:.2f}) = {i}"
                 f"      j = p − i(i+1)/2 = {q} − {i * (i + 1) // 2} = {j}", 13, INK, mono=True)
        text(d, (20, 430), "Row i has i + 1 cells, so equal numbers of rows are unequal work: the thread with the last rows finishes last.", 12, INK2)
        text(d, (20, 450), "Jamming i and j into one loop over p = i(i+1)/2 + j gives every thread the same number of cells.", 12, INK2)
        frames.append(im)
        durs.append(900 if t == 0 else (2600 if t == end else 480))
    save(frames, durs, path)


# ---------------------------------------------------------------------------------------------------
# 5. Tiling: rows of A and B reused from cache across the rows i of one tile
# ---------------------------------------------------------------------------------------------------
def _tiling_orders(N, T):
    untiled = [(i, j) for i in range(N) for j in range(i + 1)]
    tiled = []
    for b in range(0, N, T):
        for j0 in range(0, b + T, T):
            for i in range(b, min(b + T, N)):
                for j in range(j0, min(j0 + T, i + 1)):
                    tiled.append((i, j))
    return untiled, tiled


def anim_tiling(path):
    N, T, CAP, S = 12, 4, 4, 19
    orders = dict(zip(("untiled: row by row (baseline 4)", "tiled i, j by 4 (baseline 5)"), _tiling_orders(N, T)))
    # replay an LRU cache of CAP rows (row j of A and B) for each order
    traces = {}
    for name, seq in orders.items():
        cache, misses, trace = [], 0, []
        for (i, j) in seq:
            hit = j in cache
            if hit:
                cache.remove(j)
            else:
                misses += 1
                if len(cache) == CAP:
                    cache.pop(0)
            cache.append(j)
            trace.append((list(cache), hit, misses))
        traces[name] = trace
    steps = len(orders[next(iter(orders))])
    frames, durs = [], []
    for t in range(steps + 1):
        im, d = canvas(900, 420)
        text(d, (20, 12), "Each cell (i, j) needs row j of A and B.  The cache below holds 4 such rows (least recently used goes first).", 13, bold=True)
        for p, (name, seq) in enumerate(orders.items()):
            ox = 20 + p * 450
            text(d, (ox, 40), name, 14, bold=True)
            cur = seq[t] if t < steps else None
            done = set(seq[:t])
            for r in range(N):
                for c in range(r + 1):
                    x, y = ox + c * (S + 2), 66 + r * (S + 2)
                    box(d, x, y, S, S, ACC if cur == (r, c) else (GOOD_SOFT if (r, c) in done else CELL), r=2)
            if p == 1:
                for b in range(0, N, T):
                    for j0 in range(0, b + T, T):
                        x, y = ox + j0 * (S + 2) - 1, 66 + b * (S + 2) - 1
                        w = T * (S + 2)
                        active = cur and b <= cur[0] < b + T and j0 <= cur[1] < j0 + T
                        d.rectangle([x, y, x + w, y + w], outline=INK if active else INK3, width=2 if active else 1)
            cx = ox + 285
            text(d, (cx, 66), "cache: rows of A, B", 11, INK2)
            cache, hit, misses = traces[name][min(t, steps - 1)] if t else ([], None, 0)
            for s in range(CAP):
                y = 86 + s * 30
                row = cache[s] if s < len(cache) else None
                is_cur = cur is not None and row == cur[1]
                fill = (GOOD_SOFT if hit else BAD_SOFT) if is_cur and t < steps else CELL
                box(d, cx, y, 130, 26, fill)
                text(d, (cx + 8, y + 13), "–" if row is None else f"row {row}", 12, INK if row is not None else INK3, mono=True, anchor="lm")
                if is_cur and t < steps:
                    text(d, (cx + 122, y + 13), "hit" if hit else "load", 11, GOOD if hit else BAD, bold=True, anchor="rm")
            final_m = traces[name][-1][2]
            text(d, (cx, 218), "rows loaded:", 12, INK2)
            text(d, (cx, 236), f"{misses}" + (f" (of {final_m})" if t < steps else ""), 20, BAD if p == 0 else GOOD, bold=True)
        text(d, (20, 340), "Untiled, each row i sweeps j = 0 … i, longer than the cache: every row is loaded again.  Tiled, the 4 rows of a", 12, INK2)
        text(d, (20, 358), "j-block are loaded once and reused by the 4 rows i of the tile.", 12, INK2)
        text(d, (20, 390), "N = 1200, tiles of 32: 720,600 row loads → 741 tiles × 32 = 23,712 (30× fewer).  24.3 → 45.0 GFLOP/s", 12, INK3)
        frames.append(im)
        durs.append(900 if t == 0 else (3000 if t == steps else 140))
    save(frames, durs, path)


# ---------------------------------------------------------------------------------------------------
# 6. Micro-kernel: a 4 x 2 block of cells shares its loads
# ---------------------------------------------------------------------------------------------------
def anim_microkernel(path):
    K = 6
    frames, durs = [], []
    for t in range(2 * K + 1):
        k, phase = divmod(t, 2)          # phase 0: loads, phase 1: multiply-adds
        im, d = canvas(900, 440)
        text(d, (20, 12), "Per step of k: values loaded vs multiply-adds done", 15, bold=True)
        panels = (("one cell at a time (baseline 5)", 1, 1), ("4 × 2 register block (baseline 5b)", 4, 2))
        for p, (title, R, W) in enumerate(panels):
            ox = 20 + p * 450
            text(d, (ox, 44), title, 14, bold=True)
            loads_per = 2 * R + 2 * W
            fmas_per = 2 * R * W
            steps_done = min(k + (1 if phase == 1 else 0), K) if t < 2 * K else K
            loads = min(k + 1, K) * loads_per if t < 2 * K else K * loads_per
            fmas = steps_done * fmas_per
            # rows i (A and B) and rows j (A and B), column k highlighted
            S = 16
            y = 78
            text(d, (ox, y), "rows i…i+%d of A and B" % (R - 1) if R > 1 else "row i of A and B", 11, INK2)
            for r in range(R):
                for mat in range(2):
                    yy = y + 18 + (r * 2 + mat) * (S + 2)
                    for kk in range(K):
                        on = kk == k and t < 2 * K and phase == 0
                        box(d, ox + 40 + kk * (S + 2), yy, S, S, ACC if on else (ACC_SOFT if kk < k or t >= 2 * K else CELL), r=2)
                    text(d, (ox + 34, yy + S // 2), ("A" if mat == 0 else "B") + (f"i+{r}" if r else "i"), 10, INK3, anchor="rm")
            yj = y + 18 + 2 * R * (S + 2) + 14
            text(d, (ox, yj - 14), "rows j…j+%d of A and B" % (W - 1) if W > 1 else "row j of A and B", 11, INK2)
            for w in range(W):
                for mat in range(2):
                    yy = yj + 4 + (w * 2 + mat) * (S + 2)
                    for kk in range(K):
                        on = kk == k and t < 2 * K and phase == 0
                        box(d, ox + 40 + kk * (S + 2), yy, S, S, AMB if on else (AMB_SOFT if kk < k or t >= 2 * K else CELL), r=2)
                    text(d, (ox + 34, yy + S // 2), ("A" if mat == 0 else "B") + (f"j+{w}" if w else "j"), 10, INK3, anchor="rm")
            # accumulators
            gx = ox + 240
            text(d, (gx, y), "accumulators (registers)", 11, INK2)
            for r in range(R):
                for w in range(W):
                    on = phase == 1 and t < 2 * K
                    box(d, gx + w * 46, y + 18 + r * 36, 42, 32, GOOD if on else GOOD_SOFT)
                    text(d, (gx + w * 46 + 21, y + 34 + r * 36), f"c{r}{w}", 11, BG if on else INK, mono=True, anchor="mm")
            text(d, (ox, 362), f"loads: {loads:3d}   multiply-adds: {fmas:3d}", 13, INK2, mono=True)
            text(d, (ox, 384), f"loads per multiply-add: {loads_per / fmas_per:.2f}", 14, BAD if p == 0 else GOOD, bold=True)
        text(d, (20, 418), "Each loaded A[i+r, k] serves 2 cells and each A[j+s, k] serves 4.  45.0 → 76.2 GFLOP/s with no BLAS.", 12, INK3)
        frames.append(im)
        durs.append(2500 if t == 2 * K else 520)
    save(frames, durs, path)


# ---------------------------------------------------------------------------------------------------
# 6b. Micro-kernel on a diagonal tile: 4 x 2 blocks, cells above the diagonal computed but not stored
# ---------------------------------------------------------------------------------------------------
def anim_microkernel_tile(path):
    bs, S = 8, 40
    blocks = [(i, j) for i in range(0, bs, 4) for j in range(0, min(bs, i + 4), 2)]
    frames, durs = [], []
    for t in range(len(blocks) + 1):
        im, d = canvas(900, 430)
        text(d, (20, 12), "One diagonal tile (8 × 8 here, 32 × 32 in the code) swept by 4 × 2 blocks", 14, bold=True)
        ox, oy = 50, 56
        for r in range(bs):
            text(d, (ox - 10, oy + r * (S + 2) + S // 2), str(r), 11, INK3, anchor="rm")
            text(d, (ox + r * (S + 2) + S // 2, oy - 12), str(r), 11, INK3, anchor="mm")
            for c in range(bs):
                box(d, ox + c * (S + 2), oy + r * (S + 2), S, S, CELL if c <= r else BG, None if c <= r else RULE, 1)
        computed = written = 0
        for n, (bi, bj) in enumerate(blocks[:t + 1] if t < len(blocks) else blocks):
            active = n == t
            for r in range(bi, bi + 4):
                for c in range(bj, bj + 2):
                    x, y = ox + c * (S + 2), oy + r * (S + 2)
                    if n < t or t == len(blocks):
                        computed += 1
                        written += c <= r
                    if c <= r:
                        box(d, x, y, S, S, ACC if active else GOOD_SOFT)
                    else:
                        box(d, x, y, S, S, BG, BAD if active else INK3, 2 if active else 1)
                        hatch(d, x + 2, y + 2, S - 4, S - 4, BAD if active else INK3, 5)
            bx, by = ox + bj * (S + 2) - 2, oy + bi * (S + 2) - 2
            if active:
                d.rectangle([bx, by, bx + 2 * (S + 2) + 1, by + 4 * (S + 2) + 1], outline=INK, width=3)
        lx = 440
        if t < len(blocks):
            bi, bj = blocks[t]
            text(d, (lx, 60), f"block i = {bi}…{bi + 3},  j = {bj}…{bj + 1}", 15, bold=True)
            text(d, (lx, 88), "for i in range(i0, i1, 4):", 13, INK, mono=True)
            text(d, (lx, 108), "    for j in range(j0, min(j0 + bs, i + 4), 2):", 13, INK, mono=True)
            text(d, (lx, 128), "        8 sums c00 … c31, one pass over k", 13, INK2, mono=True)
            text(d, (lx, 148), "        store only the cells with j ≤ i", 13, INK2, mono=True)
        else:
            text(d, (lx, 60), "tile done", 15, bold=True)
        text(d, (lx, 196), f"cells computed: {computed}", 13, INK2, mono=True)
        text(d, (lx, 218), f"cells stored:   {written}", 13, INK2, mono=True)
        text(d, (lx, 256), "blue/green: stored (j ≤ i)", 12, INK2)
        text(d, (lx, 276), "red hatching: computed in registers, never stored", 12, BAD)
        text(d, (lx, 310), "The j bound stops at i + 4, the last column a block of", 12, INK2)
        text(d, (lx, 328), "rows i … i+3 can need. Off-diagonal tiles are full: every", 12, INK2)
        text(d, (lx, 346), "block is stored in full, and the mask costs nothing there.", 12, INK2)
        text(d, (20, 404), "At bs = 32 the wasted cells are a thin band along the diagonal; N = 1200 is a multiple of 4, so no ragged edge.", 12, INK3)
        frames.append(im)
        durs.append(900 if t == 0 else (2600 if t == len(blocks) else 1100))
    save(frames, durs, path)


# ---------------------------------------------------------------------------------------------------
# 7. np.dot tiles: each i-block is a task; tiles on the diagonal compute (and discard) an upper half
# ---------------------------------------------------------------------------------------------------
def anim_tiles(path):
    NB, P, S = 8, 4, 38
    # dynamic schedule with chunk size 1: a free thread takes the next i-block, one tile per time unit
    free_at, owner, start = [0] * P, {}, {}
    for b in range(NB):
        th = min(range(P), key=lambda x: (free_at[x], x))
        owner[b], start[b] = th, free_at[th]
        free_at[th] += b + 1
    end = max(free_at)
    frames, durs = [], []
    for t in range(end + 1):
        im, d = canvas(900, 420)
        text(d, (20, 12), "Baseline 6: each 64 × 64 tile is two np.dot calls (BLAS dgemm); prange over i-blocks, chunk size 1", 14, bold=True)
        ox, oy = 40, 56
        for b in range(NB):
            for jb in range(b + 1):
                x, y = ox + jb * (S + 3), oy + b * (S + 3)
                done = start[b] + jb < t
                running = start[b] + jb == t
                col = THREADS[owner[b]]
                if done or running:
                    box(d, x, y, S, S, col if running else BG, col, 2)
                    if done:
                        d.rectangle([x + 3, y + 3, x + S - 4, y + S - 4], fill=col)
                else:
                    box(d, x, y, S, S, CELL)
                if jb == b:     # diagonal tile: the upper half is computed by np.dot and thrown away
                    d.polygon([(x + 3, y + 3), (x + S - 4, y + 3), (x + S - 4, y + S - 4)], fill=BG)
                    hatch(d, x + 3, y + 3, S - 7, S - 7, INK3 if (done or running) else RULE, 5)
                    d.polygon([(x + 3, y + 3), (x + S - 4, y + S - 4), (x + 3, y + S - 4)],
                              fill=col if done else (CELL if not running else col))
            text(d, (ox - 8, oy + b * (S + 3) + S // 2), f"b{b}", 11, INK3, anchor="rm")
        lx = 420
        text(d, (lx, 60), "threads", 12, INK2, bold=True)
        for th in range(P):
            busy = [b for b in range(NB) if owner[b] == th and start[b] <= t < start[b] + b + 1]
            box(d, lx, 84 + th * 34, 24, 24, THREADS[th])
            status = f"T{th}: i-block b{busy[0]}" if busy else f"T{th}: idle"
            text(d, (lx + 34, 96 + th * 34), status, 13, INK, anchor="lm")
        text(d, (lx, 238), f"time: {t} tile-times", 13, INK2, mono=True)
        text(d, (lx, 266), "one tile:", 12, INK2, bold=True)
        text(d, (lx, 286), "tile = np.dot(A[i0:i1], B[j0:j1].T)", 12, INK, mono=True)
        text(d, (lx, 304), "     + np.dot(B[i0:i1], A[j0:j1].T)", 12, INK, mono=True)
        text(d, (lx, 322), "copy back j ≤ i:  C = β·C + α·tile", 12, INK, mono=True)
        text(d, (lx, 350), "hatched: upper half of a diagonal tile,", 12, INK3)
        text(d, (lx, 368), "computed and discarded (~5% extra flops)", 12, INK3)
        text(d, (20, 396), "Row slices A[i0:i1] are C-contiguous and B[j0:j1].T is F-contiguous: BLAS gets them without copies.  76.2 → 100.8 GFLOP/s", 12, INK3)
        frames.append(im)
        durs.append(900 if t == 0 else (2600 if t == end else 420))
    save(frames, durs, path)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join("doc", "benchmarks", "syr2k")
    os.makedirs(out, exist_ok=True)
    anim_kernel(os.path.join(out, "kernel.gif"))
    anim_loop_order(os.path.join(out, "loop_order.gif"))
    anim_fastmath(os.path.join(out, "fastmath.gif"))
    anim_race(os.path.join(out, "race.gif"))
    anim_loop_jamming(os.path.join(out, "loop_jamming.gif"))
    anim_tiling(os.path.join(out, "tiling.gif"))
    anim_microkernel(os.path.join(out, "microkernel.gif"))
    anim_microkernel_tile(os.path.join(out, "microkernel_tile.gif"))
    anim_tiles(os.path.join(out, "np_dot_tiles.gif"))
