#!/usr/bin/env python3
"""64-Maze Blitz: shortest path in grid mazes.

File IO: reads the unique *.in file in MAKEFUN_INPUT_DIR (fallback
INPUT_DIR, then /input), writes <name>.out in MAKEFUN_OUTPUT_DIR
(fallback OUTPUT_DIR, then /output).

Each maze is one big-integer bitmask (bit r*C+c = cell).  Bidirectional
BFS expands whole frontier layers with a few big-int shifts, always
expanding the smaller frontier.  The first time an expansion reaches
the other side's visited set, dist_f + dist_b is exact: any cell in
the intersection has a predecessor in the expanding side's visited
set, which (visited sets being disjoint before the expansion) forces
its distance from the far end to equal that side's current depth.
Standard library only.
"""

import os
from glob import glob

# Byte translation: '#' -> '0', everything else -> '1'.
_TABLE = bytes(48 if i == 35 else 49 for i in range(256))


def solve_maze(rows, R, C):
    free = 0
    start = target = -1
    for r, row in enumerate(rows):
        # Bit c of the row mask must be column c, so reverse the row
        # before parsing it as a binary number.
        bits = row.translate(_TABLE)[::-1]
        free |= int(bits, 2) << (r * C)
        s = row.find(b"S")
        if s >= 0:
            start = r * C + s
        e = row.find(b"E")
        if e >= 0:
            target = r * C + e

    # Column edge masks via the geometric-series identity:
    # bits 0, C, 2C, ... = (2**(R*C) - 1) // (2**C - 1).
    left_edge = ((1 << (R * C)) - 1) // ((1 << C) - 1)
    not_left = ~left_edge
    not_right = ~(left_edge << (C - 1))

    frontier_f = 1 << start
    frontier_b = 1 << target
    visited_f = frontier_f
    visited_b = frontier_b
    dist_f = 0
    dist_b = 0

    while frontier_f and frontier_b:
        if frontier_f.bit_count() <= frontier_b.bit_count():
            frontier = frontier_f
            nxt = (
                ((frontier & not_right) << 1)
                | ((frontier & not_left) >> 1)
                | (frontier << C)
                | (frontier >> C)
            ) & free & ~visited_f
            dist_f += 1
            if nxt & visited_b:
                return dist_f + dist_b
            visited_f |= nxt
            frontier_f = nxt
        else:
            frontier = frontier_b
            nxt = (
                ((frontier & not_right) << 1)
                | ((frontier & not_left) >> 1)
                | (frontier << C)
                | (frontier >> C)
            ) & free & ~visited_b
            dist_b += 1
            if nxt & visited_f:
                return dist_f + dist_b
            visited_b |= nxt
            frontier_b = nxt
    return -1


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or \
        os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or \
        os.environ.get("OUTPUT_DIR", "/output")
    path = glob(in_dir + "/*.in")[0]
    with open(path, "rb") as fh:
        lines = fh.read().splitlines()

    idx = 0
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    t = int(lines[idx])
    idx += 1
    out = []
    for _ in range(t):
        while idx < len(lines) and not lines[idx].strip():
            idx += 1
        r_str, c_str = lines[idx].split()
        R, C = int(r_str), int(c_str)
        idx += 1
        rows = []
        for _ in range(R):
            row = lines[idx].strip()
            idx += 1
            if len(row) < C:  # defensive: pad short rows with walls
                row = row + b"#" * (C - len(row))
            rows.append(row[:C])
        out.append(str(solve_maze(rows, R, C)))

    os.makedirs(out_dir, exist_ok=True)
    name = os.path.basename(path)[:-3] + ".out"
    with open(os.path.join(out_dir, name), "w") as fh:
        fh.write("\n".join(out))


if __name__ == "__main__":
    main()
