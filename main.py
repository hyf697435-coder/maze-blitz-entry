#!/usr/bin/env python3
"""64-Maze Blitz: shortest path in grid mazes.

File IO: reads the unique *.in file in MAKEFUN_INPUT_DIR (fallback
INPUT_DIR, then /input), writes <name>.out in MAKEFUN_OUTPUT_DIR
(fallback OUTPUT_DIR, then /output).

Each maze becomes one big-integer bitmask: rows joined with "\n"
(plus a trailing newline) give a string s of width W = C + 1 per
row, and bit r*W+c of `free` is cell (r, c).  The newline column
is a zero padding bit that naturally prevents left/right wrap, so
no column edge masks are needed.  Bidirectional BFS expands whole
frontier layers with a few big-int shifts, always expanding the
smaller frontier (sizes cached, counted once per new layer).
Available-cell sets are maintained by xor, never by ~mask.
Standard library only.
"""

import os

# '#' and '\n' -> '0', everything else -> '1'.
_TABLE = bytes(48 if i in (35, 10) else 49 for i in range(256))


def solve_maze(rows, C, _bit_count=int.bit_count):
    s = b"\n".join(rows) + b"\n"
    W = C + 1
    free = int(s.translate(_TABLE)[::-1], 2)
    frontier_f = 1 << s.find(b"S")
    frontier_b = 1 << s.find(b"E")
    visited_f = frontier_f
    visited_b = frontier_b
    avail_f = free ^ frontier_f
    avail_b = free ^ frontier_b
    count_f = 1
    count_b = 1
    dist_f = 0
    dist_b = 0

    while True:
        if count_f <= count_b:
            f = frontier_f
            nxt = ((f << 1) | (f >> 1) | (f << W) | (f >> W)) & avail_f
            dist_f += 1
            if nxt & visited_b:
                return dist_f + dist_b
            if not nxt:
                return -1
            visited_f |= nxt
            avail_f ^= nxt
            frontier_f = nxt
            count_f = _bit_count(nxt)
        else:
            f = frontier_b
            nxt = ((f << 1) | (f >> 1) | (f << W) | (f >> W)) & avail_b
            dist_b += 1
            if nxt & visited_f:
                return dist_f + dist_b
            if not nxt:
                return -1
            visited_b |= nxt
            avail_b ^= nxt
            frontier_b = nxt
            count_b = _bit_count(nxt)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or \
        os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or \
        os.environ.get("OUTPUT_DIR", "/output")
    name = next(f for f in os.listdir(in_dir) if f.endswith(".in"))
    with open(os.path.join(in_dir, name), "rb") as fh:
        tokens = fh.read().split()

    idx = 1
    out = []
    for _ in range(int(tokens[0])):
        R = int(tokens[idx])
        C = int(tokens[idx + 1])
        idx += 2
        rows = tokens[idx:idx + R]
        idx += R
        out.append(str(solve_maze(rows, C)))

    try:
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
            fh.write("\n".join(out))
    except FileNotFoundError:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
            fh.write("\n".join(out))


if __name__ == "__main__":
    main()
