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

Corridor mazes (snake/perfect) have frontier width 1-2 but
thousands of layers, so bitset cost per layer is wasted there:
once the search is deep, both frontiers are narrow, and the maze
is large, the visited masks are converted to a per-cell bytearray
and a plain bidirectional BFS finishes the job.  Wide-frontier
mazes never trigger the switch.  Standard library only.
"""

import os

# '#' and '\n' -> '0', everything else -> '1'.
_TABLE = bytes(48 if i in (35, 10) else 49 for i in range(256))
# '#' and '\n' -> 3 (wall), everything else -> 0.
_WALL_TABLE = bytes(3 if i in (35, 10) else 0 for i in range(256))
# Expand one mask byte into 8 visited-marker bytes (bit k -> byte k).
_EXPAND = [bytes(((b >> k) & 1) for k in range(8)) for b in range(256)]
_TO_BACKWARD = bytes.maketrans(b"\x01", b"\x02")


def _cell_bfs(vis, front_f, front_b, dist_f, dist_b, W):
    """Bidirectional BFS on a bytearray: 0 unseen, 1 forward,
    2 backward, 3 wall.  Positions are padded by W on both ends."""
    while front_f and front_b:
        if len(front_f) <= len(front_b):
            dist_f += 1
            new = []
            append = new.append
            for i in front_f:
                j = i - 1
                mark = vis[j]
                if mark == 2:
                    return dist_f + dist_b
                if mark == 0:
                    vis[j] = 1
                    append(j)
                j = i + 1
                mark = vis[j]
                if mark == 2:
                    return dist_f + dist_b
                if mark == 0:
                    vis[j] = 1
                    append(j)
                j = i - W
                mark = vis[j]
                if mark == 2:
                    return dist_f + dist_b
                if mark == 0:
                    vis[j] = 1
                    append(j)
                j = i + W
                mark = vis[j]
                if mark == 2:
                    return dist_f + dist_b
                if mark == 0:
                    vis[j] = 1
                    append(j)
            front_f = new
        else:
            dist_b += 1
            new = []
            append = new.append
            for i in front_b:
                j = i - 1
                mark = vis[j]
                if mark == 1:
                    return dist_f + dist_b
                if mark == 0:
                    vis[j] = 2
                    append(j)
                j = i + 1
                mark = vis[j]
                if mark == 1:
                    return dist_f + dist_b
                if mark == 0:
                    vis[j] = 2
                    append(j)
                j = i - W
                mark = vis[j]
                if mark == 1:
                    return dist_f + dist_b
                if mark == 0:
                    vis[j] = 2
                    append(j)
                j = i + W
                mark = vis[j]
                if mark == 1:
                    return dist_f + dist_b
                if mark == 0:
                    vis[j] = 2
                    append(j)
            front_b = new
    return -1


def _switch_to_cells(s, W, visited_f, visited_b,
                     frontier_f, frontier_b, dist_f, dist_b):
    L = len(s)
    nbytes = (L + 7) // 8
    exp_f = b"".join(map(_EXPAND.__getitem__,
                         visited_f.to_bytes(nbytes, "little")))[:L]
    exp_b = b"".join(map(_EXPAND.__getitem__,
                         visited_b.to_bytes(nbytes, "little")))[:L] \
        .translate(_TO_BACKWARD)
    wall = s.translate(_WALL_TABLE)
    # Per-byte sums are at most 3+1+2 < 256, so big-int addition
    # merges the three marker layers with no carries.
    merged = (int.from_bytes(wall, "big")
              + int.from_bytes(exp_f, "big")
              + int.from_bytes(exp_b, "big")).to_bytes(L, "big")
    vis = bytearray(b"\x03" * W + merged + b"\x03" * W)

    front_f = []
    mask = frontier_f
    while mask:
        lsb = mask & -mask
        front_f.append(lsb.bit_length() - 1 + W)
        mask ^= lsb
    front_b = []
    mask = frontier_b
    while mask:
        lsb = mask & -mask
        front_b.append(lsb.bit_length() - 1 + W)
        mask ^= lsb

    return _cell_bfs(vis, front_f, front_b, dist_f, dist_b, W)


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
        if dist_f + dist_b >= 150 and count_f + count_b <= 8 \
                and len(s) >= 3000:
            return _switch_to_cells(s, W, visited_f, visited_b,
                                    frontier_f, frontier_b,
                                    dist_f, dist_b)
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
