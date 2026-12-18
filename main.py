"""Fastest maze shortest-path solver (Python 3.13, standard library only).

Reads mazes from /input/<id>.in, writes one answer line per maze to
/output/<id>.out: the number of moves in a shortest 4-directional path
from S to E, or -1 when E cannot be reached.

No single search wins every maze shape, so the solver picks per maze from
cheap statistics (wall fraction, average open-cell degree from big-int
bit counts):

- A* with Dial buckets, LIFO deep tie-breaking and neighbours pushed
  away-from-E first (toward-E popped first) expands little more than a
  corridor around an optimal path on open / low-wall mazes.  It is capped
  by expansions because it explores a whole component on symmetric
  no-path barriers and tree mazes.
- Big-int bitset dilation (one bit per cell, newline as pad bit) is the
  fallback for barrier mazes, level-capped because its cost grows with
  path length times grid size.
- Bidirectional BFS over two byte grids (meet check only on claim, so a
  neighbour test costs one comparison) wins asymmetric no-path and
  looped mazes; unidirectional BFS wins tree/corridor mazes.
- A short probe BFS from E resolves a shut-in exit before any of them.
"""
import os

_t = bytearray(b"0" * 256)
for _ch in b".SE":
    _t[_ch] = 49
BIT_T = bytes(_t)          # '#'/'\n' -> '0', open -> '1' for int(bitstring, 2)
_g = bytearray(range(256))
_g[10] = 35                # '\n' -> '#' pad byte at each row end
_g[83] = 46                # 'S' -> '.'
_g[69] = 46                # 'E' -> '.'
GRID_T = bytes(_g)
_tbl = bytearray(b"#" * 256)
_tbl[49] = 46              # '1' -> '.', everything else '#'
BITS_TO_GRID = bytes(_tbl)


def uni(chunk, stride, s, e):
    """Level-by-level BFS from S over a padded byte grid."""
    pad = b"#" * stride
    g = bytearray(pad + chunk.translate(GRID_T) + pad)
    start = s + stride
    target = e + stride
    g[start] = 35
    frontier = [start]
    dist = 0
    st = stride
    while frontier:
        dist += 1
        nxt = []
        ap = nxt.append
        for cell in frontier:
            n = cell + 1
            if g[n] != 35:
                g[n] = 35
                ap(n)
            n = cell - 1
            if g[n] != 35:
                g[n] = 35
                ap(n)
            n = cell + st
            if g[n] != 35:
                g[n] = 35
                ap(n)
            n = cell - st
            if g[n] != 35:
                g[n] = 35
                ap(n)
        if g[target] == 35:
            return dist
        frontier = nxt
    return -1


def bi(chunk, stride, s, e):
    """Bidirectional BFS, smaller frontier first.

    Grid A marks its visited cells '#' (like walls); grid B marks its
    visited cells 'B'.  A claims any non-'#' cell and meets B exactly
    when the claimed cell is 'B' in grid B; B claims any '.' cell and
    meets A exactly when the claimed cell is '#' in grid A (it cannot
    be a wall, being '.' in grid B).  The first meeting at frontier
    depths da, db gives the optimum da + db + 1.
    """
    pad = b"#" * stride
    ga = bytearray(pad + chunk.translate(GRID_T) + pad)
    gb = bytearray(pad + chunk.translate(GRID_T) + pad)
    start = s + stride
    target = e + stride
    ga[start] = 35
    gb[target] = 66
    fa = [start]
    fb = [target]
    da = 0
    db = 0
    st = stride
    while fa and fb:
        if len(fa) <= len(fb):
            nxt = []
            ap = nxt.append
            for cell in fa:
                n = cell + 1
                if ga[n] != 35:
                    ga[n] = 35
                    if gb[n] == 66:
                        return da + db + 1
                    ap(n)
                n = cell - 1
                if ga[n] != 35:
                    ga[n] = 35
                    if gb[n] == 66:
                        return da + db + 1
                    ap(n)
                n = cell + st
                if ga[n] != 35:
                    ga[n] = 35
                    if gb[n] == 66:
                        return da + db + 1
                    ap(n)
                n = cell - st
                if ga[n] != 35:
                    ga[n] = 35
                    if gb[n] == 66:
                        return da + db + 1
                    ap(n)
            fa = nxt
            da += 1
        else:
            nxt = []
            ap = nxt.append
            for cell in fb:
                n = cell + 1
                if gb[n] == 46:
                    gb[n] = 66
                    if ga[n] == 35:
                        return da + db + 1
                    ap(n)
                n = cell - 1
                if gb[n] == 46:
                    gb[n] = 66
                    if ga[n] == 35:
                        return da + db + 1
                    ap(n)
                n = cell + st
                if gb[n] == 46:
                    gb[n] = 66
                    if ga[n] == 35:
                        return da + db + 1
                    ap(n)
                n = cell - st
                if gb[n] == 46:
                    gb[n] = 66
                    if ga[n] == 35:
                        return da + db + 1
                    ap(n)
            fb = nxt
            db += 1
    return -1


def probe_e(chunk, stride, s, e, budget=768):
    """BFS from E with a cell budget: resolves a shut-in exit (or a short
    path) before a full search; returns None when the budget runs out."""
    pad = b"#" * stride
    g = bytearray(pad + chunk.translate(GRID_T) + pad)
    start = s + stride
    target = e + stride
    g[target] = 35
    frontier = [target]
    dist = 0
    st = stride
    spent = 0
    while frontier:
        spent += len(frontier)
        if spent > budget:
            return None
        dist += 1
        nxt = []
        ap = nxt.append
        for cell in frontier:
            n = cell + 1
            if g[n] != 35:
                g[n] = 35
                ap(n)
            n = cell - 1
            if g[n] != 35:
                g[n] = 35
                ap(n)
            n = cell + st
            if g[n] != 35:
                g[n] = 35
                ap(n)
            n = cell - st
            if g[n] != 35:
                g[n] = 35
                ap(n)
        if g[start] == 35:
            return dist
        frontier = nxt
    return -1


def astar(chunk, stride, s, e, cap):
    """A* (Manhattan heuristic) with Dial buckets keyed by f = g + h.

    Within a bucket the stack pops the deepest cell first, and neighbours
    are pushed away-from-E first so the toward-E neighbour (toward-x
    before toward-y) is popped first: the search dives along an optimal
    corridor instead of widening a ball.  Returns None past the
    expansion cap so the caller can fall back.
    """
    pad = b"#" * stride
    g = bytearray(pad + chunk.translate(GRID_T) + pad)
    sy, sx = divmod(s, stride)
    ey, ex = divmod(e, stride)
    start = s + stride
    target = e + stride
    dist = [-1] * len(g)
    dist[start] = 0
    h0 = abs(sx - ex) + abs(sy - ey)
    buckets = {h0: [(start, sx, sy, 0)]}
    bget = buckets.get
    f = h0
    expansions = 0
    dx = 1 if ex >= sx else -1
    sdy = 1 if ey >= sy else -1
    dy = stride * sdy
    neigh = [(-dy, 0, -sdy), (-dx, -dx, 0), (dy, 0, sdy), (dx, dx, 0)]
    while buckets:
        bucket = bget(f)
        if not bucket:
            if bucket is not None:
                del buckets[f]
            f += 1
            continue
        cell, x, y, gc = bucket.pop()
        if dist[cell] != gc:
            continue
        expansions += 1
        if expansions > cap:
            return None
        if cell == target:
            return gc
        ng = gc + 1
        for off, ddx, ddy in neigh:
            n = cell + off
            if g[n] != 35 and (dist[n] < 0 or ng < dist[n]):
                dist[n] = ng
                nx = x + ddx
                ny = y + ddy
                nf = ng + abs(nx - ex) + abs(ny - ey)
                b = bget(nf)
                if b is None:
                    buckets[nf] = [(n, nx, ny, ng)]
                else:
                    b.append((n, nx, ny, ng))
    return -1


def bitset_bi(chunk, stride, s, e, open_bits, level_cap):
    """Big-int bitset dilation BFS, switching to bidirectional cell BFS
    past the level cap.  One bit per byte of the chunk (the newline pad
    bit is always 0, so left/right shifts cannot wrap rows)."""
    total = len(chunk) + 1
    f = 1 << (total - 1 - s)
    tbit = 1 << (total - 1 - e)
    rem = open_bits ^ f
    dist = 0
    while f:
        dist += 1
        cand = ((f >> 1) | (f << 1) | (f >> stride) | (f << stride)) & rem
        if cand & tbit:
            return dist
        rem ^= cand
        f = cand
        if dist >= level_cap:
            break
    else:
        return -1
    # Continue from the bitset frontier with bidirectional cell BFS:
    # grid A is the unvisited-open mask, grid B is the original maze.
    bits = format(rem, "0%db" % total).encode()
    pad = b"#" * stride
    ga = bytearray(pad + bits.translate(BITS_TO_GRID) + pad)
    gb = bytearray(pad + chunk.translate(GRID_T) + pad)
    target = e + stride
    gb[target] = 66
    fa = []
    while f:
        lsb = f & -f
        fa.append(total - lsb.bit_length() + stride)
        f ^= lsb
    fb = [target]
    da = dist
    db = 0
    st = stride
    while fa and fb:
        if len(fa) <= len(fb):
            nxt = []
            ap = nxt.append
            for cell in fa:
                n = cell + 1
                if ga[n] != 35:
                    ga[n] = 35
                    if gb[n] == 66:
                        return da + db + 1
                    ap(n)
                n = cell - 1
                if ga[n] != 35:
                    ga[n] = 35
                    if gb[n] == 66:
                        return da + db + 1
                    ap(n)
                n = cell + st
                if ga[n] != 35:
                    ga[n] = 35
                    if gb[n] == 66:
                        return da + db + 1
                    ap(n)
                n = cell - st
                if ga[n] != 35:
                    ga[n] = 35
                    if gb[n] == 66:
                        return da + db + 1
                    ap(n)
            fa = nxt
            da += 1
        else:
            nxt = []
            ap = nxt.append
            for cell in fb:
                n = cell + 1
                if gb[n] == 46:
                    gb[n] = 66
                    if ga[n] == 35:
                        return da + db + 1
                    ap(n)
                n = cell - 1
                if gb[n] == 46:
                    gb[n] = 66
                    if ga[n] == 35:
                        return da + db + 1
                    ap(n)
                n = cell + st
                if gb[n] == 46:
                    gb[n] = 66
                    if ga[n] == 35:
                        return da + db + 1
                    ap(n)
                n = cell - st
                if gb[n] == 46:
                    gb[n] = 66
                    if ga[n] == 35:
                        return da + db + 1
                    ap(n)
            fb = nxt
            db += 1
    return -1


def solve(chunk):
    """Shortest S->E path length in one maze chunk, or -1."""
    C = chunk.find(b"\n")
    if C < 0:
        C = len(chunk)
    stride = C + 1
    s = chunk.find(b"S")
    e = chunk.find(b"E")
    sy, sx = divmod(s, stride)
    ey, ex = divmod(e, stride)
    m = abs(sx - ex) + abs(sy - ey)
    if m == 1:
        return 1
    R = chunk.count(b"\n") + 1
    if R == 1 or C == 1:
        lo, hi = (s, e) if s < e else (e, s)
        return -1 if b"#" in chunk[lo:hi] else m
    N = R * C
    if N < 8000:
        return bi(chunk, stride, s, e)
    walls = chunk.count(b"#")
    if walls == 0:
        return m
    wf = walls / N
    if wf >= 0.52:
        r = probe_e(chunk, stride, s, e)
        if r is not None:
            return r
        return uni(chunk, stride, s, e)
    if wf >= 0.30:
        return bi(chunk, stride, s, e)
    # Average open-cell degree from bit counts: ~2.0 is a tree/corridor
    # maze, ~4.0 an open grid; it routes between uni/bi/A* above.
    open_mask = int(chunk.translate(BIT_T) + b"0", 2)
    open_cells = open_mask.bit_count()
    edges = (open_mask & (open_mask >> 1)).bit_count() + \
        (open_mask & (open_mask >> stride)).bit_count()
    deg = 2 * edges / open_cells
    if deg < 2.02:
        r = probe_e(chunk, stride, s, e)
        if r is not None:
            return r
        return uni(chunk, stride, s, e)
    if deg < 2.45:
        return bi(chunk, stride, s, e)
    r = probe_e(chunk, stride, s, e)
    if r is not None:
        return r
    if wf < 0.02:
        cap = max(3072, 8 * m)
    else:
        cap = min(49152, max(8192, open_cells // 8))
    r = astar(chunk, stride, s, e, cap)
    if r is not None:
        return r
    return bitset_bi(chunk, stride, s, e, open_mask, max(1500, 4 * m))


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as fh:
        data = fh.read()
    answers = [str(solve(chunk)) for chunk in data.rstrip(b"\n").split(b"\n\n")]
    with open("/output/" + name.rsplit(".", 1)[0] + ".out", "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
