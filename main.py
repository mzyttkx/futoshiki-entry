"""Futoshiki Blitz solver.

Reads one batch file from /input/<id>.in (the only .in file there) and
writes the solved grids to /output/<id>.out.  Run by hand with no /input
directory it reads stdin and writes stdout instead, so the public sample
works as `python3 main.py < sample.txt`.

Method: bitmask candidate domains (bit v-1 = value v still possible).
Inequality chains give each cell a static [lo, hi] window from the
longest chain below/above it before search starts.  Propagation then
alternates three cheap rules until fixpoint:

  * an assigned cell removes its value from every row/column peer;
  * a < b trims b to values above min(a) and a to values below max(b),
    which carries bounds through still-empty cells along a chain;
  * hidden singles in each row/column (bit-parallel: values seen in
    exactly one cell of the unit assign that cell).

Search picks the unassigned cell with fewest candidates (MRV) and tries
its values in ascending order, copying the small domain list per node.
Every puzzle has a unique solution, so the first completion is the
answer and no solution counting is needed.
"""

import os
import sys

# Per-N geometry cache: peers[i], units (rows then columns).
_GEOMETRY = {}


def geometry(n):
    got = _GEOMETRY.get(n)
    if got is not None:
        return got
    peers = []
    for r in range(n):
        for c in range(n):
            ps = [r * n + cc for cc in range(n) if cc != c]
            ps += [rr * n + c for rr in range(n) if rr != r]
            peers.append(ps)
    units = [[r * n + c for c in range(n)] for r in range(n)]
    units += [[r * n + c for r in range(n)] for c in range(n)]
    got = (peers, units)
    _GEOMETRY[n] = got
    return got


def chain_windows(n, less, greater):
    """lo[i] = 1 + longest chain of cells that must be below i,
    hi[i] = n - longest chain of cells that must be above i."""
    cells = n * n
    lo = [0] * cells
    hi = [0] * cells

    def longest(i, nxt, memo):
        v = memo[i]
        if v:
            return v
        memo[i] = -1  # cycle guard; a solvable puzzle has none
        best = 0
        for j in nxt[i]:
            d = longest(j, nxt, memo)
            if d >= best:
                best = d + 1
        memo[i] = best
        return best

    below = [0] * cells
    above = [0] * cells
    for i in range(cells):
        lo[i] = 1 + longest(i, greater, below)
        hi[i] = n - longest(i, less, above)
    return lo, hi


def propagate(dom, queue, peers, units, less, greater, full):
    """Drive domains to fixpoint.  `queue` holds cells whose domain just
    shrank.  Returns False on contradiction."""
    in_queue = [False] * len(dom)
    for i in queue:
        in_queue[i] = True
    head = 0
    while True:
        while head < len(queue):
            i = queue[head]
            head += 1
            in_queue[i] = False
            d = dom[i]
            if d == 0:
                return False
            if d & (d - 1) == 0:
                # Assigned: peers lose this value.
                nd = ~d
                for p in peers[i]:
                    old = dom[p]
                    new = old & nd
                    if new != old:
                        if new == 0:
                            return False
                        dom[p] = new
                        if not in_queue[p]:
                            in_queue[p] = True
                            queue.append(p)
            # i < b: b keeps only values above min(i).
            low_bit = (d & -d).bit_length()  # = min value
            keep = full & (full << low_bit)
            for b in less[i]:
                old = dom[b]
                new = old & keep
                if new != old:
                    if new == 0:
                        return False
                    dom[b] = new
                    if not in_queue[b]:
                        in_queue[b] = True
                        queue.append(b)
            # a < i: a keeps only values below max(i).
            keep = (1 << (d.bit_length() - 1)) - 1
            for a in greater[i]:
                old = dom[a]
                new = old & keep
                if new != old:
                    if new == 0:
                        return False
                    dom[a] = new
                    if not in_queue[a]:
                        in_queue[a] = True
                        queue.append(a)
        # Queue drained: look for hidden singles in rows/columns.
        progressed = False
        for unit in units:
            once = 0
            twice = 0
            for i in unit:
                d = dom[i]
                twice |= once & d
                once |= d
            if once != full:
                return False  # some value has no home in this unit
            singles = once & ~twice
            if not singles:
                continue
            for i in unit:
                d = dom[i]
                hit = d & singles
                if hit:
                    if hit & (hit - 1):
                        return False  # two forced values, one cell
                    if d != hit:
                        dom[i] = hit
                        if not in_queue[i]:
                            in_queue[i] = True
                            queue.append(i)
                        progressed = True
        if not progressed:
            return True


def search(dom, peers, units, less, greater, full, degree):
    """MRV backtracking on propagated domains; returns solved domains
    or None."""
    # Pick the unassigned cell with the fewest candidates, breaking
    # ties toward the most inequality-constrained cell (degree), which
    # prunes hardest where chains meet.
    best = -1
    best_d = 0
    best_count = 99
    best_degree = -1
    for i, d in enumerate(dom):
        if d & (d - 1):
            count = d.bit_count()
            if count < best_count or (count == best_count and degree[i] > best_degree):
                best_count = count
                best_degree = degree[i]
                best = i
                best_d = d
    if best < 0:
        return dom
    d = best_d
    while d:
        bit = d & -d
        d ^= bit
        trial = dom[:]
        trial[best] = bit
        if propagate(trial, [best], peers, units, less, greater, full):
            solved = search(trial, peers, units, less, greater, full, degree)
            if solved is not None:
                return solved
    return None


def solve_one(n, grid, constraints):
    peers, units = geometry(n)
    cells = n * n
    less = [[] for _ in range(cells)]     # less[a]: cells b with a < b
    greater = [[] for _ in range(cells)]  # greater[b]: cells a with a < b
    for r1, c1, r2, c2 in constraints:
        a = r1 * n + c1
        b = r2 * n + c2
        less[a].append(b)
        greater[b].append(a)
    lo, hi = chain_windows(n, less, greater)
    full = (1 << n) - 1
    dom = [0] * cells
    for i, v in enumerate(grid):
        if v:
            dom[i] = 1 << (v - 1)
        else:
            # Bits for values lo[i]..hi[i].
            dom[i] = full & (((1 << hi[i]) - 1) ^ ((1 << (lo[i] - 1)) - 1))
    if not propagate(dom, list(range(cells)), peers, units, less, greater, full):
        return None
    degree = [len(less[i]) + len(greater[i]) for i in range(cells)]
    solved = search(dom, peers, units, less, greater, full, degree)
    if solved is None:
        return None
    return [d.bit_length() for d in solved]


def solve_batch(data):
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    pos = 0
    total = nums[pos]
    pos += 1
    out_lines = []
    for _ in range(total):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        grid = nums[pos:pos + n * n]
        pos += n * n
        constraints = []
        for _ in range(k):
            constraints.append(tuple(nums[pos:pos + 4]))
            pos += 4
        solved = solve_one(n, grid, constraints)
        for r in range(n):
            row = solved[r * n:(r + 1) * n]
            out_lines.append(" ".join(map(str, row)))
    return ("\n".join(out_lines) + "\n").encode()


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    names = []
    if os.path.isdir(input_dir):
        names = sorted(name for name in os.listdir(input_dir)
                       if name.endswith(".in"))
    if names:
        os.makedirs(output_dir, exist_ok=True)
        for name in names:
            with open(os.path.join(input_dir, name), "rb") as fh:
                answer = solve_batch(fh.read())
            out_name = name[:-3] + ".out"
            with open(os.path.join(output_dir, out_name), "wb") as fh:
                fh.write(answer)
    elif len(sys.argv) > 1:
        with open(sys.argv[1], "rb") as fh:
            sys.stdout.buffer.write(solve_batch(fh.read()))
    else:
        sys.stdout.buffer.write(solve_batch(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
