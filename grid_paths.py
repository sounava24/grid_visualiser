"""
Grid path counting + machine-limit analysis. Everything is a parameter.

Grid: n x n nodes, start = top-left (1,1), end = bottom-right (n,n).

MODEL "jump" (as drawn in the sketch)
  - right  : (r,c) -> (r,c+1)                     one way
  - diag   : (r,c) -> (r',c+1) for ANY r' > r      one way (direct edge)
  - vertical: any two nodes in the same column     two way
  - no node visited twice; direct-edge priority (if two nodes on the path
    have a direct edge, the path must use it, no detour)
MODEL "monotone" (simple version)
  - right, down, down-right only (central Delannoy number)

Each move = 1 computation (one multiplication of edge weights).
"""

# ----------------------------------------------------------------- PARAMETERS
PARAMS = dict(
    n=150,                 # grid is n x n
    model="jump",          # "jump" or "monotone"
    cores=1,
    ops_per_sec=1e9,       # computations per second per core
    ram_gb=8,
    disk_tb=2,
    bytes_per_item=8,      # memory per stored number (float64)
    years=1.0,             # how long you are willing to wait
)
GB, TB, YEAR = 1e9, 1e12, 365.25 * 24 * 3600


# ------------------------------------------------------------------- COUNTING
def count_jump(n):
    """Return (paths, total_moves_over_all_paths) for model 'jump'.

    Column structure (derived from the direct-edge rule): a column holds one
    node, or two nodes joined by one upward jump. Entry row u, exit row v.
    Right/diag step from exit v lands on w >= v. Allowed: next column is a
    single node at w, or an upward jump w -> x with x < v; if the current
    column was an upward jump (u > v) we also need w < u.
    DP cost O(n^3) time, O(n^2) memory.
    """
    if n == 1:
        return 1, 0
    C = [[0] * n for _ in range(n)]
    M = [[0] * n for _ in range(n)]
    C[0][0] = 1
    for _ in range(1, n):
        GC = [[0] * n for _ in range(n)]
        GM = [[0] * n for _ in range(n)]
        sc = [[0] * (n + 1) for _ in range(n)]
        sm = [[0] * (n + 1) for _ in range(n)]
        for v in range(n):
            for u in range(n - 1, -1, -1):
                sc[v][u] = sc[v][u + 1] + (C[u][v] if u > v else 0)
                sm[v][u] = sm[v][u + 1] + (M[u][v] if u > v else 0)
        for w in range(n):
            hc = [C[v][v] + sc[v][w + 1] for v in range(w + 1)]
            hm = [M[v][v] + sm[v][w + 1] for v in range(w + 1)]
            c = sum(hc)
            GC[w][w], GM[w][w] = c, sum(hm) + c          # single node: +1 move
            c = m = 0
            for x in range(w - 1, -1, -1):               # upward jump: +2 moves
                c += hc[x + 1]
                m += hm[x + 1] + 2 * hc[x + 1]
                GC[w][x], GM[w][x] = c, m
        C, M = GC, GM
    return C[n - 1][n - 1], M[n - 1][n - 1]


def count_monotone(n):
    """Return (paths, total_moves) for right/down/down-right moves. O(n^2)."""
    C = [[0] * n for _ in range(n)]
    L = [[0] * n for _ in range(n)]
    C[0][0] = 1
    for i in range(n):
        for j in range(n):
            if i == j == 0:
                continue
            for a, b in ((i - 1, j), (i, j - 1), (i - 1, j - 1)):
                if a >= 0 and b >= 0:
                    C[i][j] += C[a][b]
                    L[i][j] += L[a][b] + C[a][b]
    return C[-1][-1], L[-1][-1]


def count(n, model):
    return count_jump(n) if model == "jump" else count_monotone(n)


def min_computations(n):
    return n - 1          # every move advances at most one column


def max_depth(n, model):
    """Longest simple path in moves (= DFS stack depth)."""
    return 2 * n - 2


# ------------------------------------------------------------------- ANALYSIS
def sci(x):
    """Scientific notation that also works for huge Python ints."""
    x = int(x)
    if x < 10 ** 6:
        return f"{x:,}"
    e = len(str(x)) - 1
    return f"{x / 10 ** e:.2f}e{e}"


def analyse(p):
    n, model = p["n"], p["model"]
    paths, moves = count(n, model)
    speed = p["cores"] * p["ops_per_sec"]
    ram, disk = int(p["ram_gb"] * GB), int(p["disk_tb"] * TB)
    b = p["bytes_per_item"]
    budget_ops = int(speed * p["years"] * YEAR)

    print(f"n={n}  model={model}  cores={p['cores']}  RAM={p['ram_gb']}GB  "
          f"disk={p['disk_tb']}TB  speed={speed:.1e} ops/s")
    print(f"paths                 : {sci(paths)}  ({len(str(paths))} digits)")
    print(f"total computations    : {sci(moves)}  (avg {moves / paths:.1f} per path)")
    print(f"min computations      : {min_computations(n)}")
    secs = moves // int(speed)
    print(f"brute-force time      : {sci(secs)} s = {sci(secs // int(YEAR))} years "
          f"(budget {p['years']} yr -> {'OK' if moves <= budget_ops else 'IMPOSSIBLE'})")

    dfs_mem = max_depth(n, model) * b
    print(f"DFS memory (stack)    : {dfs_mem:,} bytes -> never the problem")
    print(f"store 1 value/path    : {sci(paths * b)} B -> "
          f"RAM {'OK' if paths * b <= ram else 'SPILLS'}, "
          f"disk {'OK' if paths * b <= disk else 'FULL / CRASH'}")
    print(f"store every step      : {sci(moves * b)} B -> "
          f"RAM {'OK' if moves * b <= ram else 'SPILLS'}, "
          f"disk {'OK' if moves * b <= disk else 'FULL / CRASH'}")

    # DP cost for this n: ~4*n^3 big-number adds, ~4*n^2 big numbers
    bits_per_n = 10.0 if model == "jump" else 2.5
    dp_ops = 4 * n ** 3 if model == "jump" else 3 * n ** 2
    dp_mem = (4 * n ** 2 if model == "jump" else 2 * n ** 2) * (bits_per_n * n / 8 + 32)
    print(f"DP time / memory      : ~{dp_ops:.2e} ops ({dp_ops / speed:.2e} s), "
          f"~{dp_mem / 1e6:.1f} MB  -> "
          f"{'OK' if dp_mem <= ram and dp_ops <= budget_ops else 'TOO BIG'}")


def max_n(p):
    """Largest n that fits each limit (scans n upward)."""
    model, b = p["model"], p["bytes_per_item"]
    speed = p["cores"] * p["ops_per_sec"]
    ram, disk = p["ram_gb"] * GB, p["disk_tb"] * TB
    budget = speed * p["years"] * YEAR
    best = dict(time=0, ram_paths=0, disk_paths=0, ram_steps=0, disk_steps=0)
    for n in range(1, 61):
        paths, moves = count(n, model)
        if moves <= budget:
            best["time"] = n
        if paths * b <= ram:
            best["ram_paths"] = n
        if paths * b <= disk:
            best["disk_paths"] = n
        if moves * b <= ram:
            best["ram_steps"] = n
        if moves * b <= disk:
            best["disk_steps"] = n
    # DP limit by memory: 4*n^2 numbers of ~10*n bits each (rough estimate)
    dp_n = 1
    while 4 * (dp_n + 1) ** 2 * (10.0 * (dp_n + 1) / 8 + 32) <= ram:
        dp_n += 1
    best["dp_ram"] = dp_n
    return best


if __name__ == "__main__":
    analyse(PARAMS)
    print("\nLargest n that brute force can handle on this machine:")
    for k, v in max_n(PARAMS).items():
        print(f"  {k:12s}: n = {v}")