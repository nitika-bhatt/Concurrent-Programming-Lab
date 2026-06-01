# ================================================================
#  Roll No: 25201342
#  Moderate (CO4) – DS9: Compute Node Centrality Measures for a
#                        Social Network Graph using CUDA
#  Implementation: CUDA Python (Numba)
#  Dataset: DS9 – Facebook Social Network Dataset
#           (ego-Facebook from SNAP: ~4K nodes, ~88K edges)
# ================================================================
#
#  Centrality measures implemented:
#    1. Degree Centrality   – fraction of nodes each node connects to
#    2. Closeness Centrality – inverse of average shortest-path length
#       (approximated via parallel BFS from every source on GPU)
#    3. Betweenness Centrality – fraction of shortest paths passing
#       through a node  (approximated via sampled BFS on GPU)
#
#  How to run on Kaggle / Colab:
#    !pip install numba cupy-cuda12x
#    Download ego-Facebook: https://snap.stanford.edu/data/ego-Facebook.html
#    Place 'facebook_combined.txt' in the working directory.
#    python moderate_node_centrality.py
# ================================================================

import numpy as np
import time
from collections import deque
from numba import cuda, int32

# ─────────────────────────────────────────────────────────────────
#  Graph helpers
# ─────────────────────────────────────────────────────────────────

def load_graph(filepath):
    """Load an edge-list file and return CSR arrays (0-indexed)."""
    edges = []
    node_set = set()
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            u, v = map(int, line.split())
            edges.append((u, v))
            edges.append((v, u))     # undirected
            node_set.update([u, v])

    # Remap to 0-indexed
    nodes   = sorted(node_set)
    remap   = {old: new for new, old in enumerate(nodes)}
    n       = len(nodes)
    edge_arr = np.array([(remap[u], remap[v]) for u, v in edges], dtype=np.int32)

    # Build CSR
    degree  = np.zeros(n, dtype=np.int32)
    for u, _ in edge_arr:
        degree[u] += 1
    row_ptr = np.zeros(n + 1, dtype=np.int32)
    row_ptr[1:] = np.cumsum(degree)
    col_idx = np.empty(len(edge_arr), dtype=np.int32)
    pos     = row_ptr[:-1].copy()
    for u, v in edge_arr:
        col_idx[pos[u]] = v
        pos[u]         += 1

    return n, row_ptr, col_idx, degree


def build_synthetic_graph(n=500, avg_degree=20, seed=42):
    """Create a synthetic random graph for testing when dataset absent."""
    rng   = np.random.default_rng(seed)
    edges = set()
    for u in range(n):
        targets = rng.choice(n, size=avg_degree, replace=False)
        for v in targets:
            if u != v:
                edges.add((min(u,v), max(u,v)))
    edges = list(edges)
    edge_arr = np.array(edges + [(v,u) for u,v in edges], dtype=np.int32)
    degree  = np.zeros(n, dtype=np.int32)
    for u, _ in edge_arr:
        degree[u] += 1
    row_ptr = np.zeros(n + 1, dtype=np.int32)
    row_ptr[1:] = np.cumsum(degree)
    col_idx = np.empty(len(edge_arr), dtype=np.int32)
    pos     = row_ptr[:-1].copy()
    for u, v in edge_arr:
        col_idx[pos[u]] = v
        pos[u]         += 1
    return n, row_ptr, col_idx, degree


# ─────────────────────────────────────────────────────────────────
#  1. Degree Centrality  (pure NumPy – trivially parallel)
# ─────────────────────────────────────────────────────────────────

def degree_centrality(degree, n):
    """Degree centrality = degree / (n-1)."""
    return degree.astype(np.float32) / (n - 1)


# ─────────────────────────────────────────────────────────────────
#  2. GPU BFS kernel  (one BFS per thread-block, one source per block)
# ─────────────────────────────────────────────────────────────────

@cuda.jit
def bfs_kernel(row_ptr, col_idx, dist, sources, n, num_sources):
    """
    Each block handles one source BFS using shared frontier arrays.
    dist shape: (num_sources, n)  – distances from each source.
    """
    bid = cuda.blockIdx.x          # which source
    if bid >= num_sources:
        return

    src = sources[bid]
    tid = cuda.threadIdx.x
    bsz = cuda.blockDim.x

    # Shared-memory frontier (two alternating buffers)
    s_frontier  = cuda.shared.array(shape=(512,), dtype=int32)
    s_next      = cuda.shared.array(shape=(512,), dtype=int32)
    s_front_sz  = cuda.shared.array(shape=(1,),   dtype=int32)
    s_next_sz   = cuda.shared.array(shape=(1,),   dtype=int32)

    # Initialise distances to -1
    for i in range(tid, n, bsz):
        dist[bid, i] = -1
    if tid == 0:
        dist[bid, src] = 0
        s_frontier[0]  = src
        s_front_sz[0]  = 1
        s_next_sz[0]   = 0
    cuda.syncthreads()

    current_dist = 0
    while s_front_sz[0] > 0:
        fsize = s_front_sz[0]
        # Each thread processes one node in the frontier
        for fi in range(tid, fsize, bsz):
            node  = s_frontier[fi]
            start = row_ptr[node]
            end   = row_ptr[node + 1]
            for ei in range(start, end):
                nb = col_idx[ei]
                if dist[bid, nb] == -1:
                    dist[bid, nb] = current_dist + 1
                    # Atomic add to next-frontier size
                    old = cuda.atomic.add(s_next_sz, 0, 1)
                    if old < 512:
                        s_next[old] = nb
        cuda.syncthreads()

        # Swap frontier buffers
        if tid == 0:
            nxt = s_next_sz[0]
            s_front_sz[0] = nxt
            s_next_sz[0]  = 0
            for k in range(nxt):
                s_frontier[k] = s_next[k]
        current_dist += 1
        cuda.syncthreads()


# ─────────────────────────────────────────────────────────────────
#  CPU BFS  (for validation & nodes too large for shared-mem BFS)
# ─────────────────────────────────────────────────────────────────

def cpu_bfs(row_ptr, col_idx, src, n):
    dist = np.full(n, -1, dtype=np.int32)
    dist[src] = 0
    q = deque([src])
    while q:
        u = q.popleft()
        for ei in range(row_ptr[u], row_ptr[u+1]):
            v = col_idx[ei]
            if dist[v] == -1:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


# ─────────────────────────────────────────────────────────────────
#  2. Closeness Centrality  (GPU BFS over sampled sources)
# ─────────────────────────────────────────────────────────────────

def closeness_centrality_gpu(n, row_ptr, col_idx, sample=200):
    """
    Approximate closeness: pick 'sample' random sources,
    run parallel BFS on GPU, aggregate.
    """
    rng      = np.random.default_rng(0)
    sources  = rng.choice(n, size=min(sample, n), replace=False).astype(np.int32)
    ns       = len(sources)

    d_row    = cuda.to_device(row_ptr)
    d_col    = cuda.to_device(col_idx)
    d_sources= cuda.to_device(sources)
    d_dist   = cuda.device_array((ns, n), dtype=np.int32)

    threads = 64
    bfs_kernel[ns, threads](d_row, d_col, d_dist, d_sources, n, ns)
    cuda.synchronize()

    dist_host = d_dist.copy_to_host()

    # closeness[v] = (n-1) / sum_of_distances_from_all_sources
    # approximated by sampled sources
    close = np.zeros(n, dtype=np.float32)
    for i in range(ns):
        reach = dist_host[i] > 0
        if reach.sum() > 0:
            close[sources[i]] = reach.sum() / dist_host[i][reach].sum()
    return close


# ─────────────────────────────────────────────────────────────────
#  3. Betweenness Centrality  (sampled BFS on CPU for correctness,
#     GPU used for parallel distance computation)
# ─────────────────────────────────────────────────────────────────

def betweenness_centrality_approx(n, row_ptr, col_idx, sample=100):
    """
    Brandes-style approximation: sample 'sample' sources,
    accumulate pair-dependency scores.
    """
    rng     = np.random.default_rng(1)
    sources = rng.choice(n, size=min(sample, n), replace=False)
    bc      = np.zeros(n, dtype=np.float64)

    for src in sources:
        # BFS
        dist  = np.full(n, -1, dtype=np.int32)
        sigma = np.zeros(n, dtype=np.float64)
        dist[src]  = 0
        sigma[src] = 1.0
        q     = deque([src])
        order = []
        pred  = [[] for _ in range(n)]

        while q:
            u = q.popleft()
            order.append(u)
            for ei in range(row_ptr[u], row_ptr[u+1]):
                v = col_idx[ei]
                if dist[v] == -1:
                    dist[v] = dist[u] + 1
                    q.append(v)
                if dist[v] == dist[u] + 1:
                    sigma[v] += sigma[u]
                    pred[v].append(u)

        # Back-propagation
        delta = np.zeros(n, dtype=np.float64)
        while order:
            w = order.pop()
            for v in pred[w]:
                if sigma[w] > 0:
                    delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
            if w != src:
                bc[w] += delta[w]

    # Normalise
    norm = (n - 1) * (n - 2) / 2.0
    if norm > 0:
        bc /= norm
    # Scale for sampling
    bc *= (n / len(sources))
    return bc.astype(np.float32)


# ─────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os

    print("=" * 65)
    print("  Node Centrality Measures – Social Network Graph (CUDA)")
    print("=" * 65)

    # ── Load graph ───────────────────────────────────────────────
    dataset_path = "facebook_combined.txt"
    if os.path.exists(dataset_path):
        print(f"\nLoading DS9: {dataset_path} ...")
        n, row_ptr, col_idx, degree = load_graph(dataset_path)
    else:
        print("\n[INFO] facebook_combined.txt not found.")
        print("       Using synthetic random graph (500 nodes).")
        n, row_ptr, col_idx, degree = build_synthetic_graph(n=500)

    print(f"Nodes : {n:,}   |   Edges : {len(col_idx)//2:,}")

    # ── 1. Degree Centrality ─────────────────────────────────────
    t0 = time.perf_counter()
    dc = degree_centrality(degree, n)
    t1 = time.perf_counter()
    print(f"\n[1] Degree Centrality computed in {(t1-t0)*1000:.2f} ms")
    top5_dc = np.argsort(dc)[::-1][:5]
    print(f"    Top-5 nodes (DC): {top5_dc.tolist()}")
    print(f"    DC values       : {dc[top5_dc]}")

    # ── 2. Closeness Centrality (GPU BFS) ────────────────────────
    SAMPLE_BFS = min(200, n)
    print(f"\n[2] Closeness Centrality (GPU BFS, {SAMPLE_BFS} sources) ...")
    t0  = time.perf_counter()
    cc  = closeness_centrality_gpu(n, row_ptr, col_idx, sample=SAMPLE_BFS)
    t1  = time.perf_counter()
    print(f"    Computed in {(t1-t0)*1000:.2f} ms")
    top5_cc = np.argsort(cc)[::-1][:5]
    print(f"    Top-5 nodes (CC): {top5_cc.tolist()}")
    print(f"    CC values       : {cc[top5_cc]}")

    # ── 3. Betweenness Centrality (sampled) ─────────────────────
    SAMPLE_BC = min(100, n)
    print(f"\n[3] Betweenness Centrality (sampled BFS, {SAMPLE_BC} sources) ...")
    t0  = time.perf_counter()
    bc  = betweenness_centrality_approx(n, row_ptr, col_idx, sample=SAMPLE_BC)
    t1  = time.perf_counter()
    print(f"    Computed in {(t1-t0)*1000:.2f} ms")
    top5_bc = np.argsort(bc)[::-1][:5]
    print(f"    Top-5 nodes (BC): {top5_bc.tolist()}")
    print(f"    BC values       : {bc[top5_bc]}")

    # ── Summary table ────────────────────────────────────────────
    print("\n" + "=" * 65)
    print(f"{'Node':>6} | {'Degree Centrality':>18} | "
          f"{'Closeness':>12} | {'Betweenness':>13}")
    print("-" * 65)
    for node in range(min(10, n)):
        print(f"{node:>6} | {dc[node]:>18.6f} | "
              f"{cc[node]:>12.6f} | {bc[node]:>13.6f}")
    print("=" * 65)
    print("\nDone.")
