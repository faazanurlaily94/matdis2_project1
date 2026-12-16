from collections import deque, defaultdict
import heapq


def kahn_topological_sort(tasks, edges, reverse_priority=False):
    """Menghasilkan urutan topologis menggunakan Algoritma Kahn."""
    adj = defaultdict(list)
    in_degree = {t: 0 for t in tasks}

    for u, v in edges:
        adj[u].append(v)
        in_degree[v] += 1

    # Urutkan simpul awal agar bisa menghasilkan variasi urutan yang deterministik
    initial_nodes = sorted(
        [t for t, deg in in_degree.items() if deg == 0],
        reverse=reverse_priority
    )
    queue = deque(initial_nodes)
    topo_order = []

    while queue:
        u = queue.popleft()
        topo_order.append(u)
        for v in sorted(adj[u], reverse=reverse_priority):
            in_degree[v] -= 1
            if in_degree[v] == 0:
                queue.append(v)

    if len(topo_order) != len(tasks):
        raise ValueError("Siklus terdeteksi! Graf bukan DAG dan tidak dapat dijadwalkan.")

    return topo_order, adj


def analyze_cpm(tasks, edges):
    """Menghitung ES, EF, LS, LF, Slack, dan Jalur Kritis."""
    topo_order, adj = kahn_topological_sort(tasks, edges)
    preds = defaultdict(list)
    for u, v in edges:
        preds[v].append(u)

    # Forward Pass
    es, ef = {}, {}
    for u in topo_order:
        es[u] = max([ef[p] for p in preds[u]], default=0)
        ef[u] = es[u] + tasks[u]

    project_duration = max(ef.values())

    # Backward Pass
    ls, lf, slack = {}, {}, {}
    for u in reversed(topo_order):
        lf[u] = min([ls[v] for v in adj[u]], default=project_duration)
        ls[u] = lf[u] - tasks[u]
        slack[u] = ls[u] - es[u]

    return project_duration, es, ef, ls, lf, slack


def dijkstra_shortest_path(graph, start, end):
    """Mencari lintasan terpendek dengan Algoritma Dijkstra."""
    dist = {node: float('inf') for node in graph}
    prev = {node: None for node in graph}
    dist[start] = 0
    pq = [(0, start)]
    visited = set()

    while pq:
        curr_dist, u = heapq.heappop(pq)
        if u in visited:
            continue
        visited.add(u)

        if u == end:
            break

        for v, weight in graph[u]:
            if curr_dist + weight < dist[v]:
                dist[v] = curr_dist + weight
                prev[v] = u
                heapq.heappush(pq, (dist[v], v))

    path = []
    curr = end
    while curr is not None:
        path.append(curr)
        curr = prev[curr]
    path.reverse()

    return dist[end], path

if __name__ == "__main__":
  
    # VALIDASI PROYEK A: PENJADWALAN & CPM
  
    tasks_a = {
        'T1': 3, 'T2': 5, 'T3': 4, 'T4': 6,
        'T5': 7, 'T6': 4, 'T7': 3
    }
    edges_a = [
        ('T1', 'T2'), ('T1', 'T3'), ('T1', 'T5'),
        ('T2', 'T4'), ('T3', 'T4'),
        ('T2', 'T6'), ('T5', 'T6'),
        ('T4', 'T7'), ('T6', 'T7')
    ]

    order_1, _ = kahn_topological_sort(tasks_a, edges_a, reverse_priority=False)
    order_2, _ = kahn_topological_sort(tasks_a, edges_a, reverse_priority=True)
    duration, es, ef, ls, lf, slack = analyze_cpm(tasks_a, edges_a)

    print("=== HASIL VALIDASI PROYEK A ===")
    print(f"Topological Order 1 : {' -> '.join(order_1)}")
    print(f"Topological Order 2 : {' -> '.join(order_2)}")
    print(f"Total Durasi Proyek : {duration} Hari\n")
    print(f"{'Kode':<5} | {'Dur':<3} | {'ES':<3} | {'EF':<3} | {'LS':<3} | {'LF':<3} | {'Slack':<5} | {'Status'}")
    print("-" * 52)
    for t in tasks_a:
        status = "KRITIS" if slack[t] == 0 else "Non-Kritis"
        print(f"{t:<5} | {tasks_a[t]:<3} | {es[t]:<3} | {ef[t]:<3} | {ls[t]:<3} | {lf[t]:<3} | {slack[t]:<5} | {status}")

    # VALIDASI PROYEK B: RUTE DISTRIBUSI

    graph_normal = {
        'A': [('B', 4), ('C', 2)],
        'B': [('C', 1), ('D', 5)],
        'C': [('D', 8), ('E', 10)],
        'D': [('E', 2), ('G', 6)],
        'E': [('G', 3)],
        'G': []
    }

    graph_dinamis = {
        'A': [('B', 4), ('C', 2)],
        'B': [('C', 1), ('D', 5)],
        'C': [('D', 8), ('E', 10)],
        'D': [('E', 7), ('G', 6)],  # D -> E berubah menjadi 7 jam
        'E': [('G', 3)],
        'G': []
    }

    dist_norm, path_norm = dijkstra_shortest_path(graph_normal, 'A', 'G')
    dist_dyn, path_dyn = dijkstra_shortest_path(graph_dinamis, 'A', 'G')

    print("\n=== HASIL VALIDASI PROYEK B ===")
    print(f"[Normal]  Rute Tercepat : {' -> '.join(path_norm)} | Total Waktu: {dist_norm} Jam")
    print(f"[Dinamis] Rute Tercepat : {' -> '.join(path_dyn)} | Total Waktu: {dist_dyn} Jam")