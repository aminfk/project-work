import csv
import sys
import os
import random
import statistics
import time
from typing import List, Tuple

import networkx as nx

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

Step = Tuple[int, float]


def validate_path_edges(problem, path: List[Step]) -> bool:
    #Validates that all consecutive steps in a path have valid edges in the graph as professor provided.
    if len(path) < 2:
        return True
    
    graph = problem.graph
    for i in range(len(path) - 1):
        city1, _ = path[i]
        city2, _ = path[i + 1]
        if not graph.has_edge(city1, city2):
            return False
    return True


def compute_total_cost(problem, steps: List[Step]) -> float:
    graph = problem.graph
    node_count = graph.number_of_nodes()
    available = {i: float(graph.nodes[i].get("gold", 0.0)) for i in range(node_count)}

    current = 0
    load = 0.0
    total = 0.0

    for next_node, pickup in steps:
        next_node = int(next_node)
        pickup = float(pickup)

        if next_node != current:
            if not graph.has_edge(current, next_node):
                return float("inf")
            total += float(problem.cost([current, next_node], load))

        if pickup < -1e-9:
            return float("inf")
        if pickup > available.get(next_node, 0.0) + 1e-6:
            return float("inf")

        available[next_node] -= pickup
        load += pickup
        current = next_node

        if current == 0:
            load = 0.0

    if current != 0:
        return float("inf")

    if sum(max(0.0, available[i]) for i in range(1, node_count)) > 1e-5:
        return float("inf")

    return float(total)


def naive_solution(problem) -> List[Step]:
    graph = problem.graph
    node_count = graph.number_of_nodes()
    _, shortest_paths = nx.single_source_dijkstra(graph, source=0, weight="dist")

    steps: List[Step] = []
    for target in range(1, node_count):
        forward = shortest_paths[target]
        backward = forward[::-1]

        for intermediate in forward[1:-1]:
            steps.append((intermediate, 0.0))
        steps.append((target, float(graph.nodes[target].get("gold", 0.0))))

        for intermediate in backward[1:]:
            steps.append((intermediate, 0.0))

    if not steps:
        return [(0, 0.0)]
    steps[-1] = (0, 0.0)
    return steps


def run_test(seed: int, node_count: int, edge_density: float, param_a: float, param_b: float):
    from Problem import Problem
    from solver import solve

    problem = Problem(node_count, density=edge_density, alpha=param_a, beta=param_b, seed=seed)

    naive_steps = naive_solution(problem)
    naive_cost = compute_total_cost(problem, naive_steps)

    start_time = time.time()
    optimized_steps = solve(problem)
    end_time = time.time()

    optimized_cost = compute_total_cost(problem, optimized_steps)

    if naive_cost == 0 or naive_cost == float("inf"):
        improvement = float("nan")
    else:
        improvement = 100.0 * (naive_cost - optimized_cost) / naive_cost

    return naive_cost, optimized_cost, improvement, (end_time - start_time), len(optimized_steps)


RESULTS_DIR = os.path.join(ROOT_DIR, "results")


def execute_benchmark():
    print("=" * 70)
    print("  Resource Collection Solver - Performance Evaluation")
    print("=" * 70)
    print("\nStarting evaluation process...\n")
    print("-" * 70)

    random.seed(0)
    improvements = []
    rows = []

    TEST_COUNT = 50

    for test_id in range(TEST_COUNT):
        node_count = random.choice([20, 30, 50, 80, 100])
        edge_density = random.uniform(0.2, 1.0)
        param_a = random.uniform(0.5, 5.0)
        param_b = random.uniform(0.5, 5.0)

        naive_cost, optimized_cost, improvement, elapsed, step_count = run_test(test_id, node_count, edge_density, param_a, param_b)
        improvements.append(improvement)
        rows.append({
            "test": test_id + 1, "nodes": node_count, "density": round(edge_density, 4),
            "alpha": round(param_a, 4), "beta": round(param_b, 4),
            "baseline_cost": naive_cost, "optimized_cost": optimized_cost,
            "improvement_pct": round(improvement, 4), "runtime_s": round(elapsed, 4), "steps": step_count,
        })

        print(f"Test #{test_id+1:2d} | Nodes: {node_count:3d} | Density: {edge_density:.2f} | α={param_a:.2f} β={param_b:.2f}")
        print(f"         | Baseline Cost: {naive_cost:12.3e} | Optimized Cost: {optimized_cost:12.3e}")
        print(f"         | Performance Gain: {improvement:+7.2f}% | Runtime: {elapsed:5.2f}s | Steps: {step_count:5d}")
        print("-" * 70)

    valid_results = [x for x in improvements if x == x and abs(x) != float("inf")]

    print("\n" + "=" * 70)
    print("  FINAL STATISTICS")
    print("=" * 70)
    if valid_results:
        mean_val = statistics.mean(valid_results)
        median_val = statistics.median(valid_results)
        min_val = min(valid_results)
        max_val = max(valid_results)
        
        print(f"  Average Performance Gain:  {mean_val:+8.2f}%")
        print(f"  Median Performance Gain:   {median_val:+8.2f}%")
        print(f"  Minimum Performance Gain:  {min_val:+8.2f}%")
        print(f"  Maximum Performance Gain:  {max_val:+8.2f}%")
        print(f"  Total Tests Completed:     {len(valid_results):3d}")
    else:
        print("  ERROR: No valid results obtained (all solutions were infeasible)")
    print("=" * 70)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    csv_path = os.path.join(RESULTS_DIR, "benchmark_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nPer-test results saved to {os.path.relpath(csv_path, ROOT_DIR)}")


if __name__ == "__main__":
    execute_benchmark()

