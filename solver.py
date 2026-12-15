"""Heuristic solver for the gold collection problem on weighted graphs.

Strategy depends on beta (how strongly carried weight increases cost):
- beta > 1: batched collection, with many small round trips to keep the load light.
- beta <= 1: start with one round trip per node, then greedily merge routes
  while merging lowers the exact total cost.
"""
from __future__ import annotations
from typing import List, Tuple, Dict
import networkx as nx

Step = Tuple[int, float]


def solve(problem_instance) -> List[Step]:
    """Return a feasible list of (node, amount) steps that collects all gold and ends at the depot (node 0)."""
    graph: nx.Graph = problem_instance.graph
    node_count = graph.number_of_nodes()

    resources: Dict[int, float] = {i: float(graph.nodes[i].get("gold", 0.0)) for i in range(node_count)}
    targets = [i for i in range(1, node_count) if resources[i] > 1e-12]
    if not targets:
        return [(0, 0.0)]

    coeff_a = float(problem_instance.alpha)
    coeff_b = float(problem_instance.beta)

    all_paths = dict(nx.all_pairs_dijkstra_path(graph, weight="dist"))
    all_distances = dict(nx.all_pairs_dijkstra_path_length(graph, weight="dist"))

    if coeff_b > 1.0:
        result_steps = _process_large_exponent(graph, resources, targets, all_paths, all_distances, coeff_a, coeff_b)
        return _finalize_at_origin(result_steps)

    targets_sorted = sorted(targets, key=lambda v: resources.get(v, 0.0), reverse=True)
    initial_paths = [[v] for v in targets_sorted]
    optimized_paths = _optimize_paths_coeff_le_1(problem_instance, graph, resources, initial_paths, all_paths)

    result_steps = _convert_paths_to_steps(optimized_paths, resources, all_paths)
    return _finalize_at_origin(result_steps)


def _process_large_exponent(
    graph: nx.Graph,
    resources: Dict[int, float],
    targets: List[int],
    all_paths,
    all_distances,
    coeff_a: float,
    coeff_b: float,
) -> List[Step]:
    """Batched collection for beta > 1: repeated round trips, nodes with the highest distance x gold first."""
    targets_ordered = sorted(targets, key=lambda v: all_distances[0].get(v, float("inf")) * resources.get(v, 0.0), reverse=True)
    result_steps: List[Step] = []
    UPPER_LIMIT = 250000

    for target_node in targets_ordered:
        remaining = float(resources[target_node])
        if remaining <= 1e-12:
            continue

        distance = float(all_distances[0][target_node])
        forward_path = all_paths[0][target_node]
        reverse_path = forward_path[::-1]

        batch_limit = _calculate_batch_limit(coeff_a, coeff_b, distance)

        while remaining > 1e-9:
            collect_amount = min(batch_limit, remaining)

            for intermediate_node in forward_path[1:-1]:
                result_steps.append((intermediate_node, 0.0))
            result_steps.append((target_node, collect_amount))

            for intermediate_node in reverse_path[1:]:
                result_steps.append((intermediate_node, 0.0))

            remaining -= collect_amount
            if len(result_steps) > UPPER_LIMIT:
                if remaining > 1e-9:
                    for intermediate_node in forward_path[1:-1]:
                        result_steps.append((intermediate_node, 0.0))
                    result_steps.append((target_node, remaining))
                    for intermediate_node in reverse_path[1:]:
                        result_steps.append((intermediate_node, 0.0))
                break

    return result_steps


def _calculate_batch_limit(coeff_a: float, coeff_b: float, distance: float) -> float:
    """Estimate how much gold to carry per trip when beta > 1.

    Balances the fixed cost of an extra round trip (about 2 * distance) against the
    growing weight cost of a heavier load. The result is clamped to [12, 240].
    """
    coeff_a = max(coeff_a, 1e-9)
    distance = max(distance, 1e-9)
    limit = (1.0 / (coeff_a * distance)) * ((2.0 * distance) / (coeff_b - 1.0)) ** (1.0 / coeff_b)
    return max(12.0, min(240.0, limit))


def _optimize_paths_coeff_le_1(
    problem_instance,
    graph: nx.Graph,
    resources: Dict[int, float],
    paths: List[List[int]],
    all_paths,
) -> List[List[int]]:
    """Greedy route merging for beta <= 1: repeatedly merge the pair of routes with the largest cost saving."""
    path_costs = [ _compute_path_cost(problem_instance, graph, resources, path, all_paths) for path in paths ]

    MAX_ITERATIONS = 200
    iteration_count = 0
    found_improvement = True

    while found_improvement and iteration_count < MAX_ITERATIONS and len(paths) >= 2:
        found_improvement = False
        max_savings = 0.0
        best_idx1 = best_idx2 = -1
        best_merged_path = None
        best_merged_cost = None

        path_count = len(paths)
        for idx1 in range(path_count):
            for idx2 in range(idx1 + 1, path_count):
                path1 = paths[idx1]
                path2 = paths[idx2]

                option1 = path1 + path2
                option2 = path2 + path1

                cost1 = _compute_path_cost(problem_instance, graph, resources, option1, all_paths)
                cost2 = _compute_path_cost(problem_instance, graph, resources, option2, all_paths)

                original_cost = path_costs[idx1] + path_costs[idx2]

                if cost1 < original_cost - 1e-8:
                    savings = original_cost - cost1
                    if savings >= max_savings:
                        max_savings = savings
                        best_idx1, best_idx2 = idx1, idx2
                        best_merged_path = option1
                        best_merged_cost = cost1

                if cost2 < original_cost - 1e-8:
                    savings = original_cost - cost2
                    if savings >= max_savings:
                        max_savings = savings
                        best_idx1, best_idx2 = idx1, idx2
                        best_merged_path = option2
                        best_merged_cost = cost2

        if best_merged_path is not None:
            idx1, idx2 = best_idx1, best_idx2
            for remove_idx in sorted([idx1, idx2], reverse=True):
                paths.pop(remove_idx)
                path_costs.pop(remove_idx)

            paths.append(best_merged_path)
            path_costs.append(float(best_merged_cost))

            iteration_count += 1
            found_improvement = True

    return paths


def _compute_path_cost(problem_instance, graph: nx.Graph, resources: Dict[int, float], path: List[int], all_paths) -> float:
    """Exact cost of one route: depot -> each node in `path` (picking up all its gold) -> depot."""
    current_node = 0
    current_load = 0.0
    total_cost = 0.0

    for target in path:
        node_sequence = all_paths[current_node][target]
        for node_a, node_b in zip(node_sequence, node_sequence[1:]):
            total_cost += float(problem_instance.cost([node_a, node_b], current_load))
        current_load += float(resources[target])
        current_node = target

    if current_node != 0:
        node_sequence = all_paths[current_node][0]
        for node_a, node_b in zip(node_sequence, node_sequence[1:]):
            total_cost += float(problem_instance.cost([node_a, node_b], current_load))

    return float(total_cost)


def _convert_paths_to_steps(paths: List[List[int]], resources: Dict[int, float], all_paths) -> List[Step]:
    """Expand routes into the step format, inserting the intermediate nodes of each shortest path."""
    result_steps: List[Step] = []
    for path in paths:
        current_node = 0
        for target in path:
            node_sequence = all_paths[current_node][target]
            for intermediate_node in node_sequence[1:-1]:
                result_steps.append((intermediate_node, 0.0))
            result_steps.append((target, float(resources[target])))
            current_node = target

        if current_node != 0:
            node_sequence = all_paths[current_node][0]
            for intermediate_node in node_sequence[1:]:
                result_steps.append((intermediate_node, 0.0))

    return result_steps


def _finalize_at_origin(result_steps: List[Step]) -> List[Step]:
    """Make sure the step list ends with a stop at the depot (node 0)."""
    if not result_steps:
        return [(0, 0.0)]
    if result_steps[-1][0] != 0:
        result_steps.append((0, 0.0))
    else:
        result_steps[-1] = (0, 0.0)
    return result_steps

