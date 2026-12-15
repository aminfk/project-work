# Graph Resource Collection Optimizer

A heuristic solver that collects resources spread across a weighted graph and brings them back to a depot at the lowest possible transport cost. On 50 random graphs it reduces cost by **87.7% on average** compared to a naive baseline.

> Built as the final project for the *Computational Intelligence* course at Politecnico di Torino (2025/26).

![Cost reduction vs. beta](results/improvement_vs_beta.png)

## The problem

- An undirected graph: node `0` is the depot, nodes `1 … N-1` each hold some amount of gold.
- Moving along an edge costs more the longer the edge and the heavier the load:

  ```
  cost = distance + (alpha * distance * weight) ^ beta
  ```

- Arriving at the depot unloads everything (weight resets to 0).
- Goal: collect **all** the gold and end at the depot with the **minimum total cost**.

The parameters `alpha` and `beta` change the problem a lot. When `beta > 1`, carrying heavy loads becomes very expensive, so it pays to make many small trips. When `beta <= 1`, it is cheaper to combine several pickups into one trip.

## Approach

1. **Shortest-path preprocessing.** All-pairs shortest paths with Dijkstra's algorithm (NetworkX), so any two nodes can be connected optimally.
2. **Strategy selection based on `beta`:**
   - **`beta > 1` → batched collection.** For each node, the solver computes a good batch size and makes several trips, returning to the depot between batches so the carried weight stays low.
   - **`beta <= 1` → route merging.** It starts with one trip per node, then greedily merges two routes whenever the combined route is cheaper than the separate ones.
3. **Exact cost evaluation.** Every candidate is checked with the real cost function (`Problem.cost`), so improvements are never estimated.

Every solution is feasible: it only uses existing edges, never collects more gold than a node holds, collects everything and ends at the depot.

## Results

Evaluated on 50 random instances: 20–100 nodes, edge density 0.2–1.0, `alpha` and `beta` between 0.5 and 5.0 (seed 0, fully reproducible). The baseline visits each node with a separate round trip.

| Metric | Cost reduction vs. baseline |
|---|---|
| Average | 87.72% |
| Median | 99.92% |
| Best case | 100.00% |
| Worst case | 0.64% |

**What the chart shows:** the gain grows quickly with `beta`. For `beta > 2` the solver is almost always >99% cheaper than the baseline, because batching avoids the huge cost of carrying heavy loads. For `beta <= 1` (only 2 of the 50 random cases) the gain is small: when weight barely affects cost, separate round trips are already close to optimal.

Per-test results are in [`results/benchmark_results.csv`](results/benchmark_results.csv).

## Quick start

Requires Python 3.9+.

```bash
git clone https://github.com/aminfk/graph-resource-collection-optimizer.git
cd graph-resource-collection-optimizer
pip install -r requirements.txt

python src/benchmark.py      # runs the 50 test cases, saves results/benchmark_results.csv
python src/plot_results.py   # creates results/improvement_vs_beta.png
```

### Using the solver directly

```python
from Problem import Problem
from solver import solve

problem = Problem(50, density=0.5, alpha=1.0, beta=2.0, seed=42)
steps = solve(problem)   # [(destination_node, amount_collected), ...], ends at node 0
```

Each step moves to an adjacent node and collects the given amount there; reaching node `0` unloads everything.

## Project structure

```
graph-resource-collection-optimizer/
├── solver.py              # Solver implementation
├── Problem.py             # Problem definition and cost function (provided by the course)
├── requirements.txt
├── src/
│   ├── benchmark.py       # Runs 50 random test cases against the naive baseline
│   └── plot_results.py    # Creates the results chart
└── results/
    ├── benchmark_results.csv
    └── improvement_vs_beta.png
```

## Tech stack

Python · NetworkX · NumPy · Matplotlib
