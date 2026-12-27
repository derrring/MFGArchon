# Benchmarks

Scripts that time one part of the library each. Run one from the repository root:

```bash
python benchmarks/benchmark_implicit_heat_speedup.py
```

A figure a script prints belongs to the machine and the version it ran on. No test or gate reads one.

| Script | What it times |
|---|---|
| `benchmark_callable_coefficients.py` | a volatility given as a number, an array or a callable |
| `benchmark_implicit_heat_speedup.py` | an implicit heat step against an explicit one |
| `benchmark_region_bc_overhead.py` | a boundary condition given on a region against a plain one |
| `benchmark_tensor_operators.py` | tensor diffusion with and without Numba |
| `geometry/benchmark_geometry_implicit.py` | implicit domains (needs `pytest-benchmark`: `python -m pytest benchmarks/geometry/benchmark_geometry_implicit.py --benchmark-only`) |
| `hjb_solver_comparison.py` | Newton's method against the fixed point in the finite-difference HJB step |
| `particle_gpu_speedup_analysis.py`, `particle_kde_gpu_benchmark.py` | the particle solver's density estimate on a GPU against the CPU (needs PyTorch) |
| `particle_query_performance.py` | the density read at the particles against the density on the whole grid |

`highdim_benchmark_suite.py` holds functions for timing problems in two and three dimensions, and runs nothing by
itself.

`run_benchmarks.py`, with `standard_problems.py`, `performance_tracker.py` and `visualization.py`, is a frame without a
solver: it does not solve its problems, and the iterations, errors and verdicts it prints are placeholders.
