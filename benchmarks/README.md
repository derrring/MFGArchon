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
| `benchmark_tensor_operators.py` | tensor diffusion with Numba, or without it when `MFG_USE_NUMBA=0` is set |
| `geometry/benchmark_geometry_implicit.py` | implicit domains (needs `pytest-benchmark`: `python -m pytest benchmarks/geometry/benchmark_geometry_implicit.py --benchmark-only`) |
| `particle_gpu_speedup_analysis.py` | the particle Fokker–Planck solve on an Apple GPU against the CPU (needs PyTorch) |
| `particle_query_performance.py` | the density read at given points against the density on the whole grid |

Three more scripts here do not work at present and time nothing (#1919): `highdim_benchmark_suite.py`,
`hjb_solver_comparison.py` and `particle_kde_gpu_benchmark.py`.
