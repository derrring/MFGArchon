# Examples

Every file here runs as it is, and asserts that its solves converged. The nightly run and the release gate run them all:
`python scripts/check_doc_pages.py --examples`. Figures and data go to `examples/outputs/`, which git ignores.

## Tutorials

Five notebooks, to be read in order. Start here.

| Notebook | What it shows |
|:--|:--|
| [01 - Hello MFG](tutorials/01_hello_mfg.ipynb) | a problem, its solve, and what the result holds |
| [02 - Custom Hamiltonian](tutorials/02_custom_hamiltonian.ipynb) | a control cost and a congestion of your own |
| [03 - 2D Geometry](tutorials/03_2d_geometry.ipynb) | the same in two dimensions |
| [04 - Solver Configuration](tutorials/04_solver_configuration.ipynb) | the tolerance and the number of sweeps |
| [05 - Problem Variations](tutorials/05_problem_variations.ipynb) | how the solution moves with the parameters |

## One feature each

| Script | What it shows |
|:--|:--|
| [three_mode_api_demo.py](basic/three_mode_api_demo.py) | the default solve, a named scheme, and a pair of solvers of your own |
| [state_dependent_diffusion.py](basic/state_dependent_diffusion.py) | a volatility that depends on the place or on the density |
| [diagonal_tensor_mfg.py](basic/diagonal_tensor_mfg.py) | noise of a different size along each axis |
| [mfg_l1_control.py](advanced/mfg_l1_control.py) | quadratic, L1 and bounded control costs on one problem |
| [mfg_economics_utility.py](advanced/mfg_economics_utility.py) | a control cost of your own, from a utility function |
| [hdf5_save_load_demo.py](basic/utilities/hdf5_save_load_demo.py) | a result written to HDF5 and read back |
| [solver_result_analysis_demo.py](basic/utilities/solver_result_analysis_demo.py) | reading, plotting and exporting a result |

## Models

| Script | What it shows |
|:--|:--|
| [towel_beach_demo.py](applications/economics/towel_beach_demo.py) | where to lie on a beach: near the ice cream or away from the crowd |
| [el_farol_bar_demo.py](applications/economics/el_farol_bar_demo.py) | whether to go to a bar that may be full, as a game on two states |
| [network_mfg_comparison_example.py](applications/networks/network_mfg_comparison_example.py) | one game on three graphs, each solved by three pairs of solvers |

The user guides are listed in [docs/user](../docs/user/README.md).
