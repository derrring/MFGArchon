# Configuration

`MFGSolverConfig` states how a coupled solve iterates. It is a pydantic model with three sections,
and it holds no solver's settings.

| section | fields | what reads them |
|:--------|:-------|:----------------|
| `picard` | `max_iterations`, `tolerance`, `absolute_tolerance`, `damping`, `verbose` | the coupling loop of `problem.solve()`, `FixedPointIterator` and `FictitiousPlayIterator` |
| `backend` | `type`, `device`, `precision` | `problem.solve()` hands `type` to its coupling loop; `device` and `precision` reach no solver |
| `logging` | `level`, `progress_bar`, `save_intermediate`, `output_dir` | nothing |

`problem.solve()` refuses, with `NotImplementedError`, a `backend.device`, a `backend.precision` or
a `logging` field set to anything but its default, so that a setting is not dropped.

What `tolerance` bounds is in [CONVENTIONS](CONVENTIONS.md) § *The measure*; `damping` is a
`DampingPolicy`, described in `mfgarchon.config.damping`.

## Building a config

```python
import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.config import MFGSolverConfig, PicardConfig
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import neumann_bc

H = SeparableHamiltonian(
    control_cost=QuadraticControlCost(lambda_=1.0),
    coupling=lambda m: 0.1 * m,
    coupling_dm=lambda m: 0.1 * np.ones_like(m),
)
domain = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[51], boundary_conditions=neumann_bc(dimension=1))


def bump(x):
    return np.exp(-5 * (x[0] - 0.5) ** 2)


mass = domain.integrate(bump(domain.meshgrid()))
conditions = Conditions(u_terminal=lambda x: np.zeros_like(x[0]), m_initial=lambda x: bump(x) / mass, T=1.0)
problem = MFGProblem(model=Model(hamiltonian=H, volatility=0.1), domain=domain, conditions=conditions, Nt=20)

config = MFGSolverConfig(picard=PicardConfig(max_iterations=200, tolerance=1e-5))
result = problem.solve(config=config)
```

A field the caller does not set is not read: the solve's own argument decides, or else the route's
default. A setting given both in the config and as an argument is refused by name, equal or not:

```python
try:
    problem.solve(config=config, tolerance=1e-5)
except ValueError as error:
    print(error)
```

A key the model does not have is refused, a solver's section among them:

```python
import pydantic

for wrong in ({"tolerance": 1e-8}, {"picard": {"toleranse": 1e-8}}, {"hjb": {"method": "fdm"}}):
    try:
        MFGSolverConfig.model_validate(wrong)
    except pydantic.ValidationError as error:
        print(error.errors()[0]["loc"], error.errors()[0]["msg"])
```

## A solver's settings

A solver's settings are its constructor's keywords. `create_paired_solvers` takes them for each half
of a scheme's pair, and `problem.solve()` runs the pair it is handed:

```python
from mfgarchon import NumericalScheme
from mfgarchon.factory import create_paired_solvers

hjb, fp = create_paired_solvers(problem, NumericalScheme.FDM_UPWIND, hjb_config={"newton_tolerance": 1e-9})
result = problem.solve(hjb_solver=hjb, fp_solver=fp, config=config)
```

## Files

The library reads and writes no configuration file. A file is read with the standard library, and
each table goes to the object that owns its settings:

```python
import tomllib
from pathlib import Path

Path("run.toml").write_text("""
scheme = "fdm_upwind"

[solver.picard]
max_iterations = 60
tolerance = 1e-7

[hjb]
newton_tolerance = 1e-9
""")

with open("run.toml", "rb") as f:
    run = tomllib.load(f)
hjb, fp = create_paired_solvers(problem, NumericalScheme(run["scheme"]), hjb_config=run["hjb"])
config = MFGSolverConfig.model_validate(run["solver"])
result = problem.solve(hjb_solver=hjb, fp_solver=fp, config=config)
```

The model refuses an unknown key under `[solver]`, and the solver's constructor refuses one under
`[hjb]`. TOML has no null: a field that admits `None` has `None` as its default, so it is left out.
The Hamiltonian, the initial density and the terminal cost are functions, and stay in Python.

`model_dump_json(exclude_unset=True)` writes a record of what a config set, at construction or by assignment
afterwards, and `model_validate_json` reads it back:

```python
record = config.model_dump_json(exclude_unset=True)
assert MFGSolverConfig.model_validate_json(record) == config
```

## Other models in `mfgarchon.config`

`MFGGridConfig`, `MFGArrays`, `CollocationConfig`, `ArrayValidationConfig` and `ExperimentConfig`
validate arrays against a grid (`mfgarchon.config.array_validation`). No solve reads them.
