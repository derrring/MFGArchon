# Choosing a Numerical Method

`problem.solve()` with no scheme takes the default method for the domain it is given. This page says what that method
is and what it accepts, how to ask for another one, and the known limits of each.

Every method but the default is **experimental**: it can be run, and no release yet holds it to the checks the default
has to pass. Its known limits are listed below, or, for a method this page does not cover, in the docstring of its class.

## The default

| Domain | Value function | Density |
|---|---|---|
| `TensorProductGrid` | upwind finite differences | the finite-difference scheme dual to it |
| `Mesh2D` | order-1 finite elements | order-1 finite elements |

Both step implicitly and are first order in the time step; the grid pair is first order in the node spacing too. For a
scalar volatility the steps are stable for any `Nt`, but the error is not small for any `Nt`: refine `Nt` together with
the grid.

```python
import numpy as np
from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

hamiltonian = SeparableHamiltonian(
    control_cost=QuadraticControlCost(lambda_=1.0),
    coupling=lambda m: m,
    coupling_dm=lambda m: np.ones_like(m),
)
problem = MFGProblem(
    model=Model(hamiltonian=hamiltonian, volatility=0.3),
    domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[41], boundary_conditions=no_flux_bc(dimension=1)),
    conditions=Conditions(
        m_initial=lambda x: 1 + 0.5 * np.cos(2 * np.pi * x[0]),
        u_terminal=lambda x: 0.1 * np.cos(2 * np.pi * x[0]),
        T=1.0,
    ),
    Nt=20,
)
result = problem.solve(verbose=False)
```

On a grid the default takes no-flux and zero-Neumann walls, Dirichlet exits, and a box periodic on every axis. It
refuses a box periodic on some axes only, and a Robin condition, for which each half is given its own
([An exit at a finite rate](guides/boundary_conditions.md#an-exit-at-a-finite-rate)). A mesh has its own page,
[Solving on a Mesh](mesh_domains.md), with what its default does at a small volatility.

## Read the verdict before the result

A solve that does not converge returns the arrays of its last sweep and raises nothing:

```python
assert result.converged
print(result.iterations, result.metadata["convergence_reason"])
```

When `converged` is `False`, do not read `U` and `M` as a solution. Raise `max_iterations` (100 unless given): a small
volatility can need several hundred sweeps. `FVM_MUSCL` can also cycle on a coarse grid, where more sweeps do not help:
refine the grid or `Nt`.

## Asking for another scheme

```python
from mfgarchon.types import NumericalScheme

result = problem.solve(scheme=NumericalScheme.FVM_MUSCL, verbose=False)
```

A scheme picks both halves, the value function's and the density's, so that they belong together.

| `NumericalScheme` | Walls | Dirichlet exit | Periodic axes | Volatility |
|---|---|---|---|---|
| `FDM_UPWIND`, the default on a grid | yes | yes | all or none | scalar, callable, array field, diagonal tensor |
| `FDM_CENTERED` | yes | yes | all or none | scalar, callable, array field, diagonal tensor |
| `FVM_UPWIND`, `FVM_MUSCL` | yes | refused | all or none | scalar |
| `SL_LINEAR`, `SL_CUBIC` | yes | refused | any | scalar |
| `FEM_P1`, the default on a mesh | yes | yes | none | scalar |

- "Walls" are no-flux and zero-Neumann conditions. No scheme takes a Robin condition on the domain, since the two equations
  read it differently. `HJBFDMSolver` and `FPFDMSolver`, and `HJBFEMSolver` and `FPFEMSolver` on a mesh, built by hand,
  each take one.
- What a scheme does not take is refused with an error, not approximated.
- "Diagonal tensor" is a constant one, one volatility per axis. Each member steps it as it steps a scalar.
- Three members have no working route here: `GFDM` and `MESHLESS_GALERKIN` are refused, and are built by hand
  ([below](#a-pair-built-by-hand)); `FEM_P2` needs a mesh with nodes at the edge midpoints, which `Mesh2D` does not
  build.

### Finite volumes: `FVM_UPWIND`, `FVM_MUSCL`

They keep the default's value function and replace the density's step by a finite-volume one, which conserves mass and
keeps the density non-negative.

- **Use `FVM_MUSCL` for a density with a steep front at a small volatility.** Its limited reconstruction spreads a front
  much less than the default. On smooth data the gain depends on the steps, and can be none.
- **The coupled solve is first order, not second.** Second order is the reconstruction inside a cell; the time step and
  the value function are first order.
- **A steady state carries an error proportional to the time step**, which the default does not have: the step is
  split into advection and diffusion.
- A control cost whose optimal control is not proportional to the gradient, such as `L1ControlCost`, is accepted in one
  dimension. In two the solve stops with a shape error (#2429).

### Centred differences: `FDM_CENTERED`

It replaces the density's step by a centred one and keeps the default's upwind value function (#1866), so the solve
stays first order.

- **It needs a small cell Péclet number** $|\nabla u|\,h/D$, with $D = \sigma^2/2$: beyond about 2 the centred step can
  oscillate below zero, and the solve stops with an error. At a small volatility that takes a very fine grid.
- `L1ControlCost` is refused.
- A volatility tensor that is not a constant diagonal one is refused, and so is a drift given as a function: the density's
  step is upwind there.

### Semi-Lagrangian: `SL_LINEAR`, `SL_CUBIC`

They follow the characteristics back for the value function and spread the density forward along them. They are the only
schemes that take a box with walls on one axis and periodicity on another.

- **Their diffusion step is backward Euler.** `step=` takes another, by its name or as an `ImplicitDiffusion` of your
  own numbers. Give both solvers the same step:

```python
from mfgarchon.alg.numerical.fp_solvers import FPSLSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBSemiLagrangianSolver, SemiLagrangianStep

step = SemiLagrangianStep(diffusion="sdirk2")
result = problem.solve(
    hjb_solver=HJBSemiLagrangianSolver(problem, step=step),
    fp_solver=FPSLSolver(problem, step=step),
    verbose=False,
)
assert result.converged
```

- **A diffusion of second order, `"sdirk2"` or `"crank_nicolson"`, leaves the whole step of first order,** and adds an
  error at walls that mass reaches (#1855). Where $\sigma^2 \Delta t/(2h^2)$ is well above 1 the density can go negative
  under either, which stops the solve, and under Crank–Nicolson the sweeps may not converge.
- **A step past a scheme's limit of stability is taken, and the solver warns, at most once.** The three named schemes have none,
  except that Crank–Nicolson has one beside a full volatility tensor. `ImplicitDiffusion.theta(0.3)` has one.
- **A step whose foot crosses more than one cell is cut into sub-steps.** `NodeGradientFoot(cfl_target=, max_substeps=)`,
  the `foot=` of the step, says into how many. With `cfl_target=None` none is cut.
- **`SL_CUBIC` interpolates the value function to a higher order and the density as `SL_LINEAR` does.** It pays only
  where the volatility is small.
- `L1ControlCost` is refused, unless the step has a foot of your own.

## A pair built by hand

`solve()` also takes the two solvers themselves, both or neither. The library warns when they are not dual to each
other. Four methods are reached only this way, and so is [a solver of your own](your_own_parts.md#your-own-solver).

**GFDM**, generalised finite differences on scattered points, for the value function; its own density step is withdrawn
(#2583), so it is paired with `FPFDMSolver` on a grid:

```python
import warnings
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.gfdm_components import TaylorLeastSquares
from mfgarchon.alg.numerical.hjb_solvers import HJBGFDMSolver

nodes = np.linspace(0.0, 1.0, 41)
stencil = TaylorLeastSquares(delta=5 * (nodes[1] - nodes[0]))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # the pair is not dual, and the library says so
    result = problem.solve(
        hjb_solver=HJBGFDMSolver(problem, collocation_points=nodes[:, None], stencil=stencil),
        fp_solver=FPFDMSolver(problem),
        verbose=False,
    )
assert result.converged
```

- **Beside a Dirichlet exit, compare the answer with the default solve's.** Where the exit's value is far from the values
  around it, the value function at the first points inside can be wrong while `result.converged` is true (#2610).
- **`stencil=` says how the derivatives are built, and has no default.** `TaylorLeastSquares` fits a polynomial to the
  neighbours of each point. `JointSOCP(TaylorLeastSquares(...))` starts from that fit and makes the weights of the Laplacian
  away from the point non-negative. `PositiveLaplacianWithAdvectionFans()` is a monotone scheme in two dimensions.
- **Give a neighbourhood its size:** `delta`, a radius, in proportion to the spacing, or `k_neighbors`, a number of nearest
  points, or both, where the nearest points serve at a point that has fewer within `delta`. A point whose neighbours do not
  determine the derivatives that a step reads there is refused.
- Put the collocation points at the grid's nodes. With others the sweeps stall above the tolerance.
- At a wall with a Neumann value other than 0, where the terminal and the running cost are constant, a step can be reported
  as not converged although it is solved, on a fine set of points.
- **`inner_solver=`** takes what `HJBFDMSolver`'s does (§ *The nonlinear step of the default*). Policy iteration needs a
  stencil with fans, such as `PositiveLaplacianWithAdvectionFans()` in two dimensions. The advection on fans is
  one-sided and of first order, so the error is larger than the least-squares stencil's on the same points.
- `stencil=` takes a function of yours too ([Your own stencil](your_own_parts.md#your-own-stencil)).

**Meshless Galerkin** runs in one dimension only. Its limits are in [Conventions](CONVENTIONS.md), § *The meshless
Galerkin pair is experimental*.

**Particles**, `FPParticleSolver` for the density beside `HJBFDMSolver`. Each sweep draws new samples, so the solve ends
with `converged=False` at the default tolerance: run it for a fixed number of sweeps, and give `seed=` to repeat it. The
density is too large near a Dirichlet exit, by an error of order $\sqrt{\Delta t}$: a particle that crosses it and comes back
within a step stays (#2786).

## The nonlinear step of the default

On a grid each time step of the value function solves a nonlinear equation, by Newton's method. `HJBFDMSolver` takes
what solves it as `inner_solver=`, and the tolerance of a step as `newton_tolerance=`:

```python
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver, InnerFixedPoint, InnerNewton

result = problem.solve(
    hjb_solver=HJBFDMSolver(problem, inner_solver=InnerNewton(max_iterations=50), newton_tolerance=1e-8),
    fp_solver=FPFDMSolver(problem),
    verbose=False,
)
assert result.converged
```

- `InnerNewton` is the default, which `"newton"` names too. `jacobian=` replaces its matrix by your own, for a Hamiltonian
  whose structure you can use, and `linear_solve=` its linear solve.
- `InnerPolicyIteration`, or `"policy_iteration"`, solves the step's linear equation under a control and then improves the
  control, on the upwind scheme. It takes a `SeparableHamiltonian`, which is a control cost with terms that do not read the
  gradient, and any control cost. One of your own needs a `lagrangian` that is finite beyond its control set too. The
  centered scheme and other Hamiltonians, a subclass and `CongestionHamiltonian` among them, are refused.
- `InnerFixedPoint`, or `"fixed_point"`, is a fixed-point iteration, damped by a `relaxation` below 1 and over-relaxed by
  one above. It needs no matrix, and it converges only below 2 and when the time step is small for the grid.
- `numerical_hamiltonian="rouy_tourin"` replaces the default upwind Hamiltonian, `"engquist_osher"`. The default pair is
  discretely adjoint, between the walls, under `"engquist_osher"` with a quadratic control cost, and in general not under
  another numerical Hamiltonian or another cost.
- Each of these takes a part of your own, and so do the linear solves of `InnerNewton`, `InnerPolicyIteration` and
  `FPFDMSolver`: [Writing a Part of Your Own](your_own_parts.md).

On a mesh, `HJBFEMSolver` solves the step by Newton's method too. `HJBFEMSolver(problem, use_newton=False)` takes the
Hamiltonian at the previous sweep's gradient instead. Its step costs less, and with a coupling it can diverge at a
volatility where Newton's method converges.

The docstrings of `HJBFDMSolver` and `FPFDMSolver` state every option.

## The coupling

`solve()` couples the two equations by a fixed-point iteration whose damping adapts to the sweeps (Aitken relaxation).
The other couplings are classes of `mfgarchon.alg.numerical.coupling`, built on a pair of solvers and solved by hand.
They are experimental too:

- **`FictitiousPlayIterator`** averages with the weight $1/(k+1)$ at sweep $k$, so its change per sweep dies out slowly
  and may stay above the default tolerance for the whole default budget.
- **`NewtonMFGSolver`** differentiates the whole coupled solve by finite differences: each step costs a number of
  solves proportional to the number of unknowns (#2996).
- **`RegimeSwitchingIterator`** creates mass when the switching rate times the time step is not small (#3110).

### When the coupling stops

A solve stops when a sweep changes $u$ and $m$ by less than `tolerance` (CONVENTIONS § *What a tolerance bounds*). `stop=`
takes another rule, in `problem.solve()`, `FixedPointIterator.solve()` and `FictitiousPlayIterator.solve()`: a function that is
handed each sweep as a `CoupledSweep` and returns True to stop. One that asks for the crowd at the end alone:

```python
import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

game = MFGProblem(
    model=Model(
        hamiltonian=SeparableHamiltonian(QuadraticControlCost(1.0), coupling=lambda m: m, coupling_dm=lambda m: 1.0),
        volatility=0.3,
    ),
    domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[41], boundary_conditions=no_flux_bc(dimension=1)),
    conditions=Conditions(
        m_initial=lambda x: 1 + 0.8 * np.cos(np.pi * x[0]), u_terminal=lambda x: 0.5 * np.cos(2 * np.pi * x[0]), T=0.3
    ),
    Nt=20,
)


def the_crowd_at_the_end_has_settled(sweep):
    change = np.abs(sweep.M_map[-1] - sweep.M[-1])
    return sweep.solver.problem.spatial_measure().integrate(change) < 1e-3


result = game.solve(stop=the_crowd_at_the_end_has_settled)
```

- `sweep.change` holds the changes that the tolerances bound, so a stop can add a rule to them:
  `lambda sweep: sweep.change["l2distm_rel"] < 1e-3 and mine(sweep)`.
- The result is the pair that the sweep started from. `converged` is False where a step of that sweep's HJB or Fokker-Planck
  solve failed, whatever the function says.
- A stop that keeps a record of the sweeps has to be asked at each of them: write it first in an `and`.

**What an agent can still gain** is `SweepExploitability`: how much the crowd gains on average if each agent leaves the
control that the density comes from for the best response to it, in the units of $u$. Where the Hamiltonian has a kink, as
with `L1ControlCost`, the best response jumps between controls that cost the same, and the change of a sweep need not fall.
Under `FictitiousPlayIterator` what an agent can gain falls all the same where the coupling is monotone or has a potential:

```python
from mfgarchon.alg.numerical.coupling import FictitiousPlayIterator, SweepExploitability
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver

gain = SweepExploitability()
iterator = FictitiousPlayIterator(game, HJBFDMSolver(game), FPFDMSolver(game))
result = iterator.solve(stop=lambda sweep: gain(sweep) <= 1e-2)
```

- **With a control cost that is not quadratic the number has an error of discretization**, to either side, so on a coarse grid
  it can be near 0 far from an equilibrium. The tolerance has to lie above that error, and a finer grid shows how large it is.
- **It is NaN until the density is an average of best responses alone.** So a sweep has to be taken whole, as
  `FictitiousPlayIterator` takes the first one by default. Write the test as above: `NaN <= 1e-2` is False.

It is known for this pair of solvers, as each is by default. Another game is refused with the reason; the docstring has the
formula and the conditions.
