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

- **Their diffusion step is Crank–Nicolson unless told otherwise, and it fails when the time step is large for the
  grid**, that is when $\sigma^2 \Delta t/(2h^2)$ is well above 1. The density is then wrong at the walls, the sweeps may not
  converge, or the solve stops because the density went negative (#1855). Take a smaller time step, or backward Euler:

```python
from mfgarchon.alg.numerical.fp_solvers import FPSLSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBSemiLagrangianSolver

result = problem.solve(
    hjb_solver=HJBSemiLagrangianSolver(problem, diffusion_theta=1.0),
    fp_solver=FPSLSolver(problem, diffusion_theta=1.0),
    verbose=False,
)
assert result.converged
```

- **`SL_CUBIC` interpolates the value function to a higher order and the density as `SL_LINEAR` does.** It pays only
  where the volatility is small, and in two dimensions it is several times slower.
- Both are slower than the default in two dimensions.
- `L1ControlCost` is refused.

## A pair built by hand

`solve()` also takes the two solvers themselves, both or neither. The library warns when they are not dual to each
other. Four methods are reached only this way.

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

**Your own stencil.** `stencil=` takes a function that returns the weights of the derivatives at every point. This one takes
the parabola through the three nearest points:

```python
from scipy.sparse import csr_matrix

from mfgarchon.alg.numerical.gfdm_components import StencilRows

def three_points(cloud):
    places, node = cloud.points_with_images
    n = len(cloud.points)
    first, second = np.zeros((n, n)), np.zeros((n, n))
    for i, x in enumerate(cloud.points):
        z = places[:, 0] - x
        near = np.argsort(np.abs(z))[:3]
        parabola = np.linalg.inv(np.vander(z[near], increasing=True))
        first[i, node[near]] = parabola[1]
        second[i, node[near]] = 2 * parabola[2]
    return StencilRows(gradient=[csr_matrix(first)], laplacian=csr_matrix(second))

hjb_solver = HJBGFDMSolver(problem, collocation_points=nodes[:, None], stencil=three_points)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    result = problem.solve(hjb_solver=hjb_solver, fp_solver=FPFDMSolver(problem), verbose=False)
assert result.converged
```

- Row `i` belongs to point `i`, which nothing checks: `gradient[k] @ u` is $\partial u/\partial x_k$ there and `laplacian @ u`
  is $\Delta u$. At a wall with a slope the step reads the gradient along the outward normal, or `normal_derivative` where you
  give it.
- `cloud` has the points, `cloud.boundary` with the condition and the normal at each boundary point, and
  `cloud.points_with_images`, the points with their images across a periodic axis and the point that each one is.
  `cloud.box` has the bounds of the domain.
- The function is called when the solver is built, and again at a solve that finds other boundary conditions on the problem.
- **A row that belongs to another equation is refused:** one that is not 0 on a constant, a gradient or a normal derivative
  that is not exact on linear functions, a Laplacian that is not exact on quadratic ones. `StencilRows(exact=False)` is
  for rows that are consistent and not exact, as of radial basis functions, and leaves the constant alone to be checked.
- **That the scheme is monotone is yours to ensure,** unless you give `fans`. They are the sectors around each point in which
  a step looks for its control, in two dimensions and for a quadratic control cost. A stencil with them is refused where it
  is not monotone.
- `hjb_solver.rows` holds the stencil in use, the library's own too: `hjb_solver.rows.laplacian @ u`.

**Meshless Galerkin** runs in one dimension only. Its limits are in [Conventions](CONVENTIONS.md), § *The meshless
Galerkin pair is experimental*.

**Particles**, `FPParticleSolver` for the density beside `HJBFDMSolver`. Each sweep draws new samples, so the solve ends
with `converged=False` at the default tolerance: run it for a fixed number of sweeps, and give `seed=` to repeat it. The
density is biased at walls and wrong at a Dirichlet exit and across a periodic seam (#2760, #2786, #2804).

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
- `InnerFixedPoint`, or `"fixed_point"`, is a damped fixed-point iteration, and `relaxation` its damping. It needs no
  matrix, and it converges only when the time step is small for the grid.
- `numerical_hamiltonian="rouy_tourin"` replaces the default upwind Hamiltonian, `"engquist_osher"`. The default pair is
  discretely adjoint, between the walls, under `"engquist_osher"` with a quadratic control cost, and in general not under
  another numerical Hamiltonian or another cost.

**Your own linear solve.** Newton's default is a direct solve, whose cost grows fast with the number of nodes above two
dimensions. An iterative one is a function `linear_solve(A, b, x0)` that returns an `x` near `x0` with `A x = b`:

```python
import scipy.sparse as sparse
from scipy.sparse.linalg import bicgstab

def krylov(A, b, x0):
    x, _ = bicgstab(A, b, x0=x0, rtol=1e-6, M=sparse.diags(1 / A.diagonal()))
    return x

hjb_solver = HJBFDMSolver(problem, inner_solver=InnerNewton(linear_solve=krylov))
result = problem.solve(hjb_solver=hjb_solver, fp_solver=FPFDMSolver(problem), verbose=False)
assert result.converged
```

A linear solve that is not exact costs Newton steps and not accuracy, since a step ends by the size of its own residual.

`FPFDMSolver` takes such a function too, for the density's step. That step is one linear system, and what the function
returns is the density. So a step accepts an error of `1e-10 / Nt` of the mass, beside an allowance for rounding that grows
as `1 / dx**2`, and a less exact answer is a step that is not solved. An iterative method needs a relative tolerance below
`1e-10 / Nt` for that:

```python
def krylov_to_rounding(A, b, x0):
    x, _ = bicgstab(A, b, x0=x0, rtol=1e-14, M=sparse.diags(1 / A.diagonal()))
    return x

fp_solver = FPFDMSolver(problem, linear_solve=krylov_to_rounding)
result = problem.solve(hjb_solver=HJBFDMSolver(problem), fp_solver=fp_solver, verbose=False)
assert result.converged
```

**The kinds of policy iteration.** At its defaults `InnerPolicyIteration` is Howard's method. Its two arguments are the two
halves of a round:

- `linear_solve(A, b, x0)` evaluates a control. `x0` is the value function of the round before, so a few sweeps from it in
  place of a solve are modified policy iteration.
- `improve(step, u, control)` returns the next control. `step.control(u)` is the minimising one at every node, and
  `step.equation(control)` is the linear equation `(A, b)` under any control. This one improves the control at one node a
  round, where that gains most:

```python
import numpy as np

from mfgarchon.alg.numerical.hjb_solvers import InnerPolicyIteration

def at_one_node(step, u, control):
    best = step.control(u)
    (A, b), (A_best, b_best) = step.equation(control), step.equation(best)
    node = np.argmax((A_best @ u.ravel() - b_best) - (A @ u.ravel() - b))
    control = control.copy()
    control[node] = best[node]
    return control

hjb_solver = HJBFDMSolver(problem, inner_solver=InnerPolicyIteration(max_iterations=1000, improve=at_one_node))
```

On a grid a control is an array of shape `(N, d, 2)`: at each node and on each axis, the rates `l` and `r` at which it moves to the
left and to the right neighbour, neither below 0. With a cost whose controls are bounded, keep its speed on each axis within
the bound, which is not checked. The speed is `sqrt(l**2 + r**2)`, or `l + r` under `"rouy_tourin"`. On the fans of a
stencil on points a control is a velocity at each point, of shape `(N, 2)`.

**Your own numerical Hamiltonian.** On each axis a step has two differences of the value function, `a` to the left and `b` to
the right, and `numerical_hamiltonian=` says which value it reads for $H(\nabla u)$ from them. The two named ones evaluate $H$
at an upwind momentum. That is monotone for an $H$ that is even in each component of the momentum and does not fall as one
grows, and another $H$ is refused. A cost whose axes are coupled has such an $H$, and Lax and Friedrichs' numerical
Hamiltonian serves it:

```python
from mfgarchon.core.hamiltonian import HamiltonianBase

A = np.array([[1.0, 0.6], [0.6, 0.8]])

class Coupled(HamiltonianBase):
    """p.A.p / 2 - m / 2"""

    def __call__(self, t, x, p, m):
        return np.einsum("...i,ij,...j->...", p, A, p) / 2 - m / 2

    def dp(self, t, x, p, m):
        return p @ A

class LaxFriedrichs:
    def __init__(self, theta):
        self.theta = theta

    def __call__(self, H, a, b):
        return H((a + b) / 2) - np.sum(self.theta * (b - a), axis=1) / 2

    def derivatives(self, H, a, b):
        slope = H.dp((a + b) / 2)
        return (slope + self.theta) / 2, (slope - self.theta) / 2

crossed = MFGProblem(
    model=Model(hamiltonian=Coupled(), volatility=0.3),
    domain=TensorProductGrid(bounds=[(0.0, 1.0)] * 2, Nx_points=[17, 17], periodic_dims=(0, 1)),
    conditions=Conditions(
        m_initial=lambda x: 1 + 0.5 * np.cos(2 * np.pi * x[0]) * np.cos(2 * np.pi * x[1]),
        u_terminal=lambda x: 0.2 * np.cos(2 * np.pi * x[0]),
        T=0.5,
    ),
    Nt=16,
)
hjb_solver = HJBFDMSolver(crossed, numerical_hamiltonian=LaxFriedrichs(theta=2.0))
result = crossed.solve(hjb_solver=hjb_solver, fp_solver=FPFDMSolver(crossed), verbose=False)
assert result.converged
```

- `a` and `b` have shape `(N, d)`, one row for each node of the grid in C order. `H(p)` is the problem's Hamiltonian at those
  nodes, at the time and the densities of the step, and `H.dp(p)` its gradient. A `theta` that varies in space is an array
  of shape `(N, d)` or `(N, 1)`, with the same value at the two ends of a periodic axis, which are one point.
- `g(H, p, p)` is `H(p)`, or the scheme solves another equation, and `derivatives` returns the pair $\partial g/\partial a$ and
  $\partial g/\partial b$. The solver tries the first when it is built, at $t = 0$, a few momenta and two uniform
  densities, and refuses a `g` that fails there. One that differs from `H` only elsewhere passes. Derivatives that are not
  exact cost steps and not accuracy, and far off they end in an error. So a `theta` that reads `a` and `b` may be held fixed
  in them.
- **That it is monotone is yours to ensure, and nothing checks it.** With $D = \sigma^2/2$ and the spacing $h$, no entry of
  $\partial g/\partial a + D/h$ and $-\partial g/\partial b + D/h$ may be negative: here `theta` is at least the largest
  $\lvert\partial H/\partial p\rvert$ in the solution, less $2D/h$. Below that a step can have no solution or several,
  and one that the solver accepts can be far off, without an error. A larger `theta` smooths more.
- For policy iteration it needs a third method, `running_cost(L, left, right)`: the cost of moving to the two neighbours at
  those rates, $\partial g/\partial a$ and $-\partial g/\partial b$. They must not be negative, so here `theta` is at least
  the largest $\lvert\partial H/\partial p\rvert$ itself. `L(velocity)` is the control cost's `lagrangian`, and a velocity is
  positive to the right, as `right - left` is.

**Your own solver of a step.** It is a function `inner_solver(step)` that returns the value function of the step's time as
an array on the grid's shape. This one takes the fixed point where Newton's method stops without a solution:

```python
def newton_or_fixed_point(step):
    u = InnerNewton()(step)
    return u if step.solved(u) else InnerFixedPoint(max_iterations=2000, relaxation=0.1)(step)

hjb_solver = HJBFDMSolver(problem, inner_solver=newton_or_fixed_point)
```

- The step's equation is `F(u) = 0`. `step.residual(u)` is `F(u)`, with the boundary conditions in it,
  `step.matrix(u)` is its derivative, and `step.guess` is where to start. The docstring of `HJBStep` lists the rest.
- On points, `F` at a wall with a slope is $\partial u/\partial n - g$, without the `1 / dt` of the other rows. Those
  nodes are `step.slope_rows`. `InnerFixedPoint` refuses such a step.
- `step.solved(u)` is the library's test of an iterate. The library applies it to what your function returns, so your
  function decides how a step is solved and not what its answer is.
- Return the last iterate where your iteration did not succeed. The step is then reported as failed, whatever solved it: a
  coupled solve records it, and does not report convergence over one.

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

A solve stops when a sweep changes $u$ and $m$ by less than `tolerance` (CONVENTIONS § *What a tolerance bounds*). Where the
Hamiltonian has a kink, as with `L1ControlCost`, that change need not fall: the best response jumps between controls that
cost the same. `stop=` takes another rule, in `problem.solve()`, `FixedPointIterator.solve()` and
`FictitiousPlayIterator.solve()`.

`Exploitability(tolerance)` stops when an agent gains at most `tolerance` by leaving the crowd for its best response. That
gain is 0 at an equilibrium, and in this game fictitious play brings it down, while the change of a sweep stays large:

```python
import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling import Exploitability, FictitiousPlayIterator
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.core.hamiltonian import L1ControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

kinked = MFGProblem(
    model=Model(
        hamiltonian=SeparableHamiltonian(L1ControlCost(0.5), coupling=lambda m: m, coupling_dm=lambda m: 1.0),
        volatility=0.3,
    ),
    domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[41], boundary_conditions=no_flux_bc(dimension=1)),
    conditions=Conditions(
        m_initial=lambda x: 1 + 0.8 * np.cos(np.pi * x[0]), u_terminal=lambda x: 0.5 * np.cos(2 * np.pi * x[0]), T=0.3
    ),
    Nt=20,
)
play = FictitiousPlayIterator(kinked, HJBFDMSolver(kinked), FPFDMSolver(kinked))
gain = Exploitability(1e-3)
result = play.solve(stop=gain)
print(result.converged, gain.values[-1])
```

- The tolerance is in the units of the value function, per unit of mass, and is not relative. Under fictitious play the gain
  falls about as $1/k$ here, so a small tolerance needs a larger `max_iterations`.
- It is an upper bound, since it averages the cost of the controls played so far. For a small tolerance a damping that
  forgets the first ones sooner, such as `DampingPolicy.fictitious_play(1.0, lambda k: 2 / (k + 2))`, needs fewer sweeps.
- It judges the density. The $u$ of the result is the damping's average of the earlier value functions;
  `sweep.change["l2distu_rel"]` is its distance from the value function at that density, and a stop can bound both.
- It needs the first sweep taken whole, as `FictitiousPlayIterator` does, a separable Hamiltonian, and the two solvers of the
  default pair on a grid, `HJBFDMSolver` and `FPFDMSolver`, with their default schemes and the problem's own walls. Anything
  else is refused. With a kink in the Hamiltonian the gain is exact up to the error of discretization, so refine the grid
  before you ask for a smaller tolerance.

A function of your own is handed each sweep as a `CoupledSweep` and returns True to stop:

```python
def the_crowd_at_the_end_has_settled(sweep):
    change = np.abs(sweep.M_map[-1] - sweep.M[-1])
    return sweep.index > 0 and sweep.solver.problem.spatial_measure().integrate(change) < 0.05


result = play.solve(stop=the_crowd_at_the_end_has_settled)
```

The result is the pair that the sweep started from, and `converged` is False where a step of that sweep's HJB or
Fokker-Planck solve failed, whatever the function says.
