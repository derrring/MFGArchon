# Writing a Part of Your Own

The library solves a game with parts that can be yours. Which one to write depends on what you want to change:

| What is yours | Where it goes | What the library checks |
|---|---|---|
| the game: a Hamiltonian, a control cost, a coupling, a volatility, a source | `Model`, `Conditions`, `MFGProblem` | that it reads a batch of points as it reads one, and a Hamiltonian's derivatives against differences of it |
| [what solves a time step](#your-own-solver-of-a-step) | `inner_solver=` of `HJBFDMSolver`, `HJBGFDMSolver` | the residual of each step |
| [a linear solve](#your-own-linear-solve) | `linear_solve=` of `InnerNewton`, `InnerPolicyIteration`, `FPFDMSolver` | the residual of each step |
| [the next control of a policy iteration](#your-own-policy-iteration) | `improve=` of `InnerPolicyIteration` | the residual of each step |
| [the numerical Hamiltonian](#your-own-numerical-hamiltonian) | `numerical_hamiltonian=` of `HJBFDMSolver` | that it is consistent, at a few momenta |
| [where a semi-Lagrangian step goes, and how it diffuses](#your-own-semi-lagrangian-step) | `step=` of `HJBSemiLagrangianSolver`, `FPSLSolver` | the shapes of the one, and that the numbers of the other solve the diffusion equation |
| [the derivatives on scattered points](#your-own-stencil) | `stencil=` of `HJBGFDMSolver` | that they are exact on polynomials |
| [when a coupled solve stops](numerical_methods.md#when-the-coupling-stops) | `stop=` of `problem.solve()` and two iterators | that the steps of the last sweep were solved |
| [a whole solver](#your-own-solver) | `hjb_solver=` and `fp_solver=` of `problem.solve()` | that both are built for the problem's grid, `T`, `Nt` and volatility, and the HJB one for its discount rate |
| [the loop over the two](#your-own-loop) | your script | nothing |

The functions of the game have their own pages: [Conventions](CONVENTIONS.md), § *Callable signatures*, and the tutorial
[Custom Hamiltonian](../../examples/tutorials/02_custom_hamiltonian.ipynb). The rest is below. Smaller parts, such as
`InnerNewton(jacobian=)` or the loops' `iteration_callback=`, are in the docstrings.

## How a part comes in

- **Pass it as an argument.** Each part below is a function, or an object with the methods that its section names. A subclass
  of a solver that overrides an inner method rests on code that changes between versions.
- **A built-in part goes in by the same argument,** by its name where it has one: `inner_solver="newton"` is
  `inner_solver=InnerNewton()`.
- **Do not write into what your part is handed.** Copy an array first.
- **Where your part solves a step of a built-in solver, the library judges the answer.** A step that it did not solve is
  reported as failed, and a coupled solve does not report convergence over one.
- **What the library cannot check is yours to ensure,** and each section says what that is.

The examples below solve this game:

```python
import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

problem = MFGProblem(
    model=Model(
        hamiltonian=SeparableHamiltonian(QuadraticControlCost(1.0), coupling=lambda m: m, coupling_dm=lambda m: 1.0),
        volatility=0.3,
    ),
    domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[41], boundary_conditions=no_flux_bc(dimension=1)),
    conditions=Conditions(
        m_initial=lambda x: 1 + 0.5 * np.cos(2 * np.pi * x[0]), u_terminal=lambda x: 0.1 * np.cos(2 * np.pi * x[0]), T=0.3
    ),
    Nt=20,
)
```

## Your own solver of a step

Each time step of the value function is a nonlinear equation. `inner_solver=` of `HJBFDMSolver` and `HJBGFDMSolver` takes a
function `inner_solver(step)` that returns the value function of the step's time, an array of the shape of `step.guess`. This
one takes the fixed point where Newton's method stops without a solution:

```python
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver, InnerFixedPoint, InnerNewton

def newton_or_fixed_point(step):
    u = InnerNewton()(step)
    return u if step.solved(u) else InnerFixedPoint(max_iterations=2000, relaxation=0.1)(step)

hjb_solver = HJBFDMSolver(problem, inner_solver=newton_or_fixed_point)
result = problem.solve(hjb_solver=hjb_solver, fp_solver=FPFDMSolver(problem), verbose=False)
assert result.converged
```

- The step's equation is `F(u) = 0`. `step.residual(u)` is `F(u)`, with the boundary conditions in it,
  `step.matrix(u)` is its derivative, and `step.guess` is where to start. The docstring of `HJBStep` lists the rest.
- On points, `F` at a wall with a slope is $\partial u/\partial n - g$, without the `1 / dt` of the other rows. Those
  nodes are `step.slope_rows`. `InnerFixedPoint` refuses such a step.
- `step.solved(u)` is the library's test of an iterate. The library applies it to what your function returns, so your
  function decides how a step is solved and not what its answer is.
- Return the last iterate where your iteration did not succeed. The step is then reported as failed, whatever solved it: a
  coupled solve records it, and does not report convergence over one.

## Your own linear solve

Newton's default is a direct solve, whose cost grows fast with the number of nodes above two
dimensions. An iterative one is a function `linear_solve(A, b, x0)` that returns an `x` near `x0` with `A x = b`:

```python
import scipy.sparse as sparse
from scipy.sparse.linalg import bicgstab

from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver, InnerNewton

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

## Your own policy iteration

At its defaults `InnerPolicyIteration` is Howard's method. Its two arguments are the two
halves of a round:

- `linear_solve(A, b, x0)` evaluates a control. `x0` is the value function of the round before, so a few sweeps from it in
  place of a solve are modified policy iteration.
- `improve(step, u, control)` returns the next control. `step.control(u)` is the minimising one at every node, and
  `step.equation(control)` is the linear equation `(A, b)` under any control. This one improves the control at one node a
  round, where that gains most:

```python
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

## Your own numerical Hamiltonian

On each axis a step has two differences of the value function, `a` to the left and `b` to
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

## Your own semi-Lagrangian step

A semi-Lagrangian step moves each node along its control, reads the value function there, and then diffuses. `step=` takes a
`SemiLagrangianStep`, whose `foot=` and `diffusion=` can be yours. This foot takes the slope halfway along the path, where
the library's takes it at the node. The diffusion is two half steps of backward Euler:

```python
from mfgarchon.alg.numerical.fp_solvers import FPSLSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBSemiLagrangianSolver, ImplicitDiffusion, SemiLagrangianStep

def halfway(at):
    h, v = 1e-4, -at.gradient()
    for _ in range(3):
        y = at.points + at.dt / 2 * v
        v = -(at.value(y + h) - at.value(y - h))[:, None] / (2 * h)
    return v, np.sum(v**2, axis=1) / 2  # the control cost of this game

two_halves = ImplicitDiffusion(solves=(0.5, 0.5), weights=(0, 0, 1))
step = SemiLagrangianStep(foot=halfway, diffusion=two_halves)
hjb_solver, fp_solver = HJBSemiLagrangianSolver(problem, step=step), FPSLSolver(problem, step=step)
result = problem.solve(hjb_solver=hjb_solver, fp_solver=fp_solver, verbose=False)
assert result.converged
```

**The foot** is called once for a step and returns a velocity for each of the `N` nodes, of shape `(N, d)`, and its cost,
`(N,)`. A node goes to `x + dt * velocity`, folded into the domain.

- `at` has the nodes `points`, the `density` there, `time`, `dt` and the `hamiltonian`. `at.value(y)` is the value function at
  any points, of shape `(K, d)`, mirrored at a wall, and `at.gradient()` its gradient at the nodes. Between the nodes each
  solver interpolates by its own `interpolation_method`, so give both the same one if your foot asks there.
- **That the velocity and the cost belong to your Hamiltonian is yours to ensure, and nothing checks it.** The cost is the
  Lagrangian of $H(t, x, p, m) - H(t, x, 0, m)$, as a rate. The solver adds $-H(t, x, 0, m)$, which holds the potential and
  the coupling.
- **Give both solvers the same step.** A coupled solve asks the foot for the velocities that move the density. By hand, give
  them to `FPSLSolver` as `drift_field=`.
- A step with a foot of yours is not cut into sub-steps. The library's own, `NodeGradientFoot`, says at which length it is.
- A foot that picks the best of a list of controls can jump between two that cost the same, and then the sweeps of a coupled
  solve can stop getting closer above the tolerance.

**The diffusion** is a name, such as `"sdirk2"`, or an `ImplicitDiffusion` of your own numbers. With $A$ the second difference
along an axis times $\sigma^2/2$, a step is $w_0 = u$, $(1 - \gamma_i\,\Delta t\,A)\,w_i = w_{i-1}$ for each of `solves`, and
$\sum_i c_i w_i$ with `weights`, which has one number more.

- Numbers that do not solve the diffusion equation are refused. Printing a scheme shows its order, and up to which length of a
  step no wave grows. A longer step is taken, and the solver warns, at most once. Beside a full volatility tensor it tries a
  sample of waves, and in 3-D it can miss one that grows.
- A scheme under which the density goes negative stops the solve. Backward Euler, the default, and `two_halves` keep it
  non-negative at every step.

## Your own stencil

`HJBGFDMSolver` solves on scattered points, and `stencil=` says how it builds the derivatives there. It takes a function that
returns their weights at every point. This one takes the parabola through the three nearest points:

```python
import warnings

from scipy.sparse import csr_matrix

from mfgarchon.alg.numerical.gfdm_components import StencilRows
from mfgarchon.alg.numerical.hjb_solvers import HJBGFDMSolver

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

nodes = np.linspace(0.0, 1.0, 41)
hjb_solver = HJBGFDMSolver(problem, collocation_points=nodes[:, None], stencil=three_points)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # the pair is not dual, and the library says so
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

## Your own solver

`problem.solve()` takes the two solvers themselves, and either can be yours. It is an object with `problem`, the problem that
it is built for, and the method `solve_hjb_system` or `solve_fp_system` of [Conventions](CONVENTIONS.md), § *Solver
method surface*. This one takes the density and the slopes at the level that a step comes from, and the noise at the
level that it goes to. So a step is one linear solve:

```python
import scipy.sparse as sparse
from scipy.sparse.linalg import splu

from mfgarchon.geometry.boundary import BCType
from mfgarchon.operators import laplacian_operator

class Upwind:
    """The Hamiltonian explicit, at the slopes that the control comes from, and the noise implicit."""

    def __init__(self, problem):
        H, walls = problem.hamiltonian_class, problem.get_boundary_conditions()
        if type(H) is not SeparableHamiltonian or type(H.control_cost) is not QuadraticControlCost:
            raise NotImplementedError("Upwind takes a separable Hamiltonian with a quadratic control cost.")
        if problem.dimension != 1 or not (walls.is_uniform and walls.bc_type is BCType.NO_FLUX):
            raise NotImplementedError("Upwind solves in one dimension, between no-flux walls.")
        if not np.isscalar(problem.volatility):
            raise NotImplementedError("Upwind takes one number for the volatility.")
        self.problem = problem

    def solve_hjb_system(self, M_density, U_terminal, U_coupling_prev):
        game, H = self.problem, self.problem.hamiltonian_class
        x, h, dt = game.geometry.meshgrid(), game.geometry.get_grid_spacing()[0], game.T / game.Nt
        laplacian = laplacian_operator(game.geometry, bc=game.get_boundary_conditions()).as_scipy_sparse()
        noise = splu((sparse.identity(len(U_terminal)) - dt * game.volatility**2 / 2 * laplacian).tocsc())
        U = np.empty_like(M_density)
        U[-1] = U_terminal
        for n in reversed(range(game.Nt)):
            slope = np.diff(U[n + 1]) / h
            left, right = np.append(0, slope).clip(0), np.append(-slope, 0).clip(0)  # how much u falls to either side
            if dt * (left + right).max() > h * H.control_cost.lambda_:
                raise ValueError("Upwind: an agent would pass the next node within a step. Take a larger Nt.")
            p = np.hypot(left, right)[:, None]  # a row for each node
            U[n] = noise.solve(U[n + 1] - dt * H(n * dt, x, p, M_density[n + 1]))
        return U

result = problem.solve(hjb_solver=Upwind(problem), fp_solver=FPFDMSolver(problem), verbose=False)
assert result.converged
```

- **The arrays hold `Nt + 1` time levels,** level 0 at $t = 0$. Step `n` of the HJB equation goes from level `n + 1` to level
  `n` and reads the density of level `n + 1`.
- **Two things arrive as keywords: `source_term`, and `discount_rate` for the HJB equation.** The library hands each over
  where the problem has one, and refuses a solver that does not name it: `Upwind` is refused for a problem with a
  `source_term_hjb=`. An HJB solver calls the source as `source_term(t, x, hjb_step=n)` at step `n`.
- **Read everything else from `problem`,** the volatility too. Only a loop that was given a `volatility=` of its own hands
  it over, by that name, and an array's `volatility_kind` with it.
- **Refuse what you do not solve.** The library does not see what you leave out of the equation, such as a kind of wall, a
  control cost or a volatility that varies. `Upwind` refuses those when it is built.
- **Raise an error at a step that you could not solve,** as `Upwind` does at one that is too long for it. The library does not
  judge the steps of a solver of your own.
- **A solver of the density** that names `potential_field`, and not `drift_field`, is handed the value function whatever the
  Hamiltonian is, and forms the drift from it by the Hamiltonian's `optimal_control`. What a solver that names both is handed
  is in [Conventions](CONVENTIONS.md), § *What the Fokker–Planck solver receives*. The class of either has one more method,
  `prescribed_density(self, level)`: None, or the flat indices of the nodes whose density a wall fixes at that time level, and
  the values there.
- **That the two halves solve one game is yours to ensure.** `Upwind` and `FPFDMSolver` do as the grid and the time step are
  refined, and are not discretely adjoint.

## Your own loop

Both solvers can be called by hand, for a damping or an order of the two halves that the library's loops do not have:

```python
hjb_solver, fp_solver = HJBFDMSolver(problem), FPFDMSolver(problem)
m_initial, u_terminal = problem.get_m_initial(), problem.get_u_terminal()
integrate = problem.spatial_measure().integrate

M = np.tile(m_initial, (problem.Nt + 1, 1))
U = np.tile(u_terminal, (problem.Nt + 1, 1))
for sweep in range(100):
    U = hjb_solver.solve_hjb_system(M, u_terminal, U)
    M_map = fp_solver.solve_fp_system(m_initial, potential_field=U)
    change = max(integrate(np.abs(new - old)) for new, old in zip(M_map, M))
    if change < 1e-6:
        break
    M = (M + M_map) / 2
assert change < 1e-6
```

**A loop of the library does more than this one.** Each item below is yours in a loop by hand, and the first is left out
without an error:

- **The sources.** A solver called by hand does not read the problem's `source_term_hjb`, `source_term_fp`,
  `nonlocal_operator` or `coupling_cost`. `compose_hjb_source(problem, M, U)` and `compose_fp_source(problem, M, U)` of
  `mfgarchon.alg.numerical.coupling.source_composition` give what goes into `source_term=`, or None. A `terminal_coupling` is
  in `problem.terminal_value(M[-1])`, which then takes the place of `u_terminal`.
- **The drift.** Pass `U` by its keyword: the second argument of `FPFDMSolver.solve_fp_system` is a velocity. For a
  Hamiltonian other than a `SeparableHamiltonian` with a `QuadraticControlCost` it refuses `potential_field=`. There, pass
  `drift_field=compute_fp_velocity_field(problem, U, M, problem.hamiltonian_class)`, from
  `mfgarchon.alg.numerical.coupling.fixed_point_utils`.
- **A step that is not solved.** A solver called by hand raises an error at one. After
  `hjb_solver.on_inner_failure = "record"` it goes on, as in a coupled solve, and `hjb_solver.inner_solve_failures()` lists
  those of its last solve.
