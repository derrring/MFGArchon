# Conventions

MFGArchon commits to one convention per question, and this page is where each one is stated. Code, docstrings and tests
cite a section of it and do not restate the rule. The history of a rule is in the issue that the section names.

Where the library does not meet a convention yet, the section says so under *Not yet met* and names the issue. **#2429**
collects these gaps.

---

## 1. The library minimises

Every cost functional in MFGArchon is **minimised**. There is no optimisation-direction parameter and no maximisation
mode. A maximisation problem is negated before it reaches the library:

```python
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian


# maximise E[ reward(X_t) ]  is stated to MFGArchon as
def reward(x):
    return -sum((xi - 0.5) ** 2 for xi in x)  # what the agents would maximise


H = SeparableHamiltonian(
    control_cost=QuadraticControlCost(lambda_=1.0),
    potential=lambda t, x: -reward(x),
)
```

---

## 2. The HJB equation, and the sign of every term in it

### The canonical equation

$$
-\,\partial_t u \;+\; \rho\,u \;+\; H(t, x, \nabla u, m) \;-\; \operatorname{tr}\!\bigl(A\,D^{2}u\bigr) \;=\; 0,
\qquad u(T, x) = g(x)
$$

$u(t,x)$ is the value function (cost-to-go), $H$ is the **Hamiltonian** and not the running cost, $g$ is the terminal
cost, $\rho$ is the discount rate of § *The discount*, 0 unless the model has one, and $A$ is the second-order
coefficient of § *Volatility and diffusion*. In one dimension with a scalar volatility the last term is
$\tfrac{\sigma^{2}}{2}\,\partial_{xx}u$. Solver residuals are assembled in this arrangement.

### One rule fixes every sign

> **A positive value of any term makes that state more expensive.**

$$
H(t, x, p, m) \;=\; H_{\text{control}}(t, x, p) \;-\; V(t, x) \;-\; f(m)
$$

so, with the data on the right-hand side and $S$ the source,

$$
-\,\partial_t u \;+\; \rho\,u \;+\; H_{\text{control}} \;-\; \operatorname{tr}\!\bigl(A\,D^{2}u\bigr)
\;=\; V \;+\; f \;+\; S .
$$

A large potential $V$, a crowded coupling $f$ and a positive source $S$ each raise $u$, as the terminal cost $g$ does.

- **$V$ is a cost.** Agents avoid large $V$. An attractive well is a *negative* potential.
- **$f(m)$ is a congestion cost.** Agents avoid crowds where $f$ increases in $m$, and
  $\partial H / \partial m = -f'(m)$. It is a function of the density alone. An $x$-dependent interaction goes through
  $V$ or through `source_term_hjb`.
- **`source_term_hjb` is $S$**, with the sign above.
- **`state_penalty` is a soft wall**, a cost composed into $V$ as `V + state_penalty_scale * state_penalty`. Both are read
  once, at construction.

The FP drift does not move with these signs: $\alpha^* = -D_pH$ depends on the control part alone.

### The Hamiltonian is where the sign lives

`SeparableHamiltonian.__call__` returns the full combination above, and no solver keeps a sign of its own for a part of
it: without a discount, a constant $c$ added to $V$ moves $u(0)$ by $+cT$ in every solver that reads the problem's $H$.

- **FDM, GFDM, the weak-form family and `NetworkHJBSolver`** add $H$ whole.
- **HJB semi-Lagrangian** adds the running cost at the optimal control, $p \cdot \partial_p H - H$, from the same object.
  A foot of your own (`step=`) gives the cost of its control, and the solver adds the rest, $-H(t, x, 0, m)$.
  `diffusion_method='canonical_cs'` has the quadratic cost written into its objective, so it takes only a
  `SeparableHamiltonian` with a `QuadraticControlCost`.
- **HJB-GFDM on a stencil with fans,** such as `PositiveLaplacianWithAdvectionFans()`, adds $H$ at $p = 0$ and the
  control cost, from the same object.
- **`NetworkPolicyIterationHJBSolver`** computes the built-in quadratic control cost itself and refuses a custom
  Hamiltonian.
- **On a network,** a custom `hamiltonian_func` is the whole $H$, with these signs. `node_potential_func` or
  `node_interaction_func` beside it raises.

### Lasry–Lions monotonicity is a condition on $f$, never on $H$

$$
\int \bigl(f(x, m_1) - f(x, m_2)\bigr)\,\mathrm{d}(m_1 - m_2)(x) \;\ge\; 0
$$

$f$ sits inside $H$ with a minus sign, so the same condition read off $H$ has the opposite sign.

An aggregating (crowd-seeking) model violates the condition and is legitimate. Uniqueness is not claimed for it, and the
library does not check the condition either way.

### The discount

`Model(discount_rate=)` is $\rho$, a number or a function of $t$ and $x$: what an agent pays at $s$ counts at $t$ with
the factor $\exp\bigl(-\int_t^s \rho(r, X_r)\,\mathrm{d}r\bigr)$, and so does the terminal cost.

- **$u(t, \cdot)$ is worth what it is at $t$**, not at 0. So $u(T, \cdot) = g$, and the control stays
  $\alpha^* = -D_pH$.
- **Nobody leaves the game.** The Fokker–Planck equation has no term for $\rho$. A rate at which agents leave would take
  the same term in the HJB equation and would take mass away as well: that is another model.
- **HJB step $n$ discounts $u^{n+1}$, with $\rho$ at $t_n$:** it multiplies it by $1 - \Delta t\,\rho(t_n, x)$, and is
  else the step without a discount. So HJB-FDM and FP-FDM stay one discrete game at their default schemes: for $\rho$ of
  $t$, the value function at 0, summed over the crowd, is the cost of the crowd that the FP steps move, what step $n$
  pays counted with $\prod_{k<n} (1 - \Delta t\,\rho(t_k))$. For $\rho$ of $x$ the discount is along each agent's path,
  and no such weight exists.
- **The step's own condition is $\Delta t \max \rho < 1$,** since the factor has to be positive. A longer step is
  refused, with the `Nt` that the largest rate read needs. It bounds the step and not the rate. A negative
  rate is always taken. `NetworkHJBSolver` has no such step: it integrates the nodes' equations with the term $\rho\,u$.
- **The Lasry–Lions argument for at most one equilibrium** holds where $\rho$ depends on $t$ alone. Where it varies in
  $x$ the argument keeps the term $\int \rho\,(u_1 - u_2)\,\mathrm{d}(m_1 - m_2)$, which has no sign, and the library
  claims nothing.
- **A solver that reads the rate names it,** as the parameter `discount_rate=None` of its `solve_hjb_system`, and any
  other is refused for a problem with a rate. None is the rate of the problem that the solver was built for. Of the
  library's solvers, all but `HJBSemiLagrangianSolver` read it.
- **A coupling loop and its HJB solver have one rate:** the loop hands it over where its problem has one. It refuses a
  solver whose own problem has another rate, or has one where the other has none. Two numbers are compared by value, and
  two functions are one rate only as one object.

### The source term

- **`source_term_hjb(t, x, v, m)` is handed one level of the density**, the step's $m^{n+1}$ (§ *The density the HJB step
  reads*), not the trajectory.
- **A term in $u$ can be a source that names `v`,** such as `lambda t, x, v, m: -rho * v`. It reads the previous sweep's
  $u$, so it is right at the fixed point of a coupled solve, which takes more sweeps for it. The `solve()` of an HJB
  solver on its own refuses it.
- **An HJB solver that cannot add a source raises `NotImplementedError`.** These are the two network solvers.
- **A coupling that depends on $p$ does not go through the source.** The FP drift comes from $D_pH$, and a $p$-dependence
  that the Hamiltonian does not see cannot appear in it.
- **For an interaction energy $F[m]$ the source is $S = +\,\delta F/\delta m$.** `create_lions_source(F, ...)` returns it.
- **`Model(coupling_cost=...)` is that source, bound by the library.** It takes `InteractionCost(kernel)`,
  `PotentialCost(V)` or their sum, and is added to the Hamiltonian's own $f$ and to `source_term_hjb`.
- **The coupled solve adds these, and a solver called on its own does not.** `solve_hjb_system` and `solve_fp_system` read
  none of the problem's `source_term_hjb`, `source_term_fp` and `coupling_cost`, and most do not say so. Pass the source to the
  solver, as `source_term=` where it takes one.
- **`Model(terminal_coupling=...)` is its terminal counterpart $G$**, with the same specifications. The terminal condition
  is then $u(T, x) = g(x) + \delta G/\delta m$ at $m(T, \cdot)$, and `problem.terminal_value(m_T, binding=...)` is its
  owner.

Who binds the last two:

| the domain | bound by | refused by name |
|---|---|---|
| a `TensorProductGrid` | the problem: `problem.coupling_energy`, `problem.terminal_energy` | a weak-form HJB solver; `terminal_coupling` in `MultiPopulationIterator` |
| off a grid | HJB-FEM of order 1, on its dofs with the mesh's measure | HJB-FEM of order 2, the meshless Galerkin solver, and any solver or loop that binds none |
| a network | nobody | both, when the problem is built |

HJB-GFDM reads $\delta F/\delta m$ at its collocation points: $V(x)$, or the grid's quadrature applied at $x$.

### Worked example — 1-D LQ Riccati

Terminal cost $u(T,x) = \tfrac12 (x - x_c)^2$, $H = \tfrac12|\nabla u|^2$, $\sigma = 0$, no coupling, no potential, no
source. Substituting $u(t,x) = P(t)(x-x_c)^2$ (**not** $\tfrac12 P(t)(x-x_c)^2$, which has another Riccati equation) into
the canonical equation:

$$
P'(t) = 2P(t)^2, \qquad P(T) = 0.5,
\qquad\text{so}\qquad P(t) = \frac{1}{4 - 2t} \ \text{ at } T = 1 .
$$

| quantity | value |
|---|---|
| $P(T)$ | 0.5 |
| $P(0)$ | 0.25 |
| $u(0)/u(T)$ at an off-centre probe | **0.5** |

**Probe off-centre.** At $x = x_c$, $u \equiv 0$ for all $t$, so a centred probe cannot tell a correct solver from a
broken one.

### Backward-sweep direction — and its hypothesis

**With $V = f = S = 0$, $\sigma = 0$ and $\rho = 0$**, $\partial_t u = H_{\text{control}} \ge 0$, so $u_n \le u_{n+1}$,
strictly where $|\nabla u| > 0$. A positive $V$, $f$ or $S$, diffusion against a convex terminal cost, or a discount, can
reverse it. Do not use this direction as an acceptance criterion outside those hypotheses.

### The density the HJB step reads

**HJB step $n$ reads the density $m^{n+1}$.** Step $n$ computes $u^n$ from $u^{n+1}$, for $n = N_t - 1, \dots, 0$, and
$m^{n+1}$ is the level that the FP step from $t_n$ to $t_{n+1}$ solves for. Every density in step $n$ is that one: the
Hamiltonian's and the coupling's, `cross_density`, a volatility's, and that of a source the library composes. The velocity
of that FP step, as `compute_fp_velocity_field` builds it, reads it too.

**Why:** the FP step is implicit, so with this level the difference of two discrete solutions with the same data satisfies
the discrete Lasry–Lions identity, and a monotone coupling gives the discrete pair at most one solution. With $m^n$ the
identity keeps a term with no sign.

The owner is `density_the_hjb_step_reads(M, n)` in `mfgarchon/alg/numerical/hjb_solvers/base_hjb.py`. An HJB solver
written outside the library calls it to be paired with the library's FP solvers.

- **Every stage of a multi-stage or adaptive step reads the step's $m^{n+1}$.** So the coupling enters at first order in
  time whatever the order of the stages.
- **The time a source is called at is the solver's:** $t_n$ for FDM, GFDM and the weak-form
  family, the later end of the step or sub-step for the semi-Lagrangian solver. The $u$ of the other regimes or nodes in
  a composed source is read at the level that time rounds to, so it differs between solvers by up to one level.
- **A `source_term` handed straight to an HJB solver** is called with `(t, x)`.
- **FP-FDM reads a volatility $\sigma(t, x, m)$ at $m^{n+1}$ too:** its step solves for the density that $\sigma$ reads. With a
  callable `drift_field`, whose step is split, that is the density after the diffusion half, before the advection and the
  source. The step has one solution where the advection is upwind, $\sigma$ is continuous and reads $m$ at its own node, and
  $\sigma^2 m$ does not fall as $m$ grows. Where it falls, the density's equation is a backward diffusion: the answer moves
  with the grid and the time step, and a solver warns of it at most once. A step for which no solution is found raises, and
  in a coupled solve the result is not converged.
- **A tensor $\Sigma(t, x, m)$** in FP-FDM is stepped by forward Euler, whose every term reads $m^n$. Its step limit counts that
  $\Sigma$ reads $m$. A step past the limit is taken, and a solver warns of it at most once.

*Not yet met (#3224): the FP half's own reads.* An FP solver that evaluates a coefficient with a density reads the one it
holds when its step starts, $m^n$: a volatility that reads $m$, in the particle solver; a `drift_field(t, x, m)` that reads
it, in FP-FDM and the particle solver; the `optimal_control` that FVM, the particle solver, the weak-form family and the network solver evaluate
themselves. A density-dependent `source_term_fp` reads the previous sweep's density at the level its `t` rounds to.

---

## 3. Hamiltonian and Lagrangian

### Duality

$$
H(t, x, p, m) \;=\; \sup_{\alpha}\,\bigl\{\, -\,p \cdot \alpha \;-\; L(t, x, \alpha, m) \,\bigr\}
$$

with the **minus** sign on $p \cdot \alpha$. With it, for **every** $L$ whose maximiser is unique,

$$
\alpha^{*}(t, x, p, m) \;=\; -\,D_p H(t, x, p, m),
$$

and the library computes the feedback from this identity throughout. `legendre_transform` means this formula.

**The control and the drift.** In this formula the control is the drift itself, $b = \alpha$. For dynamics
$b(t, x, \alpha, m)$, a wind beside the agent's own speed or a control with fewer components than $x$, write your own
Hamiltonian $H = \sup_\alpha\{-p\cdot b - L\}$. Then $-D_p H$ is the drift at the optimal control and not the control, and
so is what `optimal_control` returns. The Fokker–Planck equation needs the drift alone. With a wind $H$ is not even in each
component of $p$, which `HJBFDMSolver`'s default scheme needs (§ *The control set*).

With $b = \alpha$, `optimal_control` returns the maximiser $\alpha^*$; `LagrangianBase.conjugate_argmax` returns $\partial H/\partial p$, the
**negated** maximiser.

The plain convex conjugate $L^{*}(p) = \sup_\alpha\{p\cdot\alpha - L(\alpha)\}$ is another function:
$H(p) = L^{*}(-p)$. The two agree where $L$ is even in $\alpha$, as every control cost the library ships is, and differ
as soon as $L$ has an odd term such as $b\cdot\alpha$.

### The separable case

For $L(t,x,\alpha,m) = \ell(\alpha) + V(t,x) + f(m)$ with $\ell$ convex,

$$
H(t,x,p,m) \;=\; \ell^{*}(-p) \;-\; V(t,x) \;-\; f(m),
$$

and for $\ell(\alpha) = \tfrac{\lambda}{2}|\alpha|^{2}$ this is $H_{\text{control}} = |p|^{2}/(2\lambda)$ with
$\alpha^{*} = -p/\lambda$.

**"As the library ships it".** A Hamiltonian is as the library ships it when it is a `SeparableHamiltonian` or a
`QuadraticMFGHamiltonian` of that class exactly, its control cost is of a class the library ships, exactly, and neither
instance holds an attribute that its class also defines. A cost wrapped by `regularize()` is judged by the cost inside. A
subclass is not as shipped, whatever its methods return, because the library cannot tell. Only there does a control cost,
or a Lagrangian built on it, stand for the Hamiltonian. So these take nothing else, and refuse it by name:

- every solver that writes the drift as $-c\,\nabla u$ (§ *One drift, one owner*);
- HJB semi-Lagrangian's `canonical_cs`, and its path for a non-smooth cost;
- HJB-GFDM on a stencil with fans, `PositiveLaplacianWithAdvectionFans()` or a caller's.

HJB-FDM's `inner_solver='policy_iteration'` takes any control cost, on a Hamiltonian of one of the two classes exactly: it
reads the cost's `lagrangian`, and a step fails where that is not the Hamiltonian's.

`MFGProblem.lagrangian_class` is `None` for a separable problem whose Hamiltonian is not as shipped.

**A problem described by a Lagrangian solves the Hamiltonian that the library builds from it.** It takes one in the
components= form, `MFGComponents(lagrangian=...)`. The Hamiltonian is the `SeparableHamiltonian` on a `SeparableLagrangian`'s
control cost, potential and coupling, and `DualHamiltonian(L)` for any other `LagrangianBase`. A `SeparableLagrangian`
subclass is refused when the class is created, since none of its own methods would be read, and so is a `LagrangianBase`
subclass that defines `legendre_transform`.

### After the build, every object a problem holds refuses writes

A write after the build would reach some routes and not others, so it is refused. When `MFGProblem` is built, each of these
refuses every attribute write and delete, by name, with a `TypeError`, or a `NotImplementedError` for an assignment on the
problem or its components:

- the components, and the Hamiltonian and the Lagrangian with what they hold;
- the geometry with its boundary conditions, `set_boundary_conditions` and `mark_region` included;
- every list, dict or set among them, which stays an instance of its type.

**To change anything, build a new object and a new problem from it.** A grid that built one problem takes no other
boundary conditions afterwards: build a new grid. A `SeparableHamiltonian`, `QuadraticMFGHamiltonian`,
`SeparableLagrangian` or `DualHamiltonian`, of that class exactly, refuses writes from its own construction on.

- **The objects are your own, not copies**, except the components and the arrays. Once a problem is built
  from `Model(hamiltonian=H, ...)`, assigning to an attribute of `H.control_cost` is refused.
- **Arrays are copied, and the copy is read-only.** Writing your array afterwards changes nothing in the problem, and
  `problem.m_initial *= 2` raises numpy's `ValueError`. The copies double the memory of the arrays you pass while you
  keep yours. A sparse matrix's copy sums duplicate entries and sorts the indices.
- **A copy, a deepcopy or a pickle of a held object accepts writes** until a problem holds it. A copy of a built problem
  holds its parts as the problem does.
- **`type(obj) is C` can become False** for a held object of a library class `C`; `isinstance(obj, C)` stays True.
- **The build refuses what it cannot hold this way**, by name: a mutable container that is not a list, dict or set of that
  type exactly, such as a `deque` or an `OrderedDict`; and, among the library's own classes, a pydantic model, a dataclass
  whose `__eq__` compares classes, and a class with `__new__` such as `MFGLogger`.

**What is not refused:**

- a write made past the class, such as `object.__setattr__`, an item of `vars(obj)` or `list.append(held, x)`, and a write
  to a class itself;
- what your callable reads from outside, such as a global or a closure variable, which is read again at each call;
- an object of a class of your own that has no library base, such as your own dataclass, and what it holds. Your subclass of
  a Hamiltonian, Lagrangian, control-cost or geometry class does refuse;
- a problem restored by a subclass's `__setstate__` that does not call `super().__setstate__(state)`.

*Not yet met (#3021):* an assignment to what a solver or an iterator holds, its `problem` among them, is not refused, and
a route built before it does not read it again.

### The control set

A control cost is a running cost $\ell$ and the set $A \subset \mathbb{R}^d$ the control is taken from:

$$
H_{\text{control}}(p) \;=\; \sup_{\alpha \in A}\{-p\cdot\alpha - \ell(\alpha)\}.
$$

$A$ is part of the model, as $\ell$ is. The costs the library ships hold these two:

| cost | $\ell(\alpha)$ | $A$ |
|---|---|---|
| `QuadraticControlCost(lambda_)` | $\tfrac{\lambda}{2}\lvert\alpha\rvert^2$ | $\mathbb{R}^d$ |
| `BoundedControlCost(lambda_, max_control=a)` | $\tfrac{\lambda}{2}\lvert\alpha\rvert^2$ | the box $[-a, a]^d$ |
| `L1ControlCost(lambda_)` | $\lambda\sum_i\lvert\alpha_i\rvert$ | the box $[-1, 1]^d$ |

**A box bounds each component on its own.** In one dimension that is a limit on the speed. In $d$ dimensions the
Euclidean speed reaches $\sqrt{d}\,a$ along a diagonal. A limit on the Euclidean speed is another model, the ball.

**Another set is a cost of your own.** With $\ell(\alpha) = \tfrac{\lambda}{2}\lvert\alpha\rvert^2$ and $A$ closed and
convex, every method follows from the projection $P_A$, the nearest point of $A$:

$$
\alpha^*(p) = P_A(-p/\lambda), \qquad \frac{\partial H_{\text{control}}}{\partial p} = -\alpha^*, \qquad
\mathrm{prox}_{\tau\ell}(z) = P_A\!\left(\frac{z}{1 + \tau\lambda}\right).
$$

A limit on the Euclidean speed, on the default route:

```python
import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core.hamiltonian import ControlCostBase, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc


class SpeedLimit(ControlCostBase):
    """The quadratic cost on the ball |alpha| <= radius."""

    def __init__(self, lambda_, radius):
        super().__init__(lambda_=lambda_)
        self.radius = radius

    def project(self, z):
        speed = np.linalg.norm(z, axis=-1, keepdims=True)
        return z * self.radius / np.maximum(speed, self.radius)

    def optimal_control(self, p):
        return self.project(-np.asarray(p, dtype=float) / self.lambda_)

    def dp(self, p):
        return -self.optimal_control(p)

    def lagrangian(self, alpha):
        return 0.5 * self.lambda_ * np.sum(np.asarray(alpha) ** 2, axis=-1)

    def evaluate(self, p):
        alpha = self.optimal_control(p)
        return -np.sum(p * alpha, axis=-1) - self.lagrangian(alpha)

    def proximal(self, tau, z):
        return self.project(np.asarray(z, dtype=float) / (1 + tau * self.lambda_))

    def effective_domain(self):
        return (-self.radius, self.radius)


grid = TensorProductGrid(bounds=[(0.0, 1.0)] * 2, Nx_points=[15, 15], boundary_conditions=no_flux_bc(dimension=2))
cost = SpeedLimit(lambda_=1.0, radius=0.5)
problem = MFGProblem(
    model=Model(hamiltonian=SeparableHamiltonian(cost), volatility=0.3),
    domain=grid,
    conditions=Conditions(
        m_initial=lambda x: 1.0 + 0.5 * np.cos(np.pi * x[0]) * np.cos(np.pi * x[1]),
        u_terminal=lambda x: 4.0 * ((x[0] - 0.8) ** 2 + (x[1] - 0.8) ** 2),
        T=0.5,
    ),
    Nt=8,
)
result = problem.solve(verbose=False)
assert result.converged
```

- **`effective_domain()` holds one interval, the same for every component,** so it states a box. For another set, return
  the interval of the smallest such box that contains it. That box is larger than $A$: a supremum over it is too large.
- **The default scheme needs $H$ even in each component of $p$.** A set that each reflection $\alpha_i \mapsto -\alpha_i$
  maps to itself gives that, such as a box or a ball centred at 0. A tilted ellipse, or a box $[-a, b]$ with
  $a \neq b$, does not. `HJBFDMSolver` tries $H$ at a few momenta when it is built and refuses one that fails there; an
  asymmetry that shows only at other momenta passes, however large.
- **The other schemes take fewer costs.** The semi-Lagrangian pair and `FDM_CENTERED` take `QuadraticControlCost` only.
  So do finite volumes, except that in one dimension they also take a cost whose `is_smooth()` returns `False`, as the
  two bounded ones do. A semi-Lagrangian pair whose `step=` has a foot of your own takes every cost.
- **A set that depends on $t$, $x$ or $m$** is a Hamiltonian of your own: a control cost is handed $p$ alone.

### A Lagrangian's numerical Legendre step

A `LagrangianBase` subclass gives the library its $H$ in one of two ways:

- **The closed form.** Override `conjugate_argmax`, which returns $\partial H/\partial p$. A closed `proximal` is a second
  override of its own.
- **The declaration.** Set `convex_in_alpha = True`, on the class or on an instance. The default `conjugate_argmax` and
  `proximal` then run a local search over $\alpha$, in `control_bounds()`, or in the box $(-10, 10)$ per component where
  that returns `None`.

**A solve on a grid needs two closed forms that also read a batch:** `conjugate_argmax`, and
`evaluate_hamiltonian(t, x, p, m)`, which returns $H$ with one value per row. The declaration does not serve such a
solve, since its search reads one point.

For an $L$ convex in $\alpha$ every local maximum of $-p\cdot\alpha - L$ is the supremum. For another $L$ the search can
stop at a lower one, so without the declaration it is refused, with a `TypeError` that names both ways. **The library does
not check the declaration: a false one is its author's.**

- A `p` of two or more dimensions is refused at the step, and `DualHamiltonian` declares `reads_a_batch` False.
- A maximiser on the edge of the fallback box is refused, since that box is not the control set.
- In $d \geq 2$ the search can stop without converging at a kink of a convex $L$, and raises `ConvergenceError`.

### One drift, one owner

The Fokker–Planck drift has one owner, the Hamiltonian's control cost, and no solver keeps a copy of it. A solver that
advects with $-c\,\nabla u$ reads $c$ from `fp_drift_coefficient(problem)`. FVM, the weak-form family and, for a separable
$H$, the particle solver evaluate `H.optimal_control` on their own basis.

`fp_drift_coefficient` returns $1/\lambda$ for a Hamiltonian and a `QuadraticControlCost` as the library ships them
(§ *The separable case*). For anything else it raises and says why: $-c\,\nabla u$ does not stand for a control that is
not quadratic, and a subclass or a wrapper is not certified whatever it returns. Replacing a method of a library class at
run time is not supported.

### What optimal_control and dp return

| method | at a point | on a batch of $N$ |
|---|---|---|
| `optimal_control`, `dp` | $p$'s shape, $(d,)$ | $p$'s shape, $(N, d)$ |
| `__call__`, `dm` | $()$ | $(N,)$ |

A return of `optimal_control` or `dp` in any other shape is refused at every read, naming the reader, the method and the
shapes (`checked_control` in `core/hamiltonian.py`). A return of `__call__` is refused in the same way at every read of a
solver on a grid, a mesh or a point cloud, and when the problem is built (`checked_value`). `dm` is checked when the problem
is built, at a few points.

### What construction compares

The HJB solvers read a Hamiltonian's `__call__` and `dp`, and the FP solvers its `optimal_control`. **That these methods
describe one Hamiltonian is the responsibility of whoever writes the class**, and so is that a read of a batch gives each
row what that row's own read gives.

- **In a direct subclass of `HamiltonianBase`,** a `dp` or a `dm` that is not overridden is a difference of `__call__`, and an
  `optimal_control` that is not overridden is $-$`dp`, your own `dp` where you wrote one.
- **A subclass of `SeparableHamiltonian`, `CongestionHamiltonian` or `DualHamiltonian` inherits `dp` and `optimal_control`** from
  its control cost or its Lagrangian. If it redefines `__call__` it must redefine both, and `dm` where the density term changes.
  A cap written in `__call__` alone solves another problem, with no error where the cap binds at large $\lvert p\rvert$ only.

The same holds for a control cost: its `evaluate`, `dp`, `optimal_control`, `lagrangian` and `proximal`
describe one cost, and `regularize` reads `proximal`.

Building a problem on a grid compares them at a few points, and refuses what shows there:

- **The methods with each other** (`validate_hamiltonian_consistency`): `dp` and `dm` with central differences of
  `__call__`, and `optimal_control` with $-\partial H/\partial p$. A relative gap above $10^{-2}$ that rounding cannot
  explain is refused.
- **The batch with the points** (`refuse_a_hamiltonian_whose_reads_disagree`): `evaluate_H`, `evaluate_dp` and
  `evaluate_optimal_control`, which the solvers call, with the method at each row alone. For `evaluate_H` a difference
  beyond rounding is refused; for the other two, one beyond the rounding that differencing $H$ leaves.
- **The soft wall** (`validate_composed_wall`): `__call__` with the wall, less `__call__` without it, must be the wall. So a
  `__call__` written without the potential is refused where the wall is not zero.

**What the comparison cannot settle is a `UserWarning`, and the problem is built:** a relative gap between $10^{-4}$ and
$10^{-2}$, a larger one that rounding may explain since $V$ or $f$ is large, a kink at one of the points, a method that
raises or is not finite at some of them. Where $V$ or $f$ is so large that differences of $H$ hold no digit of the
derivative, a wrong one passes without a warning.

The points are the node nearest the centre, the ends of the axes through it and a few nodes between, at $t = 0$, $T/2$ and
$T$, two values of $m$, and three of $p$ whose components have both signs and stay below about 1.4 in size in 1-D.
**Passing says nothing about any other point:** a control clipped only at $|p| > 2$ passes. Test your own Hamiltonian at
the momenta that your problem reaches.

On a network nothing is compared. A problem there takes a `NetworkHamiltonian` and refuses any other Hamiltonian, a
subclass of it included.

### What construction refuses as non-finite

A NaN or an infinity that you give the problem is refused by name where it enters.

- **Scalars and arrays, whole:** $T$, `m_initial`, `u_terminal`, a volatility, `state_penalty_scale`.
- **What an object holds, when the object is built:** a control cost's `lambda_` and `max_control` ($+\infty$ there means no
  bound), `coupling_coefficient`, a kernel's parameters (an infinite scale or softening is accepted), and the constants of a
  boundary segment that its type reads. A `NO_FLUX` segment's value is not read.
- **Callables, at a few points:** each source and coefficient is evaluated as the first sweep evaluates it, with the
  initial density as `m` and the terminal value as `v`, at the interior nodes among those above, at a few nodes of the
  problem's own time grid. `terminal_coupling` is evaluated at every node, at $T$. A `None` returned by a potential, a
  density term, `source_term_fp`, the soft wall or a coupling cost counts as non-finite.
- **A Hamiltonian's own `__call__`, at one state:** $t = 0$, the node nearest the centre, $p = 0$.

**A callable that is finite there and not elsewhere passes**, and the solve decides (next section). So does a non-finite `dp`
or `optimal_control`, wherever it is. These are not evaluated at construction: a `source_term_fp` that takes `v`; any callable
on an implicit domain; the sources, the coefficients and `coupling_cost` on a grid with an axis of 2 nodes, which has no
interior node; with $N_t = 1$, the sources and `coupling_cost`; on a network, a function of $p$ or $m$.

### What the solve refuses as non-finite

A solver that reads a non-finite value raises at the step whose result the value reaches, and names the value and where it
was read. The error is `NonFiniteReadError`, a `ValueError`, from one owner, `refuse_a_non_finite_read`
(`mfgarchon.utils.non_finite_read`):

```text
{solver}: {name} is non-finite where it reads it: {bad} of {n} values, the first {value}, at {where} (#2975)
```

A value that a step reads and discards is not judged, such as the row of a Dirichlet node, which its condition overwrites.
A NaN multiplied by 0 is a NaN and is judged.

| where | what is named |
|---|---|
| every `solve_hjb_system` and `solve_fp_system`, before any work | `U_terminal`; `M_initial` |
| HJB-FDM's time step, when it fails | the first non-finite read at the step's start, in this order: $u$, the volatility, the soft wall and the potentials, the densities, the Hamiltonian's value, the sources |
| HJB-FDM's matrix | a non-finite `dp`, or an entry of the matrix that `jacobian=` returned |
| the Newton step of HJB-FEM and of the meshless Galerkin solver | a non-finite `dp` at $p = 0$, where its first correction reads it at every node |
| HJB-FDM with `constraint=` | the obstacle, where a projection reads it. $\mp\infty$ on the side where it does not bind is allowed |
| FP-FDM's and FP-FVM's time step | the drift, the potential field, the volatility or the source, whichever made the result non-finite |
| FP semi-Lagrangian's time step | the source, or the density $M$ that the step gave |
| FP-FVM's sub-step count; the CFL number of HJB semi-Lagrangian | the face velocity; `dp` |
| the network FP | the value field, or the rate read from it |
| anywhere | a boundary value or a Robin coefficient; a per-solve `volatility=` |

**`dp` where $H$ has a kink or a power:** a formula that divides 0 by 0 at $p = 0$, such as $p/\lvert p\rvert^{1/2}$ for
$H = \lvert p\rvert^{3/2}/1.5$, is refused at the first node where a step's matrix reads it at $p = 0$. Return its value
there, or leave `dp` out, and the library differences $H$.

**Limits.** A Hamiltonian that is finite at a time step's start and not at a later iterate is reported as a failed step
and not named. So is a read that a naming cannot repeat, such as a callable that raises on it. In 1-D, below a step of
HJB-FDM that failed and was recorded, the naming reads the terms at $u = 0$ and not at the start, which the failed step can
leave at any size. A step whose Hamiltonian is finite at $p = 0$ and not elsewhere is recorded there and not named.

*Not yet met (#2976, #2993):* beyond what the table gives them, FP semi-Lagrangian, the particle FP, the weak-form family,
GFDM, the network HJB solvers and HJB semi-Lagrangian do not name the input that was non-finite. The value comes
back in the solution, or the solve raises something else, such as a failed CFL condition.

### What the Fokker–Planck solver receives

**The drift is the $b$ of $\mathrm{d}X_t = b\,\mathrm{d}t + \Sigma\,\mathrm{d}W_t$**, the velocity in
$\partial_t m + \nabla\cdot(b\,m) = \dots$ A solver takes it as `drift_field`, or forms it from the value function:

- **`potential_field` carries the value function $u$.** For a smooth separable $H$ the coupling passes `potential_field=U`
  and the solver forms the drift: $-c\,\nabla u$ in FP-FDM and the semi-Lagrangian solver, `optimal_control` in FVM, the
  particle solver and the weak-form family.
- **`drift_field` carries the drift**, in every solver that has it. For a non-smooth or non-separable $H$ the coupling
  computes it from `optimal_control` and passes it to FP-FDM, or to FVM in one dimension. In $d \geq 2$ FVM reads
  node values, `(Nt + 1, *grid_shape, d)`, and refuses the coupling's velocity (#2333). Beside the library's other
  solvers, which are handed $u$, the coupling refuses such an $H$.

**The velocity is at faces.** Its shape is `(Nt + 1, N - 1)` on a 1-D grid of `N` nodes between walls, and
`(Nt + 1, d, *grid_shape)` in $d \geq 2$, component $i$ at the face between a node and the next along axis $i$, and 0 at the
last node of an axis that ends at a wall. `compute_fp_velocity_field` builds it: at a face the normal component of $p$ is
the difference across the face, each other component the mean of the two nodes' central differences, and $m$ the mean of
the two nodes. The transverse components are of second order where the axis has three nodes or more. Whatever the values,
the flux form conserves mass between no-flux walls and on a periodic grid. A grid periodic on some axes only is refused, and
so is a 1-D periodic grid whose last node is not node 0 again.

**A velocity of your own, in 1-D.** Average node values to the faces before you hand them to FP-FDM. It also accepts the shape
`(Nt + 1, N)`, and reads entry $i$ as the face between nodes $i$ and $i + 1$. FVM reads that shape as node values.

**FP-FDM refuses a `potential_field`, a `drift_field` or an `M_initial` of any other shape**, the number of time levels
included. A `drift_field` that is a function returns node values, `(d, *grid_shape)`; in 1-D `(N,)` or a number too.

**A separable $H$ that is not as the library ships it** is never driven by $-c\,\nabla u$. A solver that evaluates
`optimal_control` takes it. FP-FDM takes it as a velocity, on a tensor grid that is periodic on every axis or on none, with
`NO_FLUX` (a shared `NEUMANN(0)` is one), `DIRICHLET`, `FLUX` or `ROBIN` walls, one population above 1-D, with `divergence_upwind` and
a volatility that is not a full tensor. Every other route refuses it and says what was run.

**The solvers that evaluate `optimal_control` themselves** hand it the time $t_n$ of the step's start, $u^n$ and the density
they hold there, in these shapes, with $d$ the dimension and $N$ the points:

| solver | `x` | `p` | `m` |
|---|---|---|---|
| FEM | a tuple of $d$ arrays, each (elements, quadrature points) | ($d$, elements, quadrature points) | (elements, quadrature points) |
| meshless Galerkin | a tuple of $d$ arrays, each $(N,)$, the nodes | $(N, d)$ | $(N,)$ |
| particle, $d = 1$ | a tuple of one array, $(N,)$, the particles | $(N,)$ | $(N,)$ |
| particle, $d \ge 2$ | a tuple of $d$ arrays, each $(N,)$ | $(N, d)$ | $(N,)$ |
| FVM | a tuple of $d$ arrays, the faces along one axis | one value per face | one value per face |
| network | the node's index | $u$ at every node, $(n,)$ | $(n,)$ |

- **FVM** refuses walls that are not one uniform condition, Dirichlet walls, a volatility that is not one constant and,
  where it is handed $u$, a control cost that is not quadratic.
- **The particle solver, FEM and the meshless Galerkin solver** refuse a control cost that is not quadratic.
- **The meshless HJB solver** with `streamline_diffusion_scale > 0` forms $-c\,\nabla u$ and refuses an $H$ not as shipped.

*Not yet met (#2429): one form for `x`, `p` and `m` across these solvers.* A control written for one solver's shapes can
read wrong values on another's, and is refused only where its return has another shape than $p$.

**The particle solver** takes `drift_field` as a function or as its values at the nodes, `(Nt + 1, *grid_shape, d)`, in 1-D
too: `(Nt + 1, N)` is the shape of a value function, and is refused under this name. **`FPSLSolver`** takes the values at the
nodes in that shape, row $n$ for the step from $t_n$. Where the foot of its `step=` is yours, the coupling asks the foot for
the drift at $u$ and hands that over.

The network solver and the weak-form family have no `drift_field=`.

**The two halves agree because both read one Hamiltonian object**, not because of where the drift is computed. The weak-form
family differentiates $u$ on its own basis. A velocity computed on another basis would break the pairing of its HJB and FP
operators.

### Several populations

In `MultiPopulationIterator`, `m` is the population's own density, and a density term (`coupling=`, `congestion_factor=`)
that reads the others declares a parameter named `cross_density`:

- It holds **one row per population, its own included**, at the same points as `m`: row `j` is population `j`'s density, and
  `cross_density.sum(axis=0) - m` is the others together. No row is normalised.
- With one population it is one row. So for two populations a term that reads the other writes
  `cross_density[1 - k] if len(cross_density) > 1 else 0 * m`.
- **Only a density term declares it.** `__call__`, `dp`, `dm`, `dx` and `optimal_control` take `(t, x, p, m)`, and a class
  whose body gives one of them a `cross_density` is refused when it is created.

At two or more populations the iterator refuses by name an HJB solver other than `HJBFDMSolver`, a grid of two or more
dimensions, populations whose nodes, `T` or `Nt` differ, and a term with `cross_density` on a Hamiltonian that is not a
`SeparableHamiltonian` or a `CongestionHamiltonian` as the library ships it. A term that takes the stack of densities from
`m` gets its own population's values, and may give a wrong coupling with no error: declare `cross_density`.

---

## 4. Derivatives

Derivatives of order $p$ in dimension $d$ are **tensors of shape** `(d,) * p`, carried by `DerivativeTensors`:

| order | name | shape | access | meaning |
|---|---|---|---|---|
| 0 | value | scalar | `derivs.value` | $u$ |
| 1 | gradient | `(d,)` | `derivs.grad[i]` | $\partial u / \partial x_i$ |
| 2 | Hessian | `(d, d)` | `derivs.hess[i, j]` | $\partial^2 u / \partial x_i \partial x_j$ |
| $p$ | $p$-th order | `(d,) * p` | `derivs[p][i_1, ..., i_p]` | $\partial^p u / \partial x_{i_1} \cdots \partial x_{i_p}$ |

In one dimension the shapes are `(1,)` and `(1, 1)`, not scalars. `derivs.laplacian` is $\operatorname{tr}(\nabla^2 u)$ and
`derivs.grad_norm_squared` is $|\nabla u|^2$.

**A Hamiltonian is handed the momentum $p$, not a `DerivativeTensors`.** The per-point adapter
`problem.H(x_idx, m_at_x, derivs=...)` takes one, or the older multi-index dict `{(1, 0): u_x, ...}`, and reduces either to
$p$.

**A solver evaluates $H$ on a batch of nodes.** Write it row-wise, `0.5*np.sum(p**2, axis=-1)`. `0.5*p[0]**2` reads node 0's
momentum at every node, and `0.5*p**2 + c*m` pairs every node's momentum, of shape `(N, d)`, with every node's density, of
shape `(N,)`. Both are refused when a problem takes the Hamiltonian (§ *What construction compares*).

---

## 5. Volatility and diffusion

### Two quantities, never conflated

From the Itô dynamics $\mathrm{d}X_t = b\,\mathrm{d}t + \Sigma\,\mathrm{d}W_t$:

- $\Sigma$ is the **volatility**, the noise matrix of the SDE, and what the user supplies.
- $A = \tfrac12 \Sigma\Sigma^{\mathsf{T}}$ is the **diffusion**, the second-order coefficient of the PDE, in
  $\operatorname{tr}(A\,D^2u)$. In one dimension it is $D = \sigma^2/2$.

It is $\Sigma\Sigma^{\mathsf{T}}$, **not** $\Sigma^{\mathsf{T}}\Sigma$. For a $\Sigma$ that is not normal the two differ.

The Fokker–Planck equation is the adjoint of the HJB's term, in Itô form:

$$
\partial_t m + \nabla\cdot(\alpha m) = \partial_i \partial_j (A_{ij}\, m),
\qquad J_i = \alpha_i m - \partial_j(A_{ij}\, m).
$$

For a constant $A$ the right-hand side is $\nabla\cdot(A \nabla m)$. For a field $A = D(x)\, I$ it is $\Delta(D m)$, neither
$D\,\Delta m$ nor $\nabla\cdot(D \nabla m)$, and with no drift between no-flux walls its stationary density is
$m \propto 1/D$.

`problem.volatility` holds $\Sigma$ **as supplied**: a scalar, an array with its kind, or a callable. `problem.diffusion` is
$A$, derived on access. A consumer that needs a scalar calls `scalar_volatility(volatility, consumer=...)`, which refuses a
field, a tensor or a callable by name and does not average it.

### Where the volatility is supplied

`Model(volatility=..., volatility_kind=...)`. The `Model` has no `diffusion` field. The components= form (§ *Component
ownership*) takes `volatility=` or `diffusion=`, and refuses both together. A per-solve override is `volatility=` with the
same `volatility_kind=` rule, on `solve_hjb_system`, `solve_fp_system` and the coupling loops.

### An array volatility declares its kind

A **scalar** is $\sigma$ everywhere, isotropic: $A = \tfrac{\sigma^2}{2} I$. It takes no kind. An **array** declares
`volatility_kind=`:

| `volatility_kind=` | what the array is | shape | diffusion |
|---|---|---|---|
| `"field"` | one $\sigma$ per grid point: isotropic noise whose strength varies in space, $\Sigma(x) = \sigma(x)\,I$ | the grid's shape, or with a leading time axis | $A(x) = \tfrac12\sigma(x)^2 I$ |
| `"tensor"` | the noise matrix $\Sigma$: anisotropic noise, with off-diagonal entries coupling the axes | `(d, d)` constant, or `(*grid_shape, d, d)` per point | $A = \tfrac12\Sigma\Sigma^{\mathsf{T}}$ |

**There is no default, and the library does not read the kind from the shape.** The same numbers are two problems: on a
$2 \times 2$ grid, `[[0.3, 0.1], [0.1, 0.2]]` is one tensor with $A_{11} = 0.05$ and $A_{12} = 0.025$ at every point, or a
field with $\sigma = 0.3, 0.1, 0.1, 0.2$ at four points.

- A **field** may vary in time, with $N_t + 1$ rows, one per level $t_0, \dots, t_{N_t}$. It is never resampled: another
  number of rows, `solve(Nt=...)` with another $N_t$, and `with_conditions` with another $T$ are refused. A callable of $t$
  is taken at any horizon.
- An array **per point** is for the points of the domain it was given with. `with_domain` with other points is refused.
- A **tensor** is square and symmetric (§ *The reverse direction is the symmetric square root*). For a $(d, k)$ noise matrix
  use `volatility_from_diffusion(A, kind="tensor")`, which has the same $A$. In 1-D a tensor is refused: give
  $\sqrt{\sum_k \Sigma_{1k}^2}$.
- A **callable** $\Sigma(t, x, m)$ returns $\sigma$ per point, or the matrix if it declares `volatility_kind="tensor"`.
- A **vector of one $\sigma$ per axis** is refused: it is the tensor `np.diag(v)`.

**A solver that cannot discretise a kind refuses it by name:**

| solver | accepts |
|---|---|
| FP-FDM | every kind, except a tensor that is not symmetric. With a Dirichlet wall: a scalar, a field, a scalar-valued callable or a constant diagonal tensor, and no callable drift. A tensor that is not a constant diagonal is stepped explicitly: past the limit on $\Delta t$ the solver warns |
| FP-particle | a scalar beside a `potential_field`; beside a `drift_field` or no drift also a field, a constant or per-point tensor and a per-point callable, but not a callable tensor |
| HJB-FDM | a scalar, a field, a scalar-valued callable, or a tensor only as a constant diagonal $\Sigma$ (none in 1-D) |
| HJB semi-Lagrangian | a scalar, or a constant $(d, d)$ tensor; a per-solve override only if it equals the problem's |
| FVM | a scalar, or a constant field read as its scalar |
| HJB-GFDM | a scalar, a field constant in time, or a space-only callable $\sigma(x)$; no tensor |
| the FP semi-Lagrangian solver, the weak-form family | a scalar only |
| the three network solvers | a scalar only, as $D = \sigma^2/2$ |

**Common noise is not a column of $\Sigma$.** Every column of $\Sigma$ is idiosyncratic. A shared noise source does not
average out in the mean-field limit and makes $m$ random. No solver of the library takes one (#3269).

### The reverse direction is the symmetric square root

`volatility_from_diffusion` converts $A$ to $\Sigma$ with the **symmetric matrix square root**, not a Cholesky factor.
FP-FDM and HJB semi-Lagrangian, which assemble cross derivatives, reject a tensor that is not symmetric positive
semi-definite. The particle solver accepts any square root, and the problem does not check. So supply the symmetric matrix.

### One converter

Every operator derives $A$ through `diffusion_from_volatility`, or `diffusion_from_volatility_torch` on torch. None computes
its own $\tfrac12\Sigma\Sigma^{\mathsf{T}}$ or $\sigma^2/2$: an HJB solver that drops a cross term its FP partner keeps
solves another system.

A scalar and a constant field with the same $\sigma$ have one $A$, to the last bit.

---

## 6. Callable signatures

Callables order their arguments

$$
(\,t,\; x,\; u,\; Du,\; D^{2}u,\; m,\; \ldots\,)
$$

for every callable the library accepts, and for every method of `HamiltonianBase`, `LagrangianBase` and `ControlCostBase`.
**Slots that do not apply are left out, and the others never change order.** A Lagrangian's control $\alpha$ takes the $Du$
slot.

| callable | signature |
|---|---|
| `HamiltonianBase.__call__`, `.dp`, `.dm`, `.dx`, `.optimal_control` | `(t, x, p, m)` |
| `LagrangianBase.__call__` (and `.dm` where a subclass defines it) | `(t, x, alpha, m)` |
| `u_terminal`, `m_initial` | `(t, x)`; on a network `x` is a node, an `int` |
| `source_term_hjb`, `source_term_fp` | `(t, x, v, m)` |
| a solver's `source_term` | `(t, x)` |
| `potential`, `discount_rate` | `(t, x)`; on a network the rate's `x` is a node, an `int` |
| `PotentialCost`'s and `PotentialEnergy`'s `V` | `(x)` |
| `coupling`, `coupling_dm`, `congestion_factor`, `congestion_factor_dm` | `(m)` |
| a graph coupling's `coupling_hjb`, `coupling_fp` | `(t, i, j, v_j, m_j)` |
| `ControlCostBase.optimal_control` / `.lagrangian` | `(p)` / `(alpha)` |
| `InnerNewton`'s `jacobian` | `(t, u, m)` |
| a level set's `velocity`, a sampler's `navigable`, Nitsche's `f` / `u_exact` | `(x)` |
| `ImplicitHeatSolver`'s `forcing` | `(t, x)` |
| a variational `lagrangian_func` / `terminal_cost_func` | `(t, x, v, m)` / `(x)` |
| volatility, diffusion, drift and PDE coefficient callables | `(t, x, m)` |
| a measure field's `field_fn` / `gradient_fn` | `(t, x, mu)` |
| a boundary value: `BCSegment.value`, `BoundaryConditions.default_value`, a meshfree `bc_value` | `(t, x)` |
| a region: `sdf_region`, `domain_sdf`, `obstacle_sdf`, a `predicate`, meshless Galerkin's `domain`; `state_penalty`; `Mesh1D`'s `refinement_function` | `(x)` |
| a graph condition's `NodeBC.nodes` | `(num_nodes)` |
| a variational `state_constraints` / `velocity_constraints` entry | `(t, x)` / `(t, x, v)` |

### A callable is read by the names it declares

**A callable you hand to the library is read by name:** each parameter named for a slot is passed that slot by keyword, and a
slot it does not name is not passed. So a callable that does not depend on time leaves `t` out. On a class of the
Hamiltonian or Lagrangian family the methods keep the order above, and `t` is always passed.

- **It is a function you write**, a `def`, a `lambda`, or a `functools.partial` of one. Wrap anything else:
  `lambda t: s(t)` for an interpolant `s`.
- **A parameter that names no slot needs a default**, and keeps it. `*args`, `**kwargs` and positional-only parameters are
  refused.
- **A `partial` may freeze a named parameter by position, not a slot by keyword.** To freeze a slot write a function,
  `lambda x: g(x=x, t=0.25)`.
- **A reader with less to pass refuses more.** A boundary value that declares `x` is refused where the reader has no point,
  such as the ghost layer of FDM, and one that declares `t` where it has no time.
- **`u_terminal` and `m_initial` are functions of space.** One that declares `t` is read at $t = T$ and at $t = 0$.

### `x` is a coordinate tuple

`x` holds one entry per coordinate, each a scalar or an array, all of one shape: `x[0]` is the first coordinate, of one point
or of every point. The library hands either, so write a body that reads both the same way:

| reads a batch and a point the same | does not |
|---|---|
| `x[0]`, `a, b = x`, `np.hypot(*x)`, `sum(xi**2 for xi in x)`, `np.linalg.norm(x, axis=0)`, a constant | `x**2`, `x - 0.5`, `x[:, 0]`, `x[..., 0]`: raises |
| | `np.asarray(x)[:, 0]`, `float(x[0])`, `np.linalg.norm(x)`, `np.sum(x)`, `x[0][0]`, `np.max(x[0])`: refused by the check below |

- **The arrays have the shape that the door holds:** `(N,)` at a problem's conditions and potential and at a solver's own
  `source_term`; the grid's shape at a drift, a volatility and the problem's `source_term_hjb` and `source_term_fp`; one entry per
  particle at the drift and the volatility of the particle solver. One point is a tuple of scalars, in one dimension too.
- **On a network `x` is a node, an `int`.** `m_initial`, `u_terminal` and `discount_rate` are read node by node and return one number each. A
  method of a `NetworkHamiltonian` that you call yourself takes an `int`, a numpy integer or a one-entry integer array.
- **A region that you call yourself takes points of shape `(N, d)`,** as in `sdf_region(sdf)(points)`. For $N$ points on a line
  pass `points.reshape(-1, 1)`. `sdf_region` refuses a 1-D array. **`sphere_region`, `box_region`, `sdf_gradient` and an
  implicit domain's `get_region_mask` read `(N,)` as one point,** and answer once for all $N$ with no error.
- **A geometry's `signed_distance` is not handed a tuple.** It is a method of the geometry and takes an array of shape
  `(d,)` or `(N, d)`, in a subclass you write too.

### What the slots beside `x` hold

| slot | at | holds | a point read gets |
|---|---|---|---|
| `m`, `v` | `source_term_hjb`, `source_term_fp`; `m` at a volatility, diffusion, drift or coefficient | a field over the points `x` holds | the field whole, so `np.max(m)` may read it |
| `p`, `m` | a raw Hamiltonian, `alpha_star` | one value per point, in step with `x` | that point's |
| `v`, `m` | a variational Lagrangian | one value per point, in step with `x` | that point's |
| `cross_density` | a density term that declares it (§ *Several populations*) | one row per population, each one value per point | that point's column |
| `t`, `t_idx`, `mu` | wherever they appear | one value for the call | that value |

**An array you are handed is a read-only copy**, in a callable, in a method of a Hamiltonian or a control cost you write, and
in an energy. `m *= 0.5` is refused with numpy's `read-only`. Write `0.5 * m`, or into `m = m.copy()`.

- **A function that numba compiled for a stated signature**, such as `"float64[:](float64[:])"`, takes writeable arrays only
  and refuses this one with `No matching definition`. Leave the signature out, or hand it a copy.
- **No guard** on what these are handed, the library's own arrays: a geometry's `signed_distance`, an iterator's
  `iteration_callback`, a `nonlocal_operator`, a jump measure's `density`, a graphon kernel's `evaluate` and a graph's
  coupling operator. Do not write into those.

### A body must read a batch and a point the same

The library chooses when to loop and when to vectorize, so a body that reads a batch otherwise than its points would come back
as a wrong result with no error. **That it reads them the same is the responsibility of whoever writes it.** The library
compares where it can, and refuses a difference.

**What is compared.**

- At points that stay, such as a grid's nodes, the first batch is compared with every one of its rows read alone. At a later
  time a body that declares `t` is compared at a few rows.
- At points that move, such as a particle cloud, and for a body that takes a field or a measure whole (`m`, `v`, `mu`), every
  comparison is at a few rows.
- A Hamiltonian's methods are compared as § *What construction compares* says.
- A body handed no `x`, such as a coupling, is not compared, nor is a function of the library's own.

**The record.** Points and a time at which a body agreed are not compared again, for that body or for the object that holds it.

A difference raises `ReadsDisagreeError`, which names the rows and the size of the difference. A return with no entry per
point raises its subtype `NoEntryPerPointError`. Both derive from `CallableRefusedError`
(`mfgarchon.types.callable_protocols`), which is not a `ValueError`. An error raised by the body itself comes back as a
`ValueError` or a `ValidationError` that names the read, or as it is.

**What a return may be.** A scalar, which holds at every point, or an array with one entry per point, the batch's shape
first. Three doors differ:

- the problem's `source_term_hjb` and `source_term_fp` may return an array of the grid's shape at a point read too, so
  `lambda t, x: S` is one. A solver's own `source_term` refuses it;
- a volatility or a diffusion may return one fixed array, read under `volatility_kind`;
- a callable vector drift above 1-D returns `(d, *grid_shape)` for FP-FDM and `(N, d)` for the particle solver.

**How close is the same.** Two reads agree within $10^{-8}$ of their value plus $10^{-10}$ of the largest value compared, and
never less than $10^{-12}$. A sum or a BLAS product rounds differently on a batch than on a row. A body is to compute in
`float64`: a network with `float32` weights can be refused for its rounding. An interpolant with very large weights can be
refused for its rounding too: a cubic `RBFInterpolator` through noisy data is, and a little `smoothing` settles it.

**What this does not catch.**

- A difference at rows that were not among the few compared.
- A difference that shows only at another value of `m`, `v`, `p` or `mu`, at points and a time already compared.
- `m[0]` in a body that is handed the field whole: it reads node 0 at every point, as `np.max(m)` reads one number.
- A table returned by position, `lambda t, x: S`, whose entries are in another order than the nodes, such as one built with
  `indexing="xy"`.
- A body that changes between two reads, through a parameter it holds.
- A difference small beside the largest value in the batch.
- A difference in a Hamiltonian's own methods during the solve. They are compared only when the problem is built.

**For a result that looks wrong, or a callable newly written, set `MFGARCHON_COMPARE_EVERY_READ=1`.** Every batch of a
callable that you hand over is then compared with every row read alone, which closes the first two gaps. It does nothing for
a Hamiltonian's methods: call those yourself on a batch and on each row. It costs one read per row, so use it on a small
grid. The variable takes `1`, or `0` for off.

### The library refuses the old order on a class

A class is not read by name when its own methods call it. So a `HamiltonianBase` or `LagrangianBase` subclass whose methods
are out of order is refused when the class is created. A `dm` on a `LagrangianBase` subclass is not checked, since the library's
class defines none.

A method that is a `functools.partial` is refused there too where it freezes by keyword an argument that the library's method
of that name requires: `t`, `x`, `m`, and `p` or `alpha`. Every call passes that argument, which would override the frozen
value. A `partialmethod`, and one inherited from a class of your own, are included. Write a `def` that takes the argument
and computes with the value you mean. Not seen: a partial that a function or an object of your own calls, since it decides
what it passes, one that a property or another descriptor returns, and a method put on the class once it exists.

*Not yet met (#2429):* the per-point adapter `problem.H` does not take the time first and defaults it to 0,
and `LagrangianBase.proximal(tau, z, *, t=0.0, x=None, m=None)` puts its step arguments first.

---

## 7. Solver method surface

```text
solve_hjb_system(M_density, U_terminal, U_coupling_prev,
                 volatility=None, source_term=None, volatility_kind=None)

solve_fp_system(M_initial, drift_field=None, volatility=None, show_progress=None,
                progress_callback=None, source_term=None, volatility_kind=None)
```

**Only the leading arrays are positional; pass everything else by keyword.** Solvers add parameters in different places, and
on the semi-Lagrangian FP solver, the network FP solver and the weak-form family the second positional parameter of
`solve_fp_system` is `potential_field`. The network HJB solvers take no `source_term`. A solver that reads a discount rate
takes `discount_rate=None` too (§ *The discount*).

**Array parameters and results of a solver method are uppercase** (`U`, `M`, `U_terminal`, `M_density`, `M_initial`,
`SolverResult.U`); scalars and configuration are lowercase, and so are `potential_field` and `drift_field`. A name that ends
in `_coupling_prev` is state of the outer iteration.

*Not yet met (#2429):* `WeakFormHJBSolver.solve_hjb_system` still accepts `M_density_evolution_from_FP`,
`U_final_condition_at_T` and `U_from_prev_picard`, with no warning.

**Three nested loops.** The **outer** loop is the coupling iteration, the **middle** one the time steps, the **inner** one
Newton's or another within a time step. `max_iterations` and `tolerance` are the outer loop's on `MFGProblem.solve`, the
coupling iterators and `PicardConfig`. The inner loop's tolerance is `newton_tolerance` on HJB-FDM and HJB-GFDM. Its budget is
`max_iterations` on their inner solver, such as `InnerNewton`.
§ *What a tolerance bounds* covers the outer tolerance and Newton's. On another solver `tolerance=` or `tol=` bounds what that
solver's docstring says.

**The damping of the outer loop is `damping=`, a `DampingPolicy`** (`mfgarchon.config.damping`), of one of two kinds:

- **by schedule:** a `FieldDamping` for $U$ and one for $M$;
- **Aitken relaxation,** `DampingPolicy.aitken()`: one factor for both, from the last two sweeps' corrections. There is no
  proof that it converges for a nonlinear map. A solve that does not converge says `converged=False`.

| route | default |
|---|---|
| `problem.solve()`, `FixedPointIterator` | Aitken relaxation |
| `GraphMFGSolver`, `RegimeSwitchingIterator`, `MultiPopulationIterator`, `NewtonMFGSolver`'s warm-up | the constant 0.5 |
| `FictitiousPlayIterator` | its harmonic average |

Every iterator takes it in its constructor, and `problem.solve()` as
`config=MFGSolverConfig(picard=PicardConfig(damping=...))`. `GraphMFGSolver`, `RegimeSwitchingIterator` and
`MultiPopulationIterator` apply it to each component on its own. `PicardConfig.damping` reaches `FixedPointIterator` and
`FictitiousPlayIterator`, and is refused beside one given to the constructor.

### The meshless Galerkin pair is experimental

Every method but the default is experimental (#3057); [Choosing a Numerical Method](numerical_methods.md) has the schemes and
their limits. This section has those of `MeshlessGalerkinHJBSolver`, `MeshlessGalerkinFPSolver` and
`NumericalScheme.MESHLESS_GALERKIN`.

- **Their arrays are MLS coefficients, not values at the nodes** (#2672). A source or an $H(m)$ that reads $M$ as values reads
  the coefficients.
- **`problem.solve(scheme=NumericalScheme.MESHLESS_GALERKIN)` is refused**, since it has no way to pass the nodes (#2569).
  Build both solvers with `collocation_points=` and pass them: `problem.solve(hjb_solver=..., fp_solver=...)`.
- **A coupled solve on a 2-D grid problem does not run** (#3058).
- **The density can go strongly negative without streamline diffusion** (#3060). The solve reports it and does not refuse it.
  `streamline_diffusion_scale` is the SUPG strength, a finite $c \ge 0$, 0 by default and 1 the canonical value. On the HJB it
  requires `use_newton=True`. In the plane it does not remove every negative value.
- **The two halves must agree** in their nodes, `delta`, `degree`, `n_gauss`, the quadrature points of a `domain`,
  `nitsche_penalty` at a wall that is not pure Neumann, and `streamline_diffusion_scale`. A coupled solve refuses a pair that
  differs. It does not compare their boundary conditions (#3104).
- **Not established:** the convergence rate of the field, the gradient at a wall and the flux at an exit (#3070, #3071,
  #3072). The two halves' drift blocks are not each other's transpose (#3083). A prescribed density $m = g$ at a Dirichlet
  wall is refused (#2581).

---

## 8. Arrays, grids and time

- **Time is the leading axis.** A solution field is `(Nt + 1, *grid_shape)`, `(Nt + 1, Nx_points)` in one dimension.
- **Spatial axes follow `indexing="ij"`**, so axis 1 is $x$ and axis 2 is $y$. Nothing checks the pairing of a tensor's row or
  a grid spacing with its axis.
- $u$ is solved **backward** from $u(T,\cdot) = g$ and $m$ **forward** from $m(0,\cdot) = m_0$. Both are stored in forward
  time, index 0 being $t = 0$.
- **A spatial field has no time axis.** A volatility tensor per point is `(*grid_shape, d, d)`, grid axes first.

*Not yet met (#2333):* FP-FDM's `drift_field` is `(Nt + 1, d, *grid_shape)` and FP-FVM's is `(Nt + 1, *grid_shape, d)`, both
without the axis of length `d` in 1-D. That of `FPParticleSolver` and `FPSLSolver` is `(Nt + 1, *grid_shape, d)`, in 1-D too.

### Counts: intervals versus points

**`Nx` counts intervals and `Nx_points` counts points**, `Nx_points = Nx + 1` per axis. The spacing is $L/N_x$. In time
`Nt` counts steps, `Nt_points = Nt + 1` and `dt = T / Nt`. `Nt` is an integer of at least 1, and anything else is refused.

- **Time is the problem's:** `problem.T`, `.Nt`, `.Nt_points`, `.dt`, and `.tSpace`, the array of times.
- **Space is the domain's:** `grid.Nx`, `.Nx_points`, `.coordinates` (one read-only array per axis), `.num_spatial_points` and
  `.get_spacing(axis)`. There is no `problem.Nx`, `problem.xSpace` or `problem.dx`.
- **`problem.solve(Nt=...)` leaves `problem.Nt` as it is**, so a result's time axis has that solve's `Nt + 1` entries.
  Solvers handed beside it are built for a problem with that `Nt`.
- **An array over time that a solver reads has `Nt + 1` levels**, $t = 0$ and the end of each step: a density, a value
  function or a drift. Any other number is refused.
- **There is no scalar spatial step.** `get_spacing(axis)` is a number on a uniform grid. With `spacing_type="custom"` it is
  the array of local spacings, `grid.spacing[axis]` is `None` and `get_grid_spacing()` raises.
- **A periodic axis of a `TensorProductGrid` includes its endpoint:** `x[0]` and `x[-1]` are one physical point, so
  what you give has one value there. Two values, beyond rounding, are refused by name and not averaged:
    - `u_terminal`, `m_initial` and a volatility array, where the problem is built or a solver is handed one;
    - a function of $t$ and $x$, such as a potential, a source or a callable volatility, where it is read on the grid;
    - the projection of `HJBFDMSolver(constraint=)`, at the step where it gives them.

  A function that also takes $m$, $v$ or $p$, a Hamiltonian of your own included, warns where it gives two values for equal
  ones of these; Python's default filter shows it once per session. It can warn although it is right, where its terms
  cancel to rounding, as those of $1 - m$ do at $m = 1$. On an axis $[a, b]$ write each function of $x$ as a
  function of $(x - a) \bmod (b - a)$, whose two values are equal to the last bit, and a volatility whose sign differs there
  as $|\sigma|$.

  Rounding is $10^{-5}$ of the largest value in that array or that read; for `u_terminal` and an obstacle it is also
  anything up to $10^{-12}\max(1, L^2/T)$, $L$ being the longest side. So two valid functions are refused, unless they are
  written like that: one whose terms cancel to rounding on the whole grid, as the difference of two waves can at one time,
  and one that jumps at the two ends, as the sign of $\sin 2\pi x$ does on $[0, 1]$, where rounding picks the side.

  *Not compared:* a function read at one node at a time, as HJB-SL reads the running cost where the control cost has a kink,
  or at points other than the grid's nodes in their order, such as faces, particles and a cloud of your own; one that
  returns an array of Python objects; a Lagrangian, a coupling, a terminal cost or a numerical Hamiltonian of your own class;
  an array of $m$, $u$ or a drift over time that you hand a solver, and a terminal value that
  you hand one beside `Model(terminal_coupling=)`.

*Not yet met:* several internals bind `Nx` to a point count (#2429), and some docstrings write a shape with it (#2236).

### Periodic axes: which wrap, and how many nodes each spans

**The domain decides which axes wrap**, by `periodic_dims=` on a `TensorProductGrid` or a `Hyperrectangle`, each with the span
of its bounds as its period (`periodic_axes` in `geometry/protocols/topology.py`). A boundary condition does not decide it, and
governs the faces of the other axes only. A segment on a face of a periodic axis is refused, and so is any segment or
`default_bc` on a domain that is periodic on every axis (`wrapped_axes` in `geometry/boundary/conditions.py`).
`BoundaryConditions(dimension=d)` and `bc=None` pass there. A computation handed an array and no geometry takes `periods=`.

**How many distinct nodes a wrapping axis spans** follows from its period $L$, its node count $n$ and its spacing $h$
(`periodic_layout` in `geometry/boundary/periodic.py`):

| layout | condition | distinct nodes |
|---|---|---|
| `ENDPOINT_INCLUSIVE` | $L/h = n - 1$: the last node is the first again | $n - 1$ |
| `ENDPOINT_EXCLUSIVE` | $L/h = n$: the last node is one cell short of the period | $n$ |

Anything else is refused. The exclusive layout can be solved only on a grid class of your own. HJB-FDM, FP-FDM and
FP-FVM take it. The semi-Lagrangian solvers refuse it, and so does the FP velocity of § *What the Fokker–Planck solver
receives* in 1-D, which a quadratic control cost does not need.

### Spatial parameters are per-axis sequences

A spatial quantity has one entry per axis whatever the dimension: `Nx_points=[101]` in 1-D, `Nx_points=[101, 81]` in 2-D, and
`bounds=[(0.0, 1.0)]`. A scalar `Nx` or `Nx_points` is accepted in 1-D; `bounds` has no such form, and a flat `(0.0, 1.0)` is
read as two axes and refused. `Nx` and `Nx_points` exclude each other.

---

## 9. The measure

- **The library does not rescale `m_initial`.** A density whose integral is not 1 is reported and used as given.
- **The library does not repair data.** No density is floored, shifted or renormalised to where the code would like it to be,
  and none is clipped beyond the bound below. Your own callable may do so, which changes the equation. #2485 lists the places
  that do not meet this yet.
  - **FP-FDM, FP-FVM, the semi-Lagrangian FP and the network FP set a step's negative values to 0** where that adds at most
    `MAX_CLIP_MASS_FABRICATION` = $10^{-8}$ of the mass ($10^{-4}$ on a network), and stop the solve with a `ValueError` where it
    would add more.
  - **FP-FEM of order 1 on triangles, tetrahedra or a line replaces a step with a wrong sign** by a flux-corrected one, which
    keeps the mass balance. A step has a wrong sign where it goes negative, or lets mass in through an exit, a Dirichlet wall of
    value 0. What the data take stays, below 0 or in at an exit: a sink, a prescribed outflow, a negative load or boundary
    value, a negative initial density. So does what a Robin wall with $\alpha/\beta < 0$ does at a large time step.
  - **No other step of FP-FEM is corrected, and none of the meshless FP.** Negative values, with those the data make, and
    mass that enters through an exit are reported in logged warnings and in `result.metadata["fp_negative_density"]`: per
    time level, `fraction`, the negative part against the positive, `minimum`, and `entered`, with their summaries.
    `entered` is the net mass that an exit let in, against the density's mass, added over the exits that let in more than
    they let out. Exits that an element joins are one. Mass that enters at one part of an exit while more leaves at another
    is not seen. `entered` is 0 for a step that was corrected and on the meshless FP, where it is not measured. A list on
    several FP solvers. A solver called alone holds it as `last_negative_density`.
  - **A coupling that is undefined at the density it is handed**, such as `np.log(m)` at or below 0, makes $U$
    non-finite. The coupled solve then ends with `converged=False` and logs where. A read that stays finite there, such as
    `1/m` below 0, is not caught, and only the warning covers it.
- **The measure has one owner.** A bare `np.sum(m) * dx` is another functional: it gives an end node a full cell and
  over-counts by $\tfrac{dx}{2}(m_0 + m_N)$.
  - `MFGProblem.spatial_measure()` returns the problem's, as `weights` per node with `integrate`, `l1_norm`, `l2_norm` and
    `linf_norm`:

    | domain | name | a node's weight |
    |---|---|---|
    | a grid | `grid` | its part of the domain within the bounds: half a cell at a wall |
    | a mesh | `mesh` | the integral of its order-1 basis function |
    | a network | `node-sum` | 1 |
    | scattered points on a line | `uniform-cell` | the length of the bounds, shared equally: a hole in the domain is counted |
    | other scattered points, and a mesh with points in no cell | `point-average` | an equal share of 1 |

  - `point-average` is not an integral, so the mass is then not known: the user is warned, and `mass_conservation_error` is
    `None`.
  - *Not yet met (#2429, #3067, #3371):* some particle and KDE diagnostics still use `np.sum(m) * dx`.
- **Mass conservation needs the boundary condition and a conservative discretisation.** Between no-flux walls and on a
  periodic domain the divergence-form schemes, FVM and the semi-Lagrangian solver conserve mass to rounding, that clip aside.
  With a caller's `linear_solve=`, FP-FDM conserves it to 1e-10 of the mass over the solve, beside an allowance for rounding
  that grows as $1/\Delta x^2$.
  With an exit, the mass lost equals the accumulated flux through it. Discrete adjointness is another property.
- **`result.mass_conservation_error` is the drift of a mass that the FP equation conserves.** It is `None` where the
  equation can change the mass: with a `source_term_fp`, or a `DIRICHLET`, `ROBIN` or `FLUX` wall. The walls are the
  density solver's own if it was given some, else the problem's. `problem.spatial_measure().integrate(result.M)` is then the
  mass at each time level.
- **`FPParticleSolver` rescales its density estimate.** Every level holds the initial mass times the share of the particles
  still inside. With `kde_method="standard"` or `"beta"`, whose estimates do not integrate to 1, it does so under
  `kde_normalization="all"`; by default a level is then multiplied by that share and by one factor, fixed at the first level.
  `FPSLSolver` rescales nothing. So comparing $\int m$ between solvers also measures the solver.
- **A density converges in a named norm.** For the semi-Lagrangian `FPSLSolver`:
  - at $\sigma = 0$, for a given Lipschitz drift, in $W_1$ (Carlini and Silva, *On the discretization of some nonlinear
    Fokker-Planck-Kolmogorov equations and applications*, arXiv:1708.02042, Theorem 4.1, on $\mathbb{R}^d$ with
    $\Delta x^2 = o(\Delta t)$). It does not converge pointwise where a component of the drift changes sign along its own
    axis (#2468), nor in $L^1$ where mass collects at a wall;
  - with $\sigma > 0$, pointwise away from walls. At a no-flux wall that mass reaches, a diffusion scheme other than the
    default, backward Euler, adds an error of the order of $|\alpha|\,\Delta t/h$. Under `"crank_nicolson"` it does not
    vanish along $\Delta t \propto h$ (#1855).

  A peak value or a plot of such a density is a pointwise reading.

### What a tolerance bounds

**The outer tolerance bounds a relative change:** the change that one sweep makes, the map's output against its input and not
the damped step, relative to the output's size, for $u$ and for $m$, in the discrete $L^2$ norm of the problem's measure over
all time levels, $\sqrt{\Delta t \sum_n \lVert f_n \rVert_{L^2}^2}$. An iterator over several populations, regimes or nodes
takes the largest over them. There is no absolute criterion unless `absolute_tolerance` is given, and then both must hold. An
output whose norm is almost 0, such as $u \equiv 0$, is compared absolutely.

`stop=` puts a function of the caller's in the place of this criterion, in `problem.solve()`, `FixedPointIterator.solve()` and
`FictitiousPlayIterator.solve()`; a tolerance beside it is refused. The rest of this section holds for it too: the pair that
is returned, and a verdict refused over a failed inner step.

All coupling iterators, and `NewtonMFGSolver` on its Picard residual, read the same owners: `MFGProblem.spatial_measure()`,
`sweep_change`, `worst_sweep_change` and `check_convergence_criteria`. `PrimalDualMFGSolver` has
tolerances of its own.

**A converged solve returns the pair the tolerance judged.** A sweep measures the change of the pair it starts from. A change
that meets the criterion ends the solve at that pair; the damped update of it, whose own change no sweep has measured, is taken
only when the criterion is not met. A solve whose budget runs out returns its last update, or its start under a budget of 0.
So a start whose first sweep meets the criterion comes back as it was given:

- a warm start's first level and terminal row are then the caller's, not $m_0$ and $u(T)$. The change that met the criterion
  includes their difference, but over all time levels, so at that one level it can be larger than the tolerance;
- `mass_conservation_error` is then `None`, since no FP step of that solve produced the density.

**The norm of a convergence quantity has one owner**, the measure's `l1_norm`, `l2_norm` and `linf_norm`. Code below `core`
takes the norm from its caller. Three criteria read it: the outer tolerance above; the stop on a density that blows up, where the
largest $L^1$ norm of $m$ at one level passes $10^4$ times that of the solve's first FP output (`FPOutputRule`); and the inner
HJB stop below.

**The inner Newton tolerance bounds the stop's share of $u$'s error relative to $u$'s oscillation.** The step from $U^{n+1}$
to $U^n$ stops at the first iterate $u$ with

$$
\lVert F_n(u)\rVert \;\le\; \tau_n
\;=\; \mathrm{rtol}\,\frac{\operatorname{osc} U^{n+1} + \Delta t\,\operatorname{osc}_P F_n(U^{n+1})}{T} \;+\; \rho_n ,
$$

where

- rtol is `newton_tolerance`, a finite number greater than 0;
- $F_n(u) = (u - U^{n+1})/\Delta t + H - S - \operatorname{tr}(A D^2 u)$ is the residual on the rows $P$ that hold the PDE. On a
  row that a boundary condition replaces it is that condition's residual, and the norm on the left covers every row;
- $\operatorname{osc} v = \lVert v - \bar v\rVert$ with $\bar v$ the mean, and $\operatorname{osc}_P$ the same over $P$;
- $\rho_n = 100\,\varepsilon\,(\lVert U^{n+1} - c\rVert + \Delta t\,\lVert F_n(U^{n+1})\rVert)/\Delta t$ keeps the bound above
  rounding, with $\varepsilon$ that of double precision and $c$ the constant that the step subtracts.

With a discount, $U^{n+1}$ stands here and below for $(1 - \Delta t\,\rho)\,U^{n+1}$, with $\rho$ the rate of § *The
discount*.

**A step of FDM, and of GFDM on a stencil with fans, is also solved where $u$ solves it to rounding:** where, with
$J = F_n'(u)$, every row meets the first of these and the residual the second,

$$
|F_n(u)| \;\le\; 100\,\varepsilon\,\bigl(|J|\,(|u| + |U^{n+1}|) + |J u - F_n(u)|\bigr) , \qquad
\lVert F_n(u)\rVert \;\le\; \mathrm{rtol}\;\frac{\operatorname{osc}(u)}{T} .
$$

A step from a constant $U^{n+1}$ to a wall's value needs it: $\tau_n$ reads $U^{n+1}$ alone, and the residual that rounding
leaves in the diffusion of $u$ can be above it. A solved step is still reported as failed where rounding is above the second
bound too, as beside a Dirichlet wall where $u$ has come to rest on a constant, or holds one that is large beside its
oscillation. $J$ is the library's own under every inner solver, and not a caller's `jacobian=`. Under a numerical
Hamiltonian of your own it is as exact as its `derivatives`. Where it cannot be built, as where `dp` is not finite, $\tau_n$
decides alone.

**FDM and GFDM also ask each Dirichlet wall for its value $g$**, under every inner solver, and FDM before `constraint=`
projects the step:

$$
|u - g| \;\le\; \frac{T\,\tau_n + \mathrm{rtol}\,\operatorname{osc}(u)}{\lVert 1\rVert} + 100\,\varepsilon\,|g| .
$$

$\tau_n$ bounds a rate and grows like $1/T$, so over a short horizon it says nothing about a value. $\lVert 1\rVert$, the
norm of the constant 1, turns a norm over the domain into a value at a point. $\tau_n$ and $\operatorname{osc}(u)$ are sizes
over the whole domain: a value that is large in one place, such as a penalty in the terminal cost, loosens this bound at every
wall, and the bound on the residual with it.

GFDM's rows for a slope have no such condition. Over a short horizon, where the layer at such a wall is thinner than a cell, it
can keep the slope of $U^{n+1}$, or take its own where an exit is off its value: $u$ there then moves by about the change over a
cell. And a step of GFDM solved to these bounds can still be wrong: its gradient is not monotone, and beside an exit whose value
is far from those around it, $u$ at the first points inside can be off by more than its range, with nothing reported (#2610).

A step's error in $u$ is about $\Delta t\,\lVert F_n\rVert$, so a stable backward sweep accumulates about $T \max_n \lVert
F_n\rVert$, which is rtol relative to the oscillation. **The stop is scale- and gauge-invariant:** scaling $u$ scales
$\tau_n$, and a constant added to $u$ moves neither oscillation, unless a discount varies in $x$. FDM's steps and GFDM's subtract the level $c$ of
the step before they solve. At a Dirichlet or a Robin wall and in the weak form $c = 0$, and $\rho_n$ and the bound on each
row grow with a constant in $u$.

The solve as a whole is not gauge-invariant, in two places: the outer tolerance is relative to $\lVert U\rVert$, and Aitken's
factor weighs $U$'s corrections by $\lVert U\rVert$.

- **GFDM's measure** is the problem's where its points are the grid's nodes in the grid's order, and otherwise the average over
  its points.
- **The weak-form Newton path** has its last correction $\delta$ over $\Delta t$ in the residual's place,
  $\lVert \delta/\Delta t\rVert \le \tau_n$, and returns the iterate after it. Its first correction, which linearizes $H$ at
  $p = 0$, stands for $F_n(U^{n+1})$ in $\tau_n$ and ends no step. At order 2 above 1-D and with streamline diffusion
  its Jacobian is approximate and it converges linearly. At order 2 and on the meshless solver its measure is the average over
  the dofs.

The owners are `hjb_residual_norm`, `hjb_step_threshold`, `solved_to_rounding`, `walls_hold`, `level_of_a_step` and
`checked_inner_tolerance` in `base_hjb.py`.

*Not yet met (#3067):* some other iterations' stops, reports and public utilities compute a norm of their own.

### A kernel density bandwidth is a factor

**In kernel density estimation a `bandwidth` is a factor of the sample's standard deviation**, as in
`scipy.stats.gaussian_kde`. An absolute width has a keyword of its own. `"scott"` and `"silverman"` are scipy's:
$n^{-1/(d+4)}$ and $\left(n(d+2)/4\right)^{-1/(d+4)}$. The kernel is a Gaussian with covariance factor² × the sample
covariance, full in every dimension. The owners are `estimate_kde_bandwidth`, `kde_factor`, `kde_kernel_covariance`,
`kde_kernel_widths` and `kde_sample_has_spread` in `utils/numerical/particle/interpolation.py`.

At a wall that reflects the particles the reflection estimator adds the kernel at the point's image across it, one image per
wall, so the density's normal derivative vanishes there for a kernel narrower than the domain. At a wall where they leave it
adds none: the density falls towards an exit, and the estimate at the exit itself is of the order of the kernel's width
times that slope, not 0. Which wall reflects is read at the grid's nodes, so a door that holds none of them is not seen.
On a periodic axis the kernel wraps, and its standard deviation is the one about the sample's
circular mean, so that the density does not depend on where the axis is cut (`centred_on_periodic_axes`).

*Not yet met (#2556):* these take a number as an absolute width: `ParticleMeasure.to_density`, `torch_utils.GaussianKDE`,
`ParticleDensityQuery(bandwidth=)`, `beta_kde`, `create_ghost_particles` and the Wendland kernel of `gaussian_kde_gpu`.

---

## 10. Geometry

### Signed distance — two polarities, and they are not interchangeable

| object | convention |
|---|---|
| `Domain.signed_distance`, including `DifferenceDomain` | $\varphi < 0$ **inside the domain we solve on**, $\varphi > 0$ outside it |
| an **obstacle's**: `obstacle_sdf` for stencil filtering, `obstacles_sdf` for cloud geodesics | $\mathrm{sd} \le 0$ **inside the obstacle**, $> 0$ navigable |

They are opposite on purpose. `DifferenceDomain(box, obstacle)` is a **domain**: its `.signed_distance` where an obstacle's is
expected blocks the whole navigable region. For one obstacle pass that obstacle's own `.signed_distance`, for several that of
`UnionDomain(...)`.

- **To mask a field to the navigable region:** `raw[sd <= 0] = 0` for an obstacle's, `raw[sd > 0] = 0` for a domain's.
- **A soft wall,** 1 at the wall and beyond, decaying into the navigable region: $\exp(\min(\varphi, 0)/\varepsilon)$ for a
  domain's, $\exp(-\max(\mathrm{sd}, 0)/\varepsilon)$ for an obstacle's.
- $-\varphi$ is the distance to the nearest boundary of any kind; $\mathrm{sd}$ is the distance to that obstacle only.
- **A normal from a signed distance points out of what it is negative inside:** $\nabla\varphi$ out of the domain,
  $\nabla\mathrm{sd}$ out of the obstacle, into the navigable region.

### Normals on a boundary condition

A boundary condition written $\partial u/\partial n = g$ uses the **outward normal of the computational domain**, at every wall,
in every dimension.

### The graph Laplacian

**$L = D - A$, positive semidefinite, with $D_{ii} = \sum_j w_{ij}$ the weighted degree.** It enters diffusion with a minus
sign, $\partial_t m = -\tfrac{\sigma^2}{2} L m + \dots$, so the graph Laplace operator is $\Delta_G = -L$.

A node's **degree** is how many neighbours it has, whatever the edges weigh: `get_node_degree` of a network's data, and
`average_degree` and `max_degree` in its metadata. The weighted degrees $D_{ii}$ are in its `degree_matrix`.

*Not yet met (#2429):* the one function that would form $L$ from an adjacency matrix does not exist, and several places form it
themselves.

### Sources that join nodes or regimes

Where each node of a graph, or each regime, has its own HJB and FP equation, the term that joins them is a source on the
**right-hand side** of both, as `source_term_hjb` and `source_term_fp` are (§ 2): a positive $S^{\mathrm{hjb}}_i$ raises
$u_i$, and a positive $S^{\mathrm{fp}}_i$ adds mass to $i$.

**In the first two rows a positive strength brings joined nodes together, in both equations.**

| coupling | $S^{\mathrm{hjb}}_i$ | $S^{\mathrm{fp}}_i$ |
|---|---|---|
| `AdjacencyCoupling(A, alpha=, beta=)`, its defaults | $\alpha \sum_{j} A_{ij} (u_j - u_i)$ | $\beta \sum_{j} A_{ij} (m_j - m_i)$ |
| `LaplacianCoupling(A, kappa=)` | $-\kappa (L u)_i$ | $-\kappa (L m)_i$ |
| `RegimeSwitchingIterator`, generator $Q$ | $\sum_{j \neq i} Q_{ij} (u_j - u_i)$ | $\sum_{j \neq i} (Q_{ji} m_j - Q_{ij} m_i)$ |

- **The third row is the general one**: an agent in $i$ moves to $j$ at the rate $Q_{ij}$, and the two sources are adjoint
  whatever $Q$ is, so mass is conserved.
- **The first two are one coupling where $\alpha = \beta = \kappa$**, and for a symmetric $A$ it is the third with
  $Q_{ij} = \kappa A_{ij}$. Where $A$ is not symmetric, its two sources are not adjoint, and the total mass need not be
  conserved.
- `coupling_hjb=` and `coupling_fp=` of `AdjacencyCoupling` are your own terms, with the sign of the same right-hand sides.

### Particles at a wall

Each boundary type has one rule for a particle, and a boundary helper never writes into the caller's array.

| at the wall | what happens | owner |
|---|---|---|
| reflect (no-flux) | the particle is folded back into the box | `reflect_positions`, `geometry/boundary/corner/position.py` |
| absorb (an exit) | it is removed, not moved, and its mass leaves | `absorb_at_walls`, beside it |
| wrap (periodic) | it re-enters at the opposite face | `wrap_positions`, `geometry/boundary/periodic.py` |

**The particle solver follows the path of a step.** It ends the step at its first contacts with the boundary
(`reflect_at_first_contacts`): it reflects a particle at a contact, absorbs it at a contact on an exit, and at a periodic face
goes on from the opposite one. A step that leaves and re-enters within one step is seen. The contact loop's reflections agree
with `reflect_positions` to rounding.

**`ParticleApplicator.apply` sees only where a step ends.** An end at or past a face, within the reader's band, is at that face.

**At a corner** the boundary condition's corner order decides one thing, whether the particle is absorbed: priority first, then
`DIRICHLET` before a natural condition, then a placed segment before a global one, then the order of declaration. A face of a
periodic axis takes no part in it. A particle that is not absorbed is acted on axis by axis: a periodic axis wraps it, any
other face that it reaches there reflects it, an exit included, since the corner order has decided that it stays.

**The bands:**

| reader | a position counts as at a face within |
|---|---|
| `ParticleApplicator` | `ONWALL_TOL` = $10^{-10}$; it reads the segment within $10^{-8} + 10^{-12}\,\lvert\text{bound}\rvert$ |
| `MeshfreeApplicator`, absorbing | 0 at the box; the geometry's own `is_on_boundary` elsewhere |
| the contact loop | `CONTACT_EPS` = $10^{-12}$ of the box's diagonal |

The particle solver, `ParticleApplicator` and `apply_boundary_conditions_numpy` and `_gpu` in `utils/particle_utils` refuse a
non-finite position by name. `reflect_positions`, `wrap_positions` and `MeshfreeApplicator`'s reflecting mode return it. The two
functions of `particle_utils` refuse "dirichlet", since a function that returns positions cannot remove a particle.

*Not yet met (#2693):* on a geometry that is not a box, `MeshfreeApplicator`'s particle modes read its bounding box.

### Pointwise and bulk must agree

A normal, a weight or a stencil that can be computed at one point or in bulk has one implementation, and a neighbour set that
changes size invalidates a matrix built from the old one.

*Not yet met (#2429):* the pointwise and the bulk normals of a signed distance differ at a singular point, and three
finite-difference gradients of one coexist.

### A stencil on points

`HJBGFDMSolver(stencil=)` takes `TaylorLeastSquares(...)`, `JointSOCP(...)`, `PositiveLaplacianWithAdvectionFans(...)`
or any function `stencil(cloud)` that returns a `StencilRows`. Row $i$ of each of its matrices belongs to point $i$ of
the cloud: `gradient[k] @ u` is $\partial u/\partial x_k$, `laplacian @ u` is $\Delta u$, and `normal_derivative @ u` is
$\partial u/\partial n$ along the outward normal.

**A row that a step reads is 0 on a constant, exact on linear functions in the gradient and the normal derivative, and
exact on quadratic ones in the Laplacian.** One that misses by more than a hundredth of what its weights add up to is
refused, whichever construction gave it. `exact=False` says that the rows are consistent without being exact, and
`folded` names those that a condition is folded into, as in `PositiveLaplacianWithAdvectionFans`'s rows at a wall, which
are a difference not divided by the distance. Both are checked on a constant alone.

### A shared Dirichlet condition

On a shared condition `DIRICHLET(g)` is $u = g$ for the HJB and an exit, $m = 0$, for the FP, which does not read $g$. To
prescribe a density $m = g$ at a wall, give FP-FDM or FP-FEM its own `boundary_conditions`. The other FP solvers refuse it.

### A shared Neumann condition

On a boundary condition that the HJB and the FP share, a NEUMANN face is the HJB's: $\partial u / \partial n = g$, the cost at
the wall per unit of boundary local time.

- **`NEUMANN(0)` is the reflecting pair:** the FP reads it as zero total flux, $J \cdot n = 0$, as it reads `NO_FLUX`.
- **`NEUMANN(g)` with $g \ne 0$ is refused at the FP**, since $g$ says nothing about the agents' mass at the wall. A value
  that is not provably zero, such as a callable, counts as $g \ne 0$. Leave it on the shared condition for the HJB, and give
  the FP solver its own: `boundary_conditions=no_flux_bc(...)` for reflected agents.
- **A NEUMANN handed to an FP solver itself** would mean $\partial m / \partial n = g$, which none implements, so it is refused,
  $g = 0$ included. A reflecting wall there is `NO_FLUX`.

The owner is `bc_utils.fp_view_of_shared_bc`.

### A Robin condition at the FP

On a shared condition a ROBIN face is the HJB's, $\alpha u + \beta\, \partial u / \partial n = g$, and is refused at the FP
whatever its coefficients. The FP solver is given its own.

**An FP Robin condition is one on the total flux** $J = \alpha^* m - \nabla (D m)$: `ROBIN(alpha, beta, g)` means
$J \cdot n = (D / \beta)(\alpha m - g)$. With $g = 0$ it is an exit at a finite rate, $J \cdot n$ proportional to $m$. It is not
$\alpha m + \beta\, \partial m / \partial n = g$ where the drift crosses the wall.

- **In a coupled solve** an exit at a finite rate is the HJB's `ROBIN(alpha, beta, g)` on the shared condition, where
  $g / \alpha$ is the cost of leaving, and `ROBIN(alpha, beta, 0)` with the same $\alpha$ and $\beta$ given to the FP solver. The
  FP half is then the adjoint of the HJB half: agents leave at the rate $D \alpha / \beta$ per unit of $m$. As $\alpha / \beta$
  grows it becomes the Dirichlet exit.
- **FP-FDM and FP-FEM take it,** and every other FP solver refuses it. FP-FDM takes it on its implicit step, with $D$ at the
  node and $g$ a number or a function of $t$ and $x$; a $g$ that is not 0 is refused beside a volatility that reads $m$.
  FP-FEM takes it for a constant $D$ and a constant $g$.
- **HJB-FDM and HJB-FEM take the HJB's.** HJB-GFDM takes $\alpha = 0$, $\beta = 1$ alone.
- **With $\alpha / \beta < 0$ the step has to be short.** Agents then enter in proportion to $m$, and both $m$ and $u$ grow
  from the wall. With $k = |\alpha / \beta|$ and no drift the rate is $D k^2$ on a half-line, and at most $D (k^2 + 2 k / L)$
  between two such walls at a distance $L$. A drift into the wall adds to it. An implicit step is right only where $\Delta t$
  times the rate is well below 1, and a longer one can give a wrong result without an error: halve the step and compare.
- **$\beta = 0$ is a Dirichlet condition,** and is refused under this name.

### A prescribed flux at the FP

`FLUX` prescribes the total flux, $J \cdot n = q$, with $J$ of § *Volatility and diffusion* and $n$ the outward normal: mass per
unit time per unit of boundary measure, positive outward. $q = 0$ is `NO_FLUX`. It is a condition of the FP alone: the FP solver
takes it as its own `boundary_conditions`, and a shared condition that carries one is refused.

FP-FDM and FP-FEM take it, and every other solver refuses it (#2581). A step changes the mass by exactly
$-\Delta t \int_\Gamma q(t_{k+1})\,dS$, on the scheme's own quadrature of the face, where no face is Dirichlet, no source is
given and no value is clipped.

**A flux that takes the density negative is refused** at the step where the negative part passes the fraction
`MAX_CLIP_MASS_FABRICATION` of the mass (`refuse_what_a_flux_takes_negative`). Negative
values that the scheme makes without the flux are the scheme's (§ *The measure*).

### A capacity-limited exit at the FP

A `flux_capacity` $c$ on an exit caps its outflow per unit of boundary measure: $m \ge 0$, $J \cdot n \le c$ and
$m\,(c - J \cdot n) = 0$ at each node of the exit, so what exceeds the cap queues inside the domain.

- **It is for an FP solve on its own.** A coupled solver refuses an FP solver whose boundary condition carries one: with an HJB
  that reads $u = g$ at the exit the pair is not an equilibrium, since as $c \to 0$ the exit becomes a wall for the FP and stays
  an exit for the HJB. An object of yours that wraps such a solver and hides its boundary condition is not seen. The
  class of a wrapper of any FP solver defines `prescribed_density`, if only to forward it, since a coupled solve that starts cold
  asks for it.
- **FP-FDM alone takes it,** on a `DIRICHLET` exit with value 0 of its own `boundary_conditions`, with `divergence_upwind`, where
  every face that meets the capped one is `NO_FLUX`. Within each implicit step a node whose outflow would exceed the cap takes
  the flux $c$, and the step is solved again until none does. Everything else is refused by name (#2581, #2575).
- **A corner governed by a `NO_FLUX` face** is a wall node, so the cap holds on the face less that corner's half cell.

### What is not settled here

Where ghost cells lie on vertex- and cell-centred grids is open (#1456).

---

## 11. Component ownership

Each parameter of a problem belongs to exactly one component:

| component | holds | parameters |
|---|---|---|
| `Model` | the game rules | `hamiltonian` or `lagrangian`, `volatility`, `volatility_kind`, `coupling_cost`, `terminal_coupling`, `discount_rate` |
| `Conditions` | the problem data | `u_terminal`, `m_initial`, `T` |
| domain | the spatial arena | the grid or geometry |
| `MFGProblem` | the assembly | `model` + domain + `conditions` + `Nt`, and `source_term_hjb` and `state_penalty` |

`Conditions` holds **callables**, not arrays, so the same conditions work at any resolution. $T$ is physics and belongs to
`Conditions`; $N_t$ is discretisation and belongs to the assembly.

**To vary a problem, replace a whole component:** `with_model`, `with_domain`, `with_conditions`. A single field changes through
`dataclasses.replace` on `Model` or `Conditions`, which are frozen.

### A problem's inputs are given to its constructor

**A problem is what its constructor was given.** What a route needs comes through an argument, and nothing else on the problem
decides a solve:

- **An assignment to an input is refused at its own line**, with the argument that gives it: `problem.T = 2`,
  `problem.volatility = ...`, at any time. So is any other name, a private one included, after the constructor has returned;
  set your own data in a subclass's constructor before `super().__init__()`, or, in the components= form, keep it in
  `MFGComponents(parameters=)`.
- **A subclass that overrides a name the library reads off a problem is refused when a route is built**, with the argument to use:
  `H`, `hamiltonian_class`, `running_cost`, `get_m_initial`, `get_u_terminal`, `get_boundary_conditions`, `volatility` and the
  others of `INPUTS` in `core/route_inputs.py`. So are the names it once read, such as `hamiltonian`, `terminal_cost`, `rho0` or
  `sigma`.
- **No solve reads a method that you name `m_initial`, `u_terminal`, `coupling_cost`, `potential`, `source_term_hjb` or
  `state_penalty`**, and none says so. Give those to the constructor. A name with a leading underscore can be the library's own.
- **What the problem derives is its own.** It builds the Hamiltonian that the routes read once, with the soft wall in it, and
  leaves the components as you gave them, so a second problem can start from them. A Hamiltonian taken from a built problem's
  `hamiltonian_class` that has a soft wall in it is refused as an input: use `problem.components.hamiltonian` and give the
  wall as `state_penalty=`.

A write past these, by `object.__setattr__` or through `vars(problem)`, is not refused.

*Not yet met (#2684):* in the model/domain/conditions form a domain without boundary conditions, such as an implicit domain,
a point cloud or some meshes, has no argument for them. `problem.components.boundary_conditions` may be assigned after
construction there. The network solvers refuse it, and `with_model`, `with_domain`, `with_conditions` and `solve(Nt=)` do
too, since they would drop it.

*Not yet met (#2429):* `Model(lagrangian=...)` cannot be assembled yet. `Model` has the default volatility 0.1, the
components= form 0.0. There is no stationary (ergodic) problem.

The older **components= form**, `MFGProblem(geometry=, components=, T=, Nt=, …)`, also exists (#2184). `volatility=`,
`volatility_kind=` and `diffusion=` are arguments of `MFGProblem` in that form only.

---

## 12. Names

`potential` is $V$, `coupling` is $f$, `source_term_hjb` is $S$, `volatility` is $\Sigma$, `diffusion` is $A$, `control_cost`
is the control-cost object and `lambda_` its scalar weight.

- **The terminal cost $g$ has two names:** `u_terminal`, the attribute, and `U_terminal`, the solver method's parameter.
- **Case follows the owner.** Attributes of `Conditions` and `MFGProblem` are lowercase whatever they hold:
  `conditions.u_terminal` is a callable and `problem.u_terminal` an array. Uppercase is for the array parameters of solver
  methods.
- **`control_cost` is also an older spelling of `lambda_`** on a control cost's constructor. Giving both scalars raises. *Not
  yet met (#2429):* it emits no warning.
- **`obstacles`** are regions of the geometry. A penalty is `state_penalty`, and an obstacle on $u$ is
  `constraint=ObstacleConstraint(...)`.

### Symbols or words

- **A symbol for the horizon and the discretisation:** `T`, `Nt`, `Nt_points`, `dt`, `tSpace`, `Nx`, `Nx_points`; and
  `lambda_`. Inside an algorithm a local name may be the symbol of the formula (`p`, `dx`).
- **A word for configuration and for the model's terms:** `max_iterations`, `tolerance`, `relaxation`, `potential`, `coupling`,
  `volatility`, `diffusion`, `discount_rate`. A new scalar coefficient takes a word too.

*Not yet met (#2429):* `VariationalMFGComponents` calls the volatility `noise_intensity`, and
`MFGProblem.get_diffusion_coefficient_field` calls it `override`.

### Removed

Before 1.0 a name the library no longer wants is deleted, not deprecated. Passing one raises Python's own `TypeError`, or a
`ValueError` on `PicardConfig`; reading one raises `AttributeError` or `ImportError`. **Assigning one to a solver succeeds
and does nothing**, as `solver.damping_factor = 0.3`; on a problem, on what a built problem holds and on the configuration
classes it raises.

**`components.parameters` is free-form, and no solve reads it.** It refuses 14 names that once configured a problem, such as
`hamiltonian`, `potential`, `running_cost`, `m_initial`, `Nx` and `xmin`, and accepts any other: `parameters={"sigma": 0.5}`
changes nothing.

| removed | use |
|---|---|
| `sigma` (the agents' volatility, on every public API), `problem.sigma` | `volatility` |
| `sigma_kind` | `volatility_kind` |
| `sigma_at_n` | `volatility_at_n` |
| per-solve `volatility_field`, `volatility_matrix`, `diffusion_field`, `tensor_diffusion_field` | `volatility=` with `volatility_kind=` |
| `problem.volatility_field`, `problem.diffusion_field` | `problem.volatility`, `problem.diffusion` |
| `obstacle=` | `state_penalty`, or `constraint=ObstacleConstraint(...)` |
| `MFGComponents(potential_func=)` | the Hamiltonian's `potential=`, e.g. `SeparableHamiltonian(potential=...)` |
| `MFGProblem(gamma=)` | the Hamiltonian's `coupling=` (with `coupling_dm=`) |
| `problem.f_potential`, `problem.gamma` | nothing |
| `damping_factor`, `damping_factor_M`, and a number as `damping=` | `damping=`, a `DampingPolicy` |
| `relaxation`, `relaxation_M`, `relaxation_schedule`, `relaxation_schedule_M` (FixedPointIterator); `learning_rate_schedule`, `initial_learning_rate`, `min_learning_rate`, `damp_value_function` (FictitiousPlayIterator); `picard_damping` (NewtonMFGSolver); `relaxation` (MultiPopulationIterator) | that route's constructor `damping=`, a `DampingPolicy` |
| `PicardConfig`'s `relaxation`, `relaxation_M`, `relaxation_schedule`, `relaxation_schedule_M` | `PicardConfig.damping` |
| `adaptive_relaxation`, `adaptive_relaxation_decay`, `adaptive_relaxation_min`, `use_anderson`, `anderson_depth`, `anderson_beta` (FixedPointIterator); `PicardConfig`'s `adaptive_relaxation`, `anderson_memory`; `AndersonAccelerator` | nothing: Aitken relaxation is the default |
| `MFGComponents(u_final=)` | `u_terminal=` |
| `velocity_field=` on `FPFDMSolver.solve_fp_system` | `drift_field=` |
| `m_initial_condition=`, `m_initial=` | `M_initial=` |
| `drift_field=` for the value function, on `FPParticleSolver`, the semi-Lagrangian FP solver, `FPNetworkSolver` and the weak-form family | `potential_field=` |
| `drift_is_precomputed=` of `FPParticleSolver.solve_fp_system` | nothing: `drift_field=` is the drift |
| `ControlCostBase.control_cost` | `lambda_` |
| `TensorProductGrid.num_points` | `Nx_points`; the `num_points=` argument stays |
| `problem.spatial_discretization` | `problem.geometry.Nx` (intervals) or `problem.geometry.Nx_points` (points); the `spatial_discretization=` argument stays and counts intervals |
| `OptimizationSense`, `sense`, `sense_sign` | nothing (§ *The library minimises*) |
| `AdjointConsistentProvider`, `NormalDriftProvider` | nothing |
| `BCValueProvider`, `BaseBCValueProvider`, `ConstantProvider`, `is_provider`, `resolve_provider`, `BCProviderState`; `BoundaryConditions.has_providers` and `with_resolved_providers`; `MFGProblem.using_resolved_bc`; the `state=` argument of `BCSegment.get_value`, `segment_value`, `boundary_value` and `segment_robin_coefficients` | nothing: a boundary value is a constant or a callable g(t, x) |

`sigma` stays the parameter of another distribution or kernel: the jump width of `GaussianJumps`, a blur's width. Some names still say `sigma` and hold the diffusion or a covariance (#2426).

---

## 13. Not settled here

Open, or not stated anywhere. This page makes no claim about them.

- The Lévy compensator convention of the jump models.
- The ground cost of optimal transport, and how it scales with the horizon.
- Boundary data when $\Sigma = 0$, where the equation degenerates and fewer conditions are admissible.
- The sign and the normalisation of the reported Nash gap.
- Ghost cells on vertex- and cell-centred grids (§ *Geometry*).
