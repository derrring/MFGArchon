# Conventions

MFGArchon commits to one convention per question, and this file is where each one is stated. Code,
docstrings and tests cite it **by section name**, never by line number, and do not restate the rule
they cite. `AGENTS.md` points here rather than repeating it.

Each rule keeps at most a one-line reason, where the rule would otherwise read as arbitrary. The
history behind a rule — what was refuted, which incident produced it — lives in the issue that
settled it, not here.

Where the code does not yet meet a convention, the section says so and points at the issue that
tracks it — **#2429** lists them, linking each gap that has an issue of its own — rather than stating
a rule the code breaks.

---

## 1. The library minimises

Every cost functional in MFGArchon is **minimised**. There is no optimisation-direction parameter,
no `sense` keyword, and no maximisation mode.

A maximisation problem is negated before it reaches the library:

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

Stating the problem as a minimisation is the user's step, and deliberately theirs: every sign inside
the library is then fixed.

---

## 2. The HJB equation, and the sign of every term in it

### The canonical equation

$$
-\,\partial_t u \;+\; H(t, x, \nabla u, m) \;-\; \operatorname{tr}\!\bigl(A\,D^{2}u\bigr) \;=\; 0,
\qquad u(T, x) = g(x)
$$

$u(t,x)$ is the value function (cost-to-go), $H$ is the **Hamiltonian** and not the running cost,
$g$ is the terminal cost, and $A$ is § *Volatility and diffusion*'s second-order coefficient. In one
dimension with scalar volatility the third term is $\tfrac{\sigma^{2}}{2}\,\partial_{xx}u$. This is
the viscosity-solution form, and solver residuals are assembled in exactly this arrangement.

### One rule fixes every sign

> **A positive value of any term makes that state more expensive.**

$$
H(t, x, p, m) \;=\; H_{\text{control}}(t, x, p) \;-\; V(t, x) \;-\; f(m)
$$

so, moving the data to the right-hand side,

$$
-\,\partial_t u \;+\; H_{\text{control}} \;-\; \operatorname{tr}\!\bigl(A\,D^{2}u\bigr)
\;=\; V \;+\; f \;+\; S .
$$

A large potential $V$, a crowded coupling $f$ and a positive source $S$ each raise $u$. They are
costs, in the same sense as the terminal condition $g$.

- **$V$ is a cost.** Agents avoid large $V$; an attractive well is a *negative* potential.
- **$f(m)$ is a congestion cost.** Agents avoid crowds where $f$ increases in $m$, and
  $\partial H / \partial m = -f'(m)$.
- **`source_term_hjb` keeps its sign** and is the same sign as everything beside it.

**Three cost channels enter $H$.** `potential` is $V$; `state_penalty` is a cost-signed soft wall
composed into $V$ (`V + state_penalty_scale * state_penalty`); `coupling` is $f$. `state_penalty` and
`state_penalty_scale` are read **once, at construction**; a route built afterwards refuses either set after
construction, by name, and one set after a route is built is not seen by that route (#3021; #3018, § *A problem's
inputs are given to its constructor*).

The library's `SeparableHamiltonian` takes the coupling as $f(m)$, a function of the density alone.
An $x$-dependent interaction goes through $V$ or through `source_term_hjb`.

The FP drift does not move with these signs: $\alpha^* = -D_pH$ depends only on the control part.

### The Hamiltonian is where the sign lives

`SeparableHamiltonian.__call__` returns the full combination above (`HamiltonianBase.__call__` is
abstract). No solver keeps its own sign for a part of it: a constant $c$ added to $V$ moves $u(0)$ by
$+cT$ in every solver family that reads the problem's $H$.

How the solvers use it differs, and the difference is part of the convention:

- The Newton and explicit assemblies — FDM, GFDM, WENO, the weak-form family and `NetworkHJBSolver` —
  add $H$ whole.
- HJB semi-Lagrangian's update assembles the running cost at the optimal control from the same object, as
  $p \cdot \partial_p H - H$. `diffusion_method='canonical_cs'` hand-codes the quadratic running cost in its objective,
  so it takes only a `SeparableHamiltonian` with a `QuadraticControlCost`, and refuses any other Hamiltonian when built.
- The policy-iteration assemblies assemble control cost $+\,V + f$ as a running cost:
  `HJBGFDMSolver(inner_solver="howard")` takes each part from the same Hamiltonian object;
  `NetworkPolicyIterationHJBSolver` recomputes the built-in quadratic control cost itself and refuses a
  custom Hamiltonian.
- `HJBHowardSolver` used directly takes its running cost and feedback law from the caller and never
  reads the problem's $H$.
- On a network, a custom `hamiltonian_func` is the whole cost-signed $H$; passing
  `node_potential_func` or `node_interaction_func` alongside it raises.

### Lasry–Lions monotonicity is a condition on $f$, never on $H$

$$
\int \bigl(f(x, m_1) - f(x, m_2)\bigr)\,\mathrm{d}(m_1 - m_2)(x) \;\ge\; 0
$$

State it on the coupling function. Because $f$ sits inside $H$ with a minus sign, the same condition
read off $H$ has the opposite sign, and reading it off $H$ is how a well-posedness claim gets
inverted.

**Aggregating (crowd-seeking) models are legitimate.** They violate this condition, uniqueness is
not claimed for them, and the library does not check it either way.

### The source term

- **`source_term_hjb(t, x, v, m)` receives one level of the density**, the step's $m^{n+1}$
  (§ *The density the HJB step reads*), not the full $(N_t+1, N_x)$ trajectory. A callback that slices internally
  slices twice.
- **Every HJB solver accepts a source and adds it, except three, and those raise
  `NotImplementedError` rather than drop it.** The two network HJB solvers do not name `source_term`.
  `HJBHowardSolver` names it and refuses it: a source enters Howard through its constructor's
  `running_cost`, and `HJBGFDMSolver(inner_solver="howard")` does that conversion for a composed
  source.
- **A $p$-dependent coupling must not be routed through the source.** The FP drift is derived from
  $D_pH$, and a $p$-dependence the Hamiltonian does not see cannot appear in it.
- For a repulsive interaction energy $F[m]$, with its strength inside $F$, the source is
  $S = +\,\delta F/\delta m$, cost-signed like everything else here. `create_lions_source(F, ...)`
  returns exactly this.
- **`Model(coupling_cost=...)` is that source, bound by the library** (#1642). The value is a
  specification, `InteractionCost(kernel)`, `PotentialCost(V)` or their sum. `MFGProblem` binds it
  on its grid and measure (`problem.coupling_energy`), and the HJB carries
  $\delta F/\delta m$ at each density slice, summed with the Hamiltonian's own $f$ and with
  `source_term_hjb`. On a `TensorProductGrid` the problem binds it. HJB-GFDM, which evaluates its
  source at its collocation points, reads $\delta F/\delta m$ there: $V(x)$, or the grid's quadrature
  applied at $x$. A weak-form HJB solver refuses a problem bound on a grid. Off a grid the HJB solver
  binds it on its own points and weights: HJB-FEM P1 on its dofs with the mesh's own
  measure, on a triangle, quad, tetrahedron or hexahedron mesh or a generated `Mesh1D` (#1642 stage 1b-2, #3065). HJB-FEM
  refuses it at construction at a higher order; the meshless Galerkin solver, which is experimental (§ *The meshless Galerkin pair is experimental*), refuses it at
  construction. A solver or loop that
  binds none refuses it by name at solve time. On a network it is refused when the problem is built.
- **`Model(terminal_coupling=...)` is its terminal counterpart G** (#1642). It takes the same
  specifications. The terminal condition is then $u(T, x) = g(x) + \delta G/\delta m$ at $m(T, \cdot)$,
  the density of the HJB solve it is the terminal of, cost-signed as $g$ is;
  `problem.terminal_value(m_T, binding=...)` is its one owner. On a `TensorProductGrid` the problem
  binds it (`problem.terminal_energy`). Off a grid, as $F$ is, it is held by the problem
  (`problem.declared_terminal_coupling`) and bound by the HJB solver beside $F$, on the same points
  and weights: HJB-FEM P1 on its dofs (#1642, stage 1b's G line). HJB-FEM P2 and the meshless
  Galerkin solver refuse it at construction, and a solver or loop that binds none refuses it by name
  where it reads $u(T)$. It is refused by name on a network and in `MultiPopulationIterator`.

### Worked example — 1-D LQ Riccati

Validation probes use this, and the ansatz normalisation is load-bearing. Terminal cost
$u(T,x) = \tfrac12 (x - x_c)^2$, pure LQ ($H = \tfrac12|\nabla u|^2$, $\sigma = 0$, no coupling, no
potential, no source). Substituting $u(t,x) = P(t)(x-x_c)^2$ — **not** $\tfrac12 P(t)(x-x_c)^2$,
which gives a different Riccati equation — into the canonical equation:

$$
P'(t) = 2P(t)^2, \qquad P(T) = 0.5,
\qquad\text{so}\qquad P(t) = \frac{1}{4 - 2t} \ \text{ at } T = 1 .
$$

| quantity | value |
|---|---|
| $P(T)$ | 0.5 |
| $P(0)$ | 0.25 |
| $u(0)/u(T)$ at an off-centre probe | **0.5** |

**Probe off-centre.** At $x = x_c$ the factor $(x-x_c)^2$ vanishes and $u \equiv 0$ for all $t$, so a
centred probe cannot distinguish a correct solver from a broken one.

### Backward-sweep direction — and its hypothesis

**With $V = f = S = 0$ and $\sigma = 0$**, the residual gives $\partial_t u = H_{\text{control}} \ge 0$,
so $u_n \le u_{n+1}$, strictly where $|\nabla u| > 0$: the cost-to-go shrinks backward in time as
control acts. That is the worked example above.

**Any of those hypotheses failing reverses it.** A positive $V$, $f$ or $S$ adds to $\partial_t u$
with the opposite sign and $u$ can increase backward in time; so can diffusion against convex
terminal data. The sign of $g$ is irrelevant — it does not enter $\partial_t u$ at all. Do not use
this direction as an acceptance criterion outside the stated hypotheses.

### The density the HJB step reads

**HJB step $n$ reads the density $m^{n+1}$.** Step $n$ computes $u^n$ from $u^{n+1}$, for $n = N_t - 1, \dots, 0$,
and $m^{n+1}$ is the level the FP step from $t_n$ to $t_{n+1}$ solves for. Every density a coefficient of step $n$
reads is that one: the Hamiltonian's and the coupling's, `cross_density`, the density a volatility reads, and the
density of a source the library composes (the problem's `source_term_hjb`, `Model(coupling_cost=...)`, a graph node's
coupling). The velocity of that FP step, $-H_p(\nabla u^n, m)$ as `compute_fp_velocity_field` builds it, reads it
too.

Its owner is `density_the_hjb_step_reads(M, n)` in `mfgarchon/alg/numerical/hjb_solvers/base_hjb.py`. It returns
`M[n + 1]` and refuses a step whose level the array does not hold. Every HJB solver of the library reads it. The level
is what an HJB solver owes when it is paired with the library's FP solvers, and a solver written outside the library
calls the same function.

The FP step is implicit, so $m^{n+1}$ is the density that weighs step $n$ when the two halves are paired. With the
HJB's density at that level, the difference of two discrete solutions with the same data satisfies the discrete form
of the Lasry–Lions identity, and a monotone coupling gives the discrete pair at most one solution. With the density at
$m^n$ the identity keeps a term with no sign. The two levels differ by $O(\Delta t)$ in the coupling.

- **Every stage of a multi-stage or adaptive step reads the step's $m^{n+1}$**: HJB-WENO's stages and sub-steps, HJB-SL's
  sub-steps, and the network HJB's integrator at every time in $[t_n, t_{n+1}]$. So the coupling enters at first order
  in time whatever the order of the stages.
- **The value function a composed source reads**, the other regimes' or nodes' $u$ in a cross term, is read at the
  level the source's `t` rounds to, and each solver calls the source at its own time: $t_n$ for FDM, GFDM and the
  weak-form family, the later end of the step or sub-step for SL, the stage time for WENO. So the level of that $u$
  differs between solvers by up to one.
- **A `source_term` handed straight to an HJB solver** is called with `(t, x)` at the solver's time. The step is handed
  only to a source defined in the library.

*Not yet met (#2429, #3224): the FP half's own reads.* An FP solver that evaluates a coefficient with a density reads
the one it holds when its step starts, $m^n$, where HJB step $n$ reads $m^{n+1}$:

- a volatility that reads $m$, in FP-FDM and the particle solver;
- a user's `drift_field(t, x, m)`, in FP-FDM and the particle solver;
- the `optimal_control` of a Hamiltonian that FVM, the particle solver or the weak-form family (FEM, meshless
  Galerkin) reads from $u$ itself, and the network solver's rates. FVM, the particle solver, FEM and meshless
  Galerkin each refuse `CongestionHamiltonian` by name; a subclass of `SeparableHamiltonian` whose `optimal_control`
  reads `m` is handed $m^n$;
- a density-dependent `source_term_fp`, which reads the previous sweep's density at the level its `t` rounds to.

For those the two halves of a step read densities one level apart.

---

## 3. Hamiltonian and Lagrangian

### Duality

$$
H(t, x, p, m) \;=\; \sup_{\alpha}\,\bigl\{\, -\,p \cdot \alpha \;-\; L(t, x, \alpha, m) \,\bigr\}
$$

with the **minus** sign on $p \cdot \alpha$. This is the form under which

$$
\alpha^{*}(t, x, p, m) \;=\; -\,D_p H(t, x, p, m)
$$

holds for **every** $L$, and it is the identity the feedback law is computed from throughout the
library. `legendre_transform` on a Hamiltonian or a Lagrangian means this formula.
`LagrangianBase.conjugate_argmax` returns $\partial H/\partial p$ — the **negated** maximiser — and
`optimal_control` returns the maximiser $\alpha^*$ itself.

Minimisation alone does not fix this form. $H = H_{\text{control}} - V - f$ takes minimisation, the sup above and
cost-signed $V$ and $f$ (§ 2) together. The same minimisation written as $\inf_\alpha\{p\cdot\alpha + L\}$ gives
$V + f - H_{\text{control}}$, and reading $V$ and $f$ as rewards, as mechanics reads $L = T - V$, gives
$H_{\text{control}} + V + f$.

The plain convex conjugate $L^{*}(p) = \sup_\alpha\{p\cdot\alpha - L(\alpha)\}$ is a different
function: $H(p) = L^{*}(-p)$. The two agree exactly when $L$ is even in $\alpha$ — every quadratic,
$\ell^1$ and symmetric bounded-control cost here — and disagree as soon as $L$ carries an odd term
such as a drift penalty $b\cdot\alpha$.

### The separable case

For $L(t,x,\alpha,m) = \ell(\alpha) + V(t,x) + f(m)$ with $\ell$ convex,

$$
H(t,x,p,m) \;=\; \ell^{*}(-p) \;-\; V(t,x) \;-\; f(m),
$$

and for $\ell(\alpha) = \tfrac{\lambda}{2}|\alpha|^{2}$ this is $H_{\text{control}} =
|p|^{2}/(2\lambda)$ with $\alpha^{*} = -p/\lambda$.

A control cost stands for its Hamiltonian only where the library ships both: a `SeparableHamiltonian`
or `QuadraticMFGHamiltonian` and a cost of a class the library ships, each of that class exactly and
neither instance holding an attribute its class also defines (#3092); a cost `regularize()`
wraps stands for it only when the wrapped cost does (`_why_not_as_it_ships`, #2914; user ruling, 2026-11-11, for the readers
of a Lagrangian built on the cost). HJB-SL's `canonical_cs` and `BaseHJBSolver._control_cost_lambda`
read the cost's `lambda_` there only; the derivation builds a Lagrangian on the Hamiltonian's cost, potential
and coupling there only, so a separable problem's `MFGProblem.lagrangian_class` is `None` elsewhere, whether it
was described by a Hamiltonian or by a `SeparableLagrangian`; and HJB-SL's DPP path (a non-smooth separable
Hamiltonian), HJB-GFDM's `inner_solver='howard'` and `stencil=PositiveQPFan()`, and
`HJBHowardSolver(discretisation='guarded_fan')` read the cost, or the Lagrangian built on it, there only,
and refuse a subclass or a user's cost elsewhere, stating what was run.

**A problem described by a Lagrangian solves the Hamiltonian the library builds from it** (#3092): the
`SeparableHamiltonian` on a `SeparableLagrangian`'s control cost, potential and coupling, and
`DualHamiltonian(L)` for any other `LagrangianBase`. It reads neither `as_hamiltonian` nor `legendre_transform`;
both stay methods a user can call, and each returns what the problem builds. Beside that Hamiltonian a route
prices one Lagrangian, `MFGProblem.lagrangian_class`, chosen by one rule for both descriptions: for a separable
game, the `SeparableLagrangian` the library builds on the Hamiltonian's own cost, potential and coupling, where
the cost stands for it as above; for another `LagrangianBase`, the one given, where neither its class nor its
instance overrides `conjugate_argmax` or `evaluate_hamiltonian`; otherwise none. It is not, in general, the
object the problem was given. A `SeparableLagrangian` subclass is refused at class creation, and so is a
`LagrangianBase` subclass that defines `legendre_transform`.

**A `SeparableHamiltonian`, `QuadraticMFGHamiltonian`, `SeparableLagrangian` or `DualHamiltonian`, of that class
exactly, refuses every attribute write once constructed**, with a `TypeError` naming the attribute (#3092). A copy
of one, made by `copy.copy`, `copy.deepcopy` or `pickle`, is not sealed: it accepts writes until a problem holds it.
The Hamiltonian a problem solves and the Lagrangian a route prices beside it hold one set of objects. To change
anything, build a new description and a new problem from it. A subclass's instances are not sealed at their
construction; once a problem holds them, they refuse writes as below.

**What no route reads.** These are accepted and read by nothing on a problem's route:

- a `__call__` assigned, before the problem is built, on the instance of a Lagrangian of another class than those
  four, since Python reads `__call__` on the type;
- an `effective_domain` or `lagrangian` assigned on a control cost's instance before the problem is built. The
  cost is then not as shipped, so no Lagrangian is built beside its Hamiltonian: HJB-SL refuses that Hamiltonian
  where it is non-smooth, HJB-GFDM's `inner_solver='howard'` and `stencil=PositiveQPFan()` refuse it,
  and the other routes read the Hamiltonian's closed forms. `effective_domain()` then reports a set no route reads.

**After the build, every object a problem holds refuses writes** (#3092 stage 1b). As `MFGProblem.__init__` returns, and
as a pickled problem is loaded, the problem walks what it holds: its components; the Hamiltonian and Lagrangian its
routes read, and what they hold, such as a control cost, a coupling cost, an energy, a kernel, a noise process or a
bound callable; its geometry, with the geometry's boundary conditions, their segments, and its mesh or network data; and
a user's subclass of any of these whose class refuses writes once held. Each such object then refuses every attribute
write and delete, private names and an assignment to `__dict__` included, with a `TypeError` naming its class and the
attribute, and each list, dict or set it holds refuses every in-place change, with a `TypeError` naming the holder's
class and the attribute. An object of a class the library defines that neither refuses writes once held nor is a frozen
dataclass is sealed: the build swaps its class for a subclass with the same name and module that refuses writes, so
`isinstance(obj, C)` holds while `type(obj) is C` is False, and `pickle.dumps(type(obj))` raises `PicklingError`. The
build refuses, with a `TypeError` naming the class, the reason and where the problem holds it, such an object it cannot
seal: a dataclass whose generated `__eq__` compares classes, a pydantic model, an object whose class, or a library class
it derives from, defines `__new__`, one with no `__dict__`, and one whose class refuses a subclass. A problem therefore
cannot hold an `MFGLogger`, whose `__new__` returns the process's one logger, which sealing would seal for the process.
The build also refuses a mutable container of another type: a subclass of list, dict or set, a `deque`, a `bytearray`,
an `array.array`. The problem and its components refuse an assignment as § *A problem's inputs are given to its
constructor* says, with a `NotImplementedError`, and the problem now refuses private names too; a delete on either
raises the `TypeError`. A library mixin's method that writes on a built problem is refused as the problem's own
assignment is, `enable_logging()` and `enable_timing()` included. A held object of a library class that writes its own
state after the build refuses that write, naming the class and the attribute.

The objects are the caller's own, not copies, except the components, which are the problem's own (§ *A problem's
inputs are given to its constructor*), and the arrays (below). After a problem is built from
`Model(hamiltonian=H, ...)`, a write to `H.control_cost.control_cost` is refused. To change anything, build a new
object and a new problem from it. A copy of a held object, made by `copy.copy`, `copy.deepcopy` or `pickle`, accepts
writes until a problem holds it; a copy of a sealed object is of its own class `C`. A copy of a built problem, made
any of those ways, holds what it carries as the problem does. A pickle of a problem that holds a sealed object names
`mfgarchon.core.build_walk._new_object` as what constructs that object, so it loads only with a version of the library
that defines that name.

**The geometry and its boundary conditions are held too** (user ruling, 2026-12-17). Once a built problem holds a
geometry, every write to it is refused, whichever method makes it: `set_boundary_conditions`, an assignment to
`boundary_conditions`, `mark_region`, a graph geometry's node conditions and `create_network()` among them. The
runtime update of a grid's boundary conditions (#625) and a graph geometry's late node conditions (#1471) therefore
end on a geometry a built problem holds. A grid that built one problem takes no boundary conditions for the next:
build a new grid, and a new problem from it. One late path stays, the components' `boundary_conditions`, which a
problem reads on a geometry that declares none (#3018).

**What the build changes.** The build copies each array held by the problem or by an object it walks, and makes the
copy read-only. After `MFGProblem(model=model, ...)`, `model.volatility` is that copy, not the array
you passed. Writing your array afterwards changes neither the model nor the problem, and an in-place write to the
problem's own, such as `problem.m_initial *= 2`, raises numpy's `ValueError: output array is read-only` and changes
nothing. To solve with other values, build a new model and a new problem.

The build copies each array the problem holds once. The extra memory is therefore the bytes of those arrays. While
the caller keeps its own, the memory of the arrays it passed is doubled. An array the library built read-only
(`TensorProductGrid.coordinates[*]`, the three energies' `_w`, `QuadraticInteractionEnergy._nodes`) is copied as
well.

A list, dict or set a built problem holds keeps its type: it is a `HeldList`, `HeldDict` or `HeldSet`, which is an
instance of, and compares equal to, a list, dict or set with the same items, and refuses every in-place change. A
copy, by `copy.copy`, `copy.deepcopy`, `pickle`, a slice, `.copy()` or an operator such as `+` or `|`, is the plain
type and accepts changes. The problem's `spatial_bounds` is a tuple of `(min, max)` pairs where you or the geometry
give a list, and its `spatial_shape` a tuple.

A sparse matrix the problem holds is stored canonically: duplicate entries are summed and the indices sorted. Its
`nnz` and the order of its `data` and `indices` can therefore differ from the matrix you passed. Its values are the
same.

**What is not refused:**
- a write made past the class: `object.__setattr__`, `object.__delattr__`, an item of `vars(obj)`, an attribute of
  a function object, a function's closure cell, an item of a `functools.partial`'s `keywords`, and a call through a
  base type's own method, such as `list.append(held, x)` or `dict.__setitem__(held, k, v)`. Python gives a class no
  hook on these;
- a write to a class, which changes the library's code for every instance;
- a value the problem does not hold, such as a global or a closure variable your callable reads, or the dict behind
  a `mappingproxy` you pass. Routes read it at each call;
- an object of a class the library does not define, a subclass you define on a library class included unless that
  class refuses writes once held, such as the energy your own coupling cost's `bind` returns or your own subclass of
  `NoiseProcess`. The build does not enter such an object, so the arrays, lists, dicts, sets and library objects it
  holds are not copied, held or marked through it, and a write to one of them after the build is not refused. A
  geometry's sparse matrices (`scipy.sparse`) are such objects. Their arrays are read-only copies, but an attribute
  of the matrix itself can still be reassigned. A network's `igraph` graph is another, which the network reads only
  while it is built;
- a problem loaded through a subclass's `__setstate__` that restores by `self.__dict__.update(state)` without
  calling `super().__setstate__(state)`. Neither it nor anything it holds is marked.

Without the refusal, a write after the build was read by some routes and not others. Two examples, measured on #3092
before stage 1b: HJB-SL and HJB-FDM were built on a problem whose `SeparableHamiltonian` holds a
`BoundedControlCost`, and a narrower cost's methods were then assigned on the cost's instance. An `effective_domain`
changed HJB-SL's solution and left HJB-FDM's unchanged; an `evaluate`, `dp` and `optimal_control` together did the
reverse.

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
  two bounded ones do.
- **A set that depends on $t$, $x$ or $m$** is a Hamiltonian of your own: a control cost is handed $p$ alone.

### A Lagrangian's numerical Legendre step

A `LagrangianBase` subclass gives the library its $H$ in one of two ways (#3092; user ruling, 2026-12-11, #3088
comment 7615370272):

- **The closed form.** Override `conjugate_argmax`, which returns $\partial H/\partial p$ and which
  `optimal_control`, `evaluate_hamiltonian` and `DualHamiltonian` read. Overriding it does not admit `proximal`'s
  search: override `proximal` as well for its closed form. `SeparableLagrangian` is this case, from its control cost.
- **The declaration.** Set `convex_in_alpha = True` on the class, or on an instance whose convexity depends on a
  parameter. The default bodies of `conjugate_argmax` and `proximal` then run the numerical step, a local search over
  $\alpha$ (bounded Brent in 1-D, L-BFGS-B in $d \geq 2$) over `control_bounds()`, or over the fallback box
  $(-10, 10)$ when it returns `None`.

On an $L$ convex in $\alpha$, every local maximum of $-p\cdot\alpha - L$ is the supremum, so a search that converges
finds it; on a non-convex $L$ it can stop at a local maximum. In $d \geq 2$, L-BFGS-B can also stop without
converging on a convex $L$ with a kink, such as $\sum_i \lvert\alpha_i\rvert$ at $p = 0$, and the owner then raises
`ConvergenceError` (#2644). So without the declaration the step is refused, with a `TypeError` naming the class, the
routine and both ways in: where the problem is built, by `DualHamiltonian` for a Lagrangian that does not override
`conjugate_argmax`, and at each call of a default body. Only `True` or `False` is read; another value, `numpy.True_`
or `1` among them, is refused by name. **A false declaration is its author's** (user ruling, 2026-12-12, on the same
comment): the library does not check convexity.

The step reads one point: a `p` (for `proximal`, a `z`) of two or more dimensions is refused with a `ValueError`,
and `DualHamiltonian` declares `reads_a_batch` False. A maximiser on the edge of the fallback box is refused, since
that box is not the control set. `DualLagrangian` declares itself convex: its $L$ is a supremum over $p$ of
functions affine in $\alpha$.

A `SeparableLagrangian` subclass is refused at class creation: a problem described by one solves the
`SeparableHamiltonian` on its control cost, potential and coupling, and reads none of its methods
(§ *The separable case*).

### One drift, one owner

The Fokker–Planck drift has one owner, the Hamiltonian's control cost, and no solver keeps its own
copy. Solvers that advect with $-c\,\nabla u$ read $c$ from `fp_drift_coefficient(problem)`; FVM, FEM,
meshless-Galerkin (experimental, § *The meshless Galerkin pair is experimental*) and, for a separable $H$, the particle solver take $\alpha^*$ from `H.optimal_control`
on their own basis.

`fp_drift_coefficient(problem)` resolves in this order:

1. A Hamiltonian and its quadratic cost exactly as the library ships them → $1/\lambda$, taken from the
   cost's field. **This is the path a well-formed problem takes.** As shipped means the class
   `SeparableHamiltonian` or `QuadraticMFGHamiltonian` exactly, the cost a `QuadraticControlCost` exactly,
   and neither instance holding an attribute its class also defines (`drift_is_the_control_costs`, through the one
   owner of "as the library ships it", `_why_not_as_it_ships`; #2914).
2. A `SeparableHamiltonian` with a `QuadraticControlCost` that is not as shipped → **raises**, stating
   what was run and why it is not as shipped (#2900, #2914). A subclass, a wrapper or an instance entry is
   not certified whatever it serves; a library class patched at run time is unsupported (#2917).
3. A `SeparableHamiltonian` that is *not* quadratic → **raises**. The scalar form $-c\,\nabla u$ does
   not represent that optimal control.
4. Any other Hamiltonian, and a problem with none → **raises** (#2977): $c$ is read from a quadratic
   `SeparableHamiltonian`'s control cost alone, and nothing else decides one.

### What optimal_control and dp return

A control has $p$'s shape: `HamiltonianBase.optimal_control` and `ControlCostBase.optimal_control`
both say "same shape as p". So does $\partial H/\partial p$: `HamiltonianBase.dp` says $(d,)$ for a
point and $(N, d)$ for a batch, and `ControlCostBase.dp` says "same shape as p". Every library read
that uses what `optimal_control`, `evaluate_optimal_control`, `dp` or `evaluate_dp` returns passes it
through one owner, `checked_control` in `core/hamiltonian.py`, which refuses another shape. The
refusal names the reader, the source and its method, the shapes of $p$ and $m$ it handed, and the
shape that came back (#2875). A return numpy cannot read as an array is refused too, and one of
another shape that is not an array of numbers, such as `None`, is named as such rather than as a
shape; at a 0-d $p$ such a return passes the owner and fails at the reader's first arithmetic. Two
construction checks read `dp` for other facts and do
not pass through the owner: the comparison of a batch read with its points, and the type check. No
reader takes a return of another shape by reshaping, broadcasting or indexing it; a reader may still
reshape what the owner has checked, as the 1-D velocity route ravels its $(N, 1)$. Refused with it
are the
returns of another shape that once read right by accident: on FEM a transposed one; $(N,)$ for $p$
of shape $(N, 1)$; $(1, N)$ for $p$ of shape $(N,)$ or $(N, 1)$; and on the network solvers a longer
return, of which they read the first entries. So are those that were silently wrong: on FEM a return
of another size, on meshless Galerkin (experimental, § *The meshless Galerkin pair is experimental*) a transposed one, and on the network policy-iteration HJB a
shorter one. For `dp`, refused are the returns that read right by accident on HJB-FDM, HJB-SL, the
weak-form FEM Newton and HJB-GFDM's `JointSOCP` Newton: $(N,)$ for $p$ of shape $(N, 1)$; $(1, N, d)$
for $(N, d)$; $(1, N)$ for $(N, 1)$; and, at construction, where `validate_hamiltonian_consistency`
reads `dp` at a point, $(1, d)$ for a point $p$ of shape $(d,)$ and $()$ for one of shape $(1,)$. On
`CongestionHamiltonian`, which divides its cost's `dp` by the congestion factor, a cost's return of
shape $(1,)$ for any $p$, which that division broadcast, is refused before the division. So are
those that were silently wrong: a return of another size on HJB-FDM's $n$-D linearised operator, and
a transposed one on HJB-SL at $d = 2$ (#2875). Since #2901's stage 1c-i the same check reads the control
at a point too, so a control of shape $(1, d)$ for $p$ of shape $(d,)$ is refused at construction.

The value and $\partial H/\partial m$ are one value per point, of $m$'s shape: `HamiltonianBase.__call__`
returns shape $()$ at a point, where $m$ is a number, and shape $(N,)$ for a batch of $N$, and
`HamiltonianBase.dm` the same. `checked_value`, beside `checked_control`, shares its contract table and
the form of its refusal, and admits no other shape: each of the library's own Hamiltonians returns
$()$ at a point (measured at 45fe3298 in #2901's stage 1c-i). In 1c-i only
`validate_hamiltonian_consistency` reads through it, so at construction a value or a `dm` of shape
$(1,)$ at a point is refused, though the solvers read such a value right by accident; the solvers'
own reads of the value come with #2875's stage 3.

*Not yet met (#2875): the form of $p$.* Until #2875's stage 3 sets it, FVM's 1-D wrap face hands a
0-d $p$, and the library's own control and `dp` answer it with shape $(1,)$, since they hand
`np.atleast_1d(p)` to the cost. `checked_control` admits that return and gives it back 0-d. When
stage 3 lands, no read hands a 0-d $p$, and the admission goes.

### What construction compares

The HJB solvers read a Hamiltonian's `__call__` and `dp`, and the FP solvers read its `optimal_control`,
so a problem's construction compares them (#2901). `validate_hamiltonian_consistency` holds `dp` and `dm`
to central differences of `__call__`, and the control to $-\partial H/\partial p$, at every probe
$(t, x, m, p)$:

- $t$ at $0$, $T/2$ and $T$;
- $x$ at the node nearest the centre of the grid's box and, along each axis, the two end nodes nearest
  it, then the $3$ nodes `spread_samples` picks ($4$ in 3-D), at most $2d + 4$ nodes ($2d + 5$ in 3-D). On a
  uniform grid the centre and the ends are where a term such as $\sin(2\pi x)$ takes one value, so a read
  frozen at one node passes there;
- $m$ at $0.5$ and $1$;
- $p$ with component $k$ a scale times $(-1)^k (1 + 0.3 k)$, the scale in $0$, $0.4157$ and $-1.3691$,
  so every component is probed at both signs and at a magnitude of its own.

It refuses on an exhibited witness: a gap above $10^{-2}$ relative and $10^{4}$ times the differencing
roundoff, at a probe where $H$ is smooth. A disagreement between or beyond the probes is not seen: in 1-D a control equal to
$-\partial H/\partial p$ for $|p| \le 2$ and clipped beyond passes, since no probe's $|p|$ there exceeds $1.3691$. Every source is
read through one reader, and what it returns through the owner of its shape (above). A source that
cannot be evaluated at a probe is warned about and skipped there. $H$, `dp` or the control that cannot
be evaluated at any probe at which it could be read is refused; `dm`, which no grid solver reads, is
warned about. On a network geometry nothing is probed here (below).

The solvers read the Hamiltonian after the soft wall is composed into its potential, and they read it
through its doors. HJB-SL's `_sl_value_update` hands `evaluate_H` and `evaluate_dp` one point, the HJB
batch paths hand them a batch of rows, and `evaluate_optimal_control`'s one reader,
`compute_fp_velocity_field`, hands it a batch. So construction compares that Hamiltonian's doors with
their methods, `__call__`, `dp` and `optimal_control` (`refuse_a_hamiltonian_whose_reads_disagree`,
#2901), in the forms their readers hand them, at $0$, $T/2$ and $T$, at the probe nodes above with the
node where the wall is largest added under a wall, and at the six $(m, p)$ above:

- on a batch: six batches per time, each row of the door's read compared with the method read at that row
  alone. Row $i$ of batch $j$ reads probe $\sigma((i + j) \bmod 6)$, with $\sigma$ ordering the six so
  that $p$ runs $a, b, c, b, c, a$: every (node, probe) pair falls in exactly one batch, and two nodes read
  different $p$ in at least one batch. With more than six rows, two nodes whose indices differ by $6$ read
  the same probe in every batch. A row at which the method cannot be read is left out and warned about, so
  a batch holds every probe node, three or more on every grid but a one-dimensional grid of two nodes,
  which gives two, less the rows left out. A batch left with fewer than two rows is not handed, and its
  readable pairs are not compared on a batch. Rows left out can also leave two nodes together only in
  batches where they read the same $p$; a sweep found that in 3-D alone;
- at a point, for `evaluate_H` and `evaluate_dp`: the door read alone at each row, as `_sl_value_update`
  hands it, against the method there.

`evaluate_H` and `__call__` are one function, so a difference beyond roundoff between them is refused.
`dp` and the control may be finite differences of $H$, as `HamiltonianBase`'s are, and then carry $H$'s
roundoff divided by the step (measured $2.2 \times 10^{-10}$ between `dp` on a batch and at its rows, on
values of order $1$). So their doors are refused above the consistency check's noise floor, row by row,
$10^{4}\,\varepsilon \max(1, |H|) / h$ with $|H|$ at that row (taken as $1$ where it is not finite) and $h$
the Hamiltonian's `finite_diff_eps`, or the consistency check's step where it has none: about
$2.2 \times 10^{-6}$ at $|H| \sim 1$ and the default step. A large $H$ at one row loosens no other row; at a
row, a door that differs from its method by less than its floor is not seen. A door that raises where its
method reads is refused too, naming the reader that hands it that form, except on a batch when the
Hamiltonian declares `reads_a_batch` False: that is the declaration holding, and since no solver reads the
flag its batch paths will raise there at solve time, so that batch is not compared. A disagreement on a
batch is refused whatever the flag says. `dH_dm` and `evaluate` are not compared, since no library caller
reads them. A disagreement between or beyond the probes is not seen.

`validate_composed_wall` reads the wall back through `__call__` at the same probes: the walled `__call__`
minus the unwalled one must be minus the wall's change of the potential, and a gap above the witness
margin is refused. So a `__call__` written without the potential is refused wherever the wall is nonzero
on the grid.

On a geometry whose declared type, `geometry_type`, is `NETWORK`, nothing in this section is read. The network solvers
hand $x$ a node, and $p$ and $m$ one entry per node, so a grid probe hands a form none of them hands, whatever the
Hamiltonian is or how its methods are bound. A network Hamiltonian's sources are compared nowhere, and need no
comparison. With the built-in control, `__call__`, the rates `optimal_control` returns and `source_term` come from one
formula. With a custom `hamiltonian_func`, `__call__` reads that function, and both readers of the rates,
`FPNetworkSolver` and `NetworkPolicyIterationHJBSolver`, refuse it (#1545), so the two never meet in a solve. A problem
on a network takes a `NetworkHamiltonian`, which it binds to its geometry, and refuses by name, when it is built, any
other Hamiltonian, and a subclass of it until #2901 states which of its methods the network solvers read (#1472). A
method replaced on a `NetworkHamiltonian` instance is not refused: replacing an attribute is outside the declared API,
whose inputs are the constructor's fields. No network solver reads `dm` or `dp`. Every other declared type keeps the probes (#2901, stage 1c-iii).

### What construction refuses as non-finite

A value or callable the caller supplies that is NaN or infinite where the solvers will read it is refused where it
enters, naming it (#2974). `MFGProblem` reads each once: the coupling costs and what takes $v$ right after it binds
the costs, and everything else after it has built `m_initial` and `u_terminal`. It reads only at a state that every
`NumericalScheme` that solves the problem hands that callable, through the function the solve reads it with, and
handed what the iterator's cold start hands. A recording census of `problem.solve(scheme=...)` over the enum found
these states, and a test holds the reads inside them for every member. A solver built by hand and handed to
`problem.solve` (expert mode), and the iterator's warm start, which `problem.solve` does not offer, are outside it:

- $T$, `m_initial`, `u_terminal`, a scalar or array volatility and `state_penalty_scale`, whole;
- **times**, nodes of the problem's time grid only, $t_n = n\,\Delta t$ for the $N_t$ it was built with:
  - the interior nodes $t_1$, $t_{\lfloor N_t/2 \rfloor}$ and $t_{N_t-1}$, which every scheme reads;
  - with $t_0$ for the potential and the Hamiltonian's other time-dependent sources, a callable volatility and a
    boundary callable, which every scheme that takes them reads there;
  - `source_term_hjb`, `coupling_cost` and `source_term_fp` at the interior nodes alone: the semi-Lagrangian schemes
    read the first two at $t_1, \dots, T$, and the finite-volume ones the third at $t_0, \dots, t_{N_t-1}$;
  - `terminal_coupling` at $T$ alone.

  $T/2$ is read only when it is one of these nodes. `solve(Nt=...)` builds the problem again with that $N_t$, and the
  rebuilt problem is read on its own grid;
- **space**: the probe nodes above that lie off the box's boundary. On a grid that is every node a solve reads but a
  Dirichlet node, which is handed its callable and imposes its value; on a mesh whose boundary is not the box, some of
  them lie on the mesh's boundary, which the solve reads too. There the owner reads a callable volatility,
  `source_term_hjb`, `source_term_fp`, `state_penalty`, and every source a Hamiltonian or a Lagrangian holds, such as
  `potential`, `coupling` and `congestion_factor`, named by the operator the caller gave: a potential as the
  Hamiltonian's evaluation reads it, a density term as that evaluation reads it on a batch. A boundary segment's
  callable value is read at the boundary probe nodes it governs, where its type reads its value (`FIELDS_READ`): a
  NO_FLUX or REFLECTING segment's is not read, as its constant is not;
- **$m$ and $v$**: the first Picard iteration hands the HJB the initial density at every $t_n$, and $v$ the terminal
  value at it, `terminal_value(get_m_initial())`: `u_terminal`, plus the terminal coupling's derivative where one is
  declared. From $t_1$ on, a node the FP solver's step prescribes holds that value instead
  (`BaseFPSolver.prescribed_density`, #2991); under `problem.solve` that is a node of a Dirichlet face, which the FP
  reads as an exit, so 0. There the owner reads the initial density where the first iteration hands 0: in
  `terminal_coupling` and what takes the $v$ it makes, judged at every node at $T$ (below), on a grid too; at a probe
  node on a mesh whose boundary is not the box; and in a callable that reads the density beyond its own node, such as
  a nonlocal `coupling_cost`. A `terminal_coupling` that is non-finite at that value, such as $G'(m) = \log m + 1$ at
  an exit, passes construction and is refused where the HJB reads $v$ on the first iteration ("`U_terminal` is
  non-finite", #2975; run with HJB-FDM under `problem.solve`; user ruling 2026-11-24). The first iteration hands the
  FP the initial density, with $v$ only at $T$. So a callable that takes them is read with those values at its nodes.
  A `source_term_fp` that takes $v$ is not read, since no finite-volume scheme reads it at $T$; and where a terminal
  coupling is declared off a grid, which the problem does not bind, $v$ is the HJB solver's binding's, and nothing that
  takes $v$ is read;
- `coupling_cost` as its derivative at the initial density (`_coupling_part`), and `nonlocal_operator` applied to that
  $v$, each evaluated on the whole grid and judged at the probe nodes off the boundary, as above; `terminal_coupling`
  through `terminal_value`, at $T$, at every node, since at $T$ the terminal value is the solution;
- **on a network**:
  - a `NetworkHamiltonian`'s `node_potential_func` at $t_0$, the one grid time both network HJB solvers read;
  - a `NodeBC`'s callable value at up to five of its nodes (the first, the last and three spread between), at the HJB
    side's times, which policy iteration hands it.

A scalar held by an object that exists before any problem is refused where that object is built:
- a control cost's `lambda_`;
- `BoundedControlCost`'s `max_control` (NaN; $+\infty$ means unbounded);
- `QuadraticMFGHamiltonian`'s `coupling_coefficient`;
- a radial kernel's parameters: NaN in any, and an infinite amplitude or exponent. An infinite length scale is the
  constant kernel it tends to, and an infinite softening the zero one, and each solves as that limit;
- a boundary segment's constant in a field its type reads (`FIELDS_READ`), NaN or infinite or a number no float holds:
  the value of a Dirichlet, Neumann, Robin or flux segment, and a Robin segment's `alpha` and `beta`. A NO_FLUX or
  REFLECTING segment imposes a zero flux whatever value it carries, and the extrapolations carry none; a
  `NodeBC`'s constant value.

Each of these checks reads its value as numpy reads it as a float, so a one-element array or a `Fraction` is judged as
its number.

A return that holds no number (`None`) is judged as the reader construction reads it through converts it:
- **refused by name:** a held potential and a held density term, each read as the Hamiltonians' evaluation reads it;
  `source_term_fp`, read as FP-FVM, FP-SL and the weak-form FP read it; and the wall and the coupling costs, read
  through the functions the solve reads them with. These convert as numpy does, so a `None` is NaN;
- **left to its reader:** `source_term_hjb`, a callable volatility and a network's `node_potential_func`. They are read
  as they return, and their readers at use raise on a `None`.

A source that is `None` where construction reads it is refused whichever reader the solve then uses. Not every reader
converts as numpy does: FP-FDM raises on an FP source's `None`, and some readers of a potential or a density term raise
on it too. The semi-Lagrangian HJB solver with a non-smooth control cost (`BoundedControlCost`, `L1ControlCost`) reads
the potential through `SeparableLagrangian`'s own call, which raises; `problem.solve`'s semi-Lagrangian pair refuses
such a problem at its FP half whatever the potential. Which reading of a `None` is right for a Hamiltonian's return is
#2901's, where the readers that disagree are listed.

A volatility handed to `solve_hjb_system` or `solve_fp_system` is refused there. Construction reads the sources a
Hamiltonian or Lagrangian class declares in `HELD_SOURCES`, and `QuadraticMFGHamiltonian`'s constructor refuses a
`coupling_coefficient` that is NaN or infinite. A held source is read as a potential or a density term, by the
slots it declares. One declared with any other slots raises when a problem is built on a grid with a probe node off the
boundary, naming the class and the parameter. On a grid with an axis of 2 nodes held sources are not read, and none
raises; on a grid a source with node slots is skipped (#2972's pairing), and on a network only node slots are read.

A Hamiltonian's own `__call__`, `dp` and `optimal_control` take $p$, which construction does not know, so they are not
read here. `validate_hamiltonian` refuses a `__call__` that is NaN or infinite at one state: $t = 0$, the centre probe
node off the boundary, $p = 0$, and $m$ the value of `m_initial` there. That state is inside the reads above in $t$, $x$
and $m$, so a source the Hamiltonian holds is refused first, by name. $p = 0$ is the check's own, and no solve need hand
it: an own `__call__` NaN only at $p = 0$ there is refused, as one NaN only at $p = 0$ and $m = 1$ was before. The
comparison above checks the three methods against each other, and a non-finite value at its probes is not refused:
`validate_custom_functions` records it as a warning in its result, which construction does not report.

Not seen here:

- **a source finite at these reads and non-finite elsewhere**:
  - at a boundary node, which the solve reads under no-flux, and at a Dirichlet node, whose value does not reach the
    solution;
  - at an interior node that is not a probe node;
  - at another time, $m$ or $v$, or at a state the solve reaches.

  A coupling NaN only at $m = 0.5$, or only at $m = 1$ where `m_initial` is never $1$, builds;
- **an own `dp` or `optimal_control` that is non-finite**, and an own `__call__` non-finite away from its one state
  (#2975);
- **at $N_t = 1$**, `source_term_hjb`, `source_term_fp` and `coupling_cost`, since there is no interior time node;
- **a `source_term_fp` that takes $v$**, and a source NaN only at $t_0$ (`source_term_hjb`, `coupling_cost`) or only
  at $T$ (`source_term_fp`), which a scheme that solves the problem does not read;
- **on a grid with an axis of 2 nodes**, which has no probe node off the boundary, what is read there: a callable
  volatility, every source a Hamiltonian or a Lagrangian holds, `source_term_hjb`, `source_term_fp`, `state_penalty`,
  `coupling_cost` and `nonlocal_operator`. The arrays and scalars, `terminal_coupling` and a boundary segment's callable
  are read as on any grid;
- **a NO_FLUX or REFLECTING segment's value**, a constant or a callable, which its type does not impose;
- **where a terminal coupling is declared off a grid**, what takes $v$: the problem binds no terminal coupling there,
  and the $v$ the first iteration hands is the HJB solver's binding's;
- **a problem solved by an expert-mode solver**, at a state that solver reads and no scheme of the enum does, or from
  the iterator's warm start (`set_warm_start_data`);
- **on a network, a source that takes $p$ or $m$** (`hamiltonian_func`, `node_interaction_func`): the network solvers
  are handed those by their caller, not by the problem;
- **on an implicit domain**, which draws its points afresh at each read of its grid (#2778), the callables. No node
  there pairs with an entry of `m_initial`, so only the arrays and scalars are read. A Hamiltonian's sources are read
  only through its `__call__`, by `validate_hamiltonian`, at a node of its own draw with $m = 1$;
- **an input no solver reads**, such as `dm`;
- **a source whose read raises, a `None` from a source read as it returns (`source_term_hjb`, a callable volatility,
  `node_potential_func`), and a boundary condition its owner refuses**, which are left to their readers at use.

What the solve reaches is the next section's fact (#2975, #2976).

### What the solve refuses as non-finite

A non-finite value a solver reads makes the solve raise at the step whose result it reaches, or at the decision it
enters, naming the first non-finite value that step read and where. A value the step reads and discards is not judged:
a Dirichlet row its condition overwrites, the repeated endpoint of a periodic grid where the step drops it, a time level
no step reads. An entry
is discarded when the step's result does not depend on it for any value, NaN included: a zero weight discards a finite
value but not a NaN, so a NaN multiplied by a boundary value of 0 reaches the result and is named. One
function decides it, `refuse_a_non_finite_read` (`mfgarchon.utils.non_finite_read`), and it raises one error,
`NonFiniteReadError`, a `ValueError`: "{solver}: {name} is non-finite where it reads it: {bad} of {n} values, the
first {value}, at {where} (#2975)", where the value is `nan`, `inf` or `-inf`.

Where a value is judged:

- **at the door, the solution's own row**: each concrete `solve_hjb_system` reads `U_terminal` (the weak form its
  deprecated `U_final_condition_at_T` where `U_terminal` is None, which is then the row), and each `solve_fp_system` reads `M_initial` (the particle FP also `initial_particles`),
  before any work (#2976), as the solver will hold it. FP-FDM's level 0 is `M_initial` at every node, a Dirichlet
  wall's included; an uncapped exit lets that content out as the first step's outflow (`initial_density_as_held`,
  #2984). Every other
  array a door is handed, `M_density`, `U_coupling_prev`, an array `drift_field` or `potential_field`, is judged by the step
  that reads it;
- **HJB-FDM's Newton step** (`FDM_UPWIND`, and FVM's HJB half), on a step that fails: the residual is assembled again
  at the state the step's first residual reads, its start state, and the first non-finite row it keeps is named by the
  value the step read there. In 1-D the start state is $U$ at $t_{n+1}$. On two or more
  dimensions it is the iterate Newton starts from, the previous Picard pass's $U$ at $t_n$, which is named first, as
  `U_coupling_prev`. The reads, in the order the residual assembles them:
  - the volatility;
  - the wall, `state_penalty`, and each potential the Hamiltonian holds;
  - the density handed to the step, `M_density`, and the populations' rows beside it, where they entered the
    Hamiltonian's value: that value is finite with 1.0 in place of the non-finite density. A density the Hamiltonian
    does not read at that row is discarded, and not named;
  - each density term the Hamiltonian holds, then its value, which is what an own `__call__` gives;
  - the source by its part: `source_term_hjb`, `coupling_cost`, `nonlocal_operator`.

  A row non-finite with every read finite is a failed step, and #2644's policy reports it;
- **the Hamiltonian's `dp`**, where that step's matrix reads it, in every dimension: at a node that is not
  Dirichlet, with $p$ finite there and the residual finite everywhere. A $\partial_p H$ written so that it divides 0 by
  0 at $p = 0$, such as $p/\lvert p\rvert^{1/2}$ for $H = \lvert p\rvert^{3/2}/1.5$, is refused at the first such
  node. Return its value there, 0 for this $H$, or, where `dp` is a `HamiltonianBase` subclass's own, leave it out, and
  the library differences $H$. The step tests its stop before it builds the matrix, so an iterate it accepts reads no
  `dp`. The linearised operator that `BlockIterator(adjoint_mode="jacobian_transpose")` transposes reads `dp` at the
  accepted $U$, and refuses it the same at a node off the boundary;
- **the matrix that `HJBFDMSolver(jacobian=...)` returns**, in every dimension: an entry that is NaN or infinite in
  the row of a node that is not Dirichlet, with the residual finite everywhere;
- **the obstacle of `HJBFDMSolver(constraint=...)`**, where a projection onto the constraint reads it: that of
  `U_terminal` at the door, then each time step's. A node where the value is finite and its projection is not is named.
  An obstacle that binds nowhere there, $-\infty$ below or $+\infty$ above, moves nothing and is not refused, nor is one
  at a node outside the constraint's `region`;
- **FP-FDM's and FP-FVM's time step**, on a step whose result is non-finite. The step's reads, in the order it reads
  them: the velocity (`drift_field`, or the optimal control the coupling hands), $U$ (`potential_field`) or a callable
  drift's output; the volatility or its tensor; the source. The step runs again with every non-finite entry set to 0,
  and the smallest prefix of those entries, in reading order, that makes the result non-finite again is found by
  bisection. A re-run asks only whether a non-finite read reaches the result, so it runs none of the step's checks of
  whether the solution is admissible (the tensor's PSD check, the flux check, the capped-node check): 0 can make a
  solution inadmissible where the read's value would not, and such a check's refusal would leave in place of the
  naming. A new re-run keeps to this (`refuse_the_first_read_that_entered`). A NaN or an infinity does not cancel
  through the step's sums, products and linear solves, so that prefix ends at the first entry that entered, and the
  entry is named at its node or face; FP-FVM names a face velocity formed from `potential_field` beside the two nodes
  and the values it was formed from. A result still non-finite with every entry at 0 was computed from finite reads,
  and only that check names the CFL condition. Within the step:
  - both FP-FDM steps take a volatility array that varies, or holds a non-finite entry, to the Ito branch, where each
    entry enters its own column. The test reads the volatility only where the step's matrix reads it
    (`volatility_varies`): at the implicit step, the nodes its kept rows read, which leaves out a periodic repeated
    endpoint and a Dirichlet node no kept row reads, such as the corner of a 2-D grid whose walls are all Dirichlet; at
    the explicit step, every node but a periodic repeated endpoint. `ptp > 1e-12` read a NaN as uniform, and the
    row-scaled branch dropped it. A finite volatility that varies only at nodes the step does not read takes the
    row-scaled branch, which differs from the Ito branch there by rounding;
  - FP-FDM's capped exit switches a node's row by its outflow, which reads that node's wall row (the volatility, $U$
    or the face velocities), $m$ and the source. The switch is part of the step: a non-finite outflow is the step's to
    name, where `> cap` read it as under the cap;
  - a volatility tensor's PSD check judges its finite matrices only; a non-finite entry is the step's to name;
- **at a decision a value enters before the step has a result**:
  - FP-FVM's sub-step count reads each face velocity's outflow rate;
  - HJB-SL's CFL number on a grid of two or more dimensions reads the foot velocity, the Hamiltonian's `dp`, naming the
    density first where it entered;
- **the network FP's transition rates** out of each node, after the value field (`potential_field`) they are read from,
  each entry named by its own node and the rate that reads it ("at node 4, read for the rate out of node 1 into node
  4"). A node with no neighbours has no rate out of it, and its value is not read;
- **where it is read**, for three reads that enter by definition, or whose decision consumes every entry:
  - a boundary value, through `_read_constant`, at construction (`BCSegment`, `NodeBC`, and `MFGProblem` through them)
    and during the solve. The public functions that call its readers are `boundary_value`, `segment_value`,
    `segment_robin_coefficients`, `NodeBC.get_value`, `set_dirichlet_nodes`, `set_source_nodes`,
    `create_graph_applicator` (its `boundary_value` and `source_value`), `GraphApplicator.from_network_geometry`,
    `GraphApplicator.apply` and `apply_direct`, `PreallocatedGhostBuffer.update_ghosts`, `bc_to_topology_calculator`,
    `ImplicitApplicator.apply`, `MeshfreeApplicator.apply`, `apply_field_bc` and `apply_particles`, the FEM's
    `assemble_robin_terms`, and, reading a segment's Robin coefficients, HJB-FDM's `compute_hjb_residual`,
    `compute_hjb_jacobian` and `solve_hjb_timestep_newton`, and `HJBGFDMSolver.solve_hjb_system` and
    `HJBHowardSolver.solve_hjb_system` (GFDM's Robin rows).
    A value of a type the reader cannot read keeps its `NotImplementedError`;
  - a `volatility=` override array. It decides the diffusion branch before any step runs (scalar, field or tensor;
    diagonal or not; equal to the volatility the solver was built with or not), and that decision consumes every
    entry;
  - the iterator's initial mass, a sum that every entry enters.

Stated limits:

- a non-finite Hamiltonian only at a state the Newton step's own iterates or trials reach goes to #2644's policy, and
  is not named: the start state reads it finite;
- on the FP's step, a NaN that entered beside a failure computed from finite reads is not named: the result stays
  non-finite with every non-finite entry at 0, and the CFL message reports the step;
- where the Hamiltonian's value is non-finite with 1.0 in place of the density too, or the Hamiltonian raises there, the
  test cannot tell whether the density entered, so the density is not named, and the next read in the order is;
- a read a naming makes that fails with a computation's error (a `ValueError`, `RuntimeError` or `ArithmeticError`),
  such as a callable it re-evaluates, is not named, and the order goes on to the next read; with none named, the step's
  own failure stands, #2644's `ConvergenceError` for a failed Newton step. A `NonFiniteReadError`, a refusal of a
  callable (`CallableRefusedError`, § *A body must read a batch and a point the same*) and a programming error are let
  out (`run_a_naming_read`).

Not read here yet (#2573): FP-SL, the particle FP, HJB-FEM, the weak-form FP, GFDM, Howard, the two network HJB
solvers and the meshless solvers (experimental, § *The meshless Galerkin pair is experimental*) beyond their doors;
HJB-WENO's source, which it refuses only at the next stage and under the Hamiltonian's name; and HJB-SL's source in
either dimension, added after the value update, its one-dimensional path and its stochastic, Carlini–Silva and DPP
steps, whose naming is #2993's to plan. There a non-finite value reaches the solution and comes back non-finite, or the
solve raises naming something else.

HJB-SL's step on a grid of two or more dimensions, under each `diffusion_method` but `stochastic`, judges its result
and not the read: after the diffusion solve and the source, and on a sub-step after its boundary write, a non-finite
result raises a `ValueError`, "Semi-Lagrangian solver failed at time step n/N, substep k/K with NaN/Inf values. …"
after a sub-step, or "Semi-Lagrangian solver failed at time step n/N with NaN/Inf values. Possible causes: …" after a
whole step. A value
the step discards does not reach it, such as a wall row a sub-step's no-flux write overwrites after the update. Naming
the read behind it is #2993.

### What the Fokker–Planck solver receives

Two channels, and each FP solver declares which one it reads (`_drift_convention`):

- **`potential_field` carries the value function $u$.** On the default path — a smooth separable
  $H$ — the coupling layer passes `potential_field=U` to every FP solver that has that parameter, and
  the solver forms the drift itself. FP-FDM and the semi-Lagrangian solver form $-c\,\nabla u$, the
  control cost's drift, and say so by `_forms_its_drift_from_u`. FVM, the particle solver and the
  weak-form family read `optimal_control`.
- **`drift_field` carries a velocity $\alpha^*$.** The coupling layer computes it from
  `optimal_control` for a non-smooth or non-separable $H$, and passes it only to a solver whose
  convention is `VELOCITY` (FDM, FVM, and a subclass of `BaseFPSolver` that declares none; FP-GFDM was the third,
  withdrawn in #2583). Between walls its shape is `(Nt + 1, N - 1)` on a 1-D grid of `N` nodes, one value per face, and
  `(Nt + 1, d, *grid shape)` in $d \geq 2$ dimensions, component $i$ 0 at the last node of axis $i$.
  `compute_fp_velocity_field` builds it at the faces FP-FDM's divergence-upwind stencil reads
  (#2904): along each axis, the face $(i + 1/2)$ between node $i$ and the node across it, the face
  across a periodic wrap included, on the walls the FP solver solves with. Which axes wrap, and over
  how many distinct nodes, it reads from the grid's owner `periodic_axis_spans` (§ 8), as FP-FDM's
  stencils do. At a face the normal component of $p$ is the stencil's forward difference across the face, each other
  component the mean of the two nodes' centred differences, and $m$ the mean of the two nodes; a
  node a wrapping axis repeats carries its twin's face. Whatever the face values, the flux form
  conserves mass on no-flux and periodic walls, and FP-FDM's velocity step, implicit upwind, kept
  the density non-negative at every Courant number measured, from 0.2 to about 1000 (1-D and 2-D,
  no-flux and periodic walls, quadratic, L1 and congestion controls). What the face values decide is
  consistency: on an axis that does not wrap, the transverse components of $p$ are second-order
  accurate at the face where the axis has three nodes or more, and first order where it has two. The
  builder refuses a periodic axis whose period and spacing fit neither layout (`periodic_layout`), and
  a grid periodic on some axes only. On a 1-D grid it also refuses a wrapping axis of $n$ nodes whose last
  node is distinct from node 0: it has $n$ faces, and FP-FVM reads $n$ values as velocities at the nodes (#2910).
- **A separable $H$ not as the library ships it** (#2900, #2914; `drift_is_the_control_costs` is
  false) is not driven by $-c\,\nabla u$. A solver that reads `optimal_control` gets it as $u$, as
  any separable $H$. A solver that forms $-c\,\nabla u$ gets it as a velocity only on a closed
  set: a tensor grid periodic on every axis or on none, whose every face is `NO_FLUX`, `DIRICHLET` or
  `FLUX`, handed the density trajectory of shape `(Nt + 1, *grid shape)`, one
  population above 1-D. Where FP-FDM's step reads no velocity (a tensor volatility that is not
  a constant diagonal, or a scheme other than `divergence_upwind`), its #1632 guard refuses the
  velocity at the first FP solve, after one HJB solve, naming why. In 1-D a multi-population solve
  reads each population at its own density (#2335). #2904's and #2915's censuses measure FP-FDM's velocity route equal to its value-function
  route on each of those wall kinds (#2908, #2915).
  Anywhere else it is refused, as it is by every consumer that takes the value function only and
  forms $-c\,\nabla u$ itself: the semi-Lagrangian solver, FP-FDM handed `potential_field=U`
  directly, `FPFDMSolver.build_advection_operator` (which `BlockIterator(adjoint_verify=True)`
  checks against), `HJBFDMSolver.build_advection_matrix`, and
  the meshless Galerkin HJB solver's streamline diffusion when `streamline_diffusion_scale > 0` (experimental,
  § *The meshless Galerkin pair is experimental*).
  A plain subclass of a shipped class is refused there too, though it serves the library's
  control: the rule checks types (#2914). Each of these refusals states what was run and on
  what, and why it refuses, and names no other scheme. FP-FDM's #1632 guard, which refuses a
  velocity its step would not read, names the scheme that reads one.
- **The FP solvers that read `optimal_control` themselves,** and what each one refuses, as its own
  refusals state it. For the step from $t_n$ to $t_{n+1}$ each of them but FP-FDM hands it the time
  $t_n = n\,\Delta t$, $u^n$ as $p$ (its gradient; on FVM its normal derivative at each face; on the
  network its value at every node), and
  the density it holds at step $n$, at the points where it reads the control, in the shapes of the
  table below (#2903):
  - **FVM** (`FPFVMSolver`; `FVM_UPWIND`, `FVM_MUSCL`) reads it at its faces, from $u$, with the mean
    of the two cells' densities. It refuses walls that are not one uniform condition, Dirichlet walls,
    a volatility that is not one constant, and, on its value-function route, a control cost that is
    not quadratic (#1542).
  - **The particle solver** reads it for a separable $H$ at the particles, with its grid density at
    step $n$ read there, in its CPU loops and its GPU loop alike. It refuses a control cost that is
    not quadratic (#1542).
  - **The weak-form family** (FEM, meshless Galerkin) reads it at FEM's quadrature points or at the
    meshless nodes, with the density there. The meshless HJB with `streamline_diffusion_scale > 0`
    forms $-c\,\nabla u$ for its stabilisation, and refuses such an $H$ there.
  - **The network solver** (`FPNetworkSolver`) reads it node by node, with the density at every node.
  - **FP-FDM** reads it as a velocity inside the set above.

  The shapes each hands, $d$ the dimension and $N$ the points it reads at:

  | Solver | `x` | `p` | `m` |
  |---|---|---|---|
  | FEM | a tuple of $d$ arrays, each (elements, quadrature points) | ($d$, elements, quadrature points) | (elements, quadrature points) |
  | meshless Galerkin | a tuple of $d$ arrays, each $(N,)$, the nodes | $(N, d)$ | $(N,)$ |
  | particle, $d = 1$ | a tuple of one array, $(N,)$, the particles | $(N,)$ | $(N,)$ |
  | particle, $d \ge 2$ | a tuple of $d$ arrays, each $(N,)$ | $(N, d)$ | $(N,)$ |
  | FVM | a tuple of $d$ arrays, the faces along one axis | one value per face | one value per face |
  | network | the node's index | $u$ at every node, $(n,)$ | $(n,)$ |

  *Not yet met (#2875): one form for `x`, `p` and `m` across these solvers.* A control written for
  one solver's shapes can read the wrong values on another's. A return of another shape is refused
  (§ "What optimal_control and dp return"); a return of $p$'s shape is taken as it comes. #2875 tracks it.

  The velocity route, `compute_fp_velocity_field`, reads it at $t_n$ too. The density it hands is the coupling
  iterate's, at the level HJB step $n$ reads, $m^{n+1}$ (§ *The density the HJB step reads*), since it is built before
  the FP solve; the solvers above hand the density they hold when the step starts. Its last row, built from the
  terminal $u$, starts no FP step and reads the last level.

A solver whose convention is `VALUE_FUNCTION` — the particle solver, the semi-Lagrangian solver,
the network solver and the weak-form family — cannot represent the drift of a non-smooth or
non-separable $H$, and the coupling layer refuses to route $u$ to one rather than let it advect with
$-c\,\nabla u$. `FPGFDMSolver`, withdrawn in #2583, had no `potential_field`, and the coupling layer refused
to hand it $u$ as a velocity; that refusal still guards any solver that takes only `drift_field`. Called directly
with a non-separable $H$, the semi-Lagrangian FP solver and the particle solver refuse `potential_field=U`, through
`fp_drift_coefficient` (#2977).

The semi-Lagrangian FP solver, the network solver and the weak-form family take no `drift_field=`. On the
particle solver it is a live alias for `potential_field=`, and also takes a callable drift, or a precomputed
velocity with `drift_is_precomputed=True`.

The two halves of the system agree because both read one Hamiltonian object, not because of where
the drift is computed. The weak-form family differentiates $u$ on its own FEM or MLS basis; do not
replace that path with a coupling-layer velocity computed on another basis, which would break the
paired HJB–FP operator relation.

### Several populations

In a multi-population solve (`MultiPopulationIterator`), `m` is the population's own density, at the points of the
door that reads it: the grid's nodes at the HJB step, and the faces at the FP velocity, averaged there as a
one-population solve averages its own density (#2335). A density term that reads every population, a `coupling=` or a
`congestion_factor=`, declares a parameter named `cross_density`. It holds one row per population, its own included,
at the same points as `m`: row `j` is population `j`'s density, and `cross_density.sum(axis=0) - m` is the other
populations' together. Each row carries the mass its population was handed: the library normalises no population and
no total (#1887), so `cross_density.sum(axis=0)` is the densities summed as they were handed. Where there is one
population, in a single-population solve, in a direct call and in the problem's own check, `cross_density` is
`m[np.newaxis]`, one row, so a term that reads the others reads them as possibly none: for two populations,
`cross_density[1 - k] if len(cross_density) > 1 else 0 * m`. `cross_density` is an array where `x` is a tuple: its
leading axis is always the number of populations and every row has `m`'s shape, so `cross_density[j]` reads the same
at one point and on a batch, as `x[0]` does for a tuple whose entries are scalars at one point and arrays on a batch.

Only a density term declares `cross_density`. A family method, `__call__`, `dp`, `dm`, `dx` or `optimal_control`, takes
`(t, x, p, m)`, the population's own density as `m`, and no `cross_density`: put the cross term in a density term. A
class whose body defines a family method that declares the slot is refused with `TypeError` when it is created. The
check reads each callable member of the class body under a family method's name, or the function a static or class
method wraps, by the signature `inspect.signature` reports for it, which for a `functools.wraps` wrapper is the wrapped
function's. A member of any other kind, and a method added after the class is created, is not checked. A problem built
from a `SeparableLagrangian`, `MFGComponents(lagrangian=...)`, is solved through the `SeparableHamiltonian` it converts
to, which shares the Lagrangian's coupling, so a coupling that declares `cross_density` is handed every population's
rows at the doors; the Lagrangian's own `__call__` and `evaluate_hamiltonian` hand it its own row. `DualHamiltonian`
declares `reads_a_batch` False: the numerical Legendre step it reads refuses a batch (#2315, #3092).

The doors that hand every population's rows are the 1-D HJB residual and Jacobian of `HJBFDMSolver`, and the 1-D FP
velocity, `compute_fp_velocity_field`. At two or more populations the state a door hands a Hamiltonian's primitive
(`evaluate_H`, `evaluate_dp` or `evaluate_optimal_control`) carries every population's rows. The library bodies of a
`SeparableHamiltonian` or `CongestionHamiltonian` as the library ships it, of one of those two types exactly with no
attribute its class also defines held on its instance, hand those rows to a term that declares
`cross_density`. Any other Hamiltonian's library primitives call its public methods with its own density. A primitive of
your own that reads `state.cross_density` is your code. At one population the iterator hands no rows, and the library
primitives call the public methods with the own density; its FP velocity reads that density at the faces, averaged as a
one-population solve averages it, where before #2335 it read node values there. At two or more populations the iterator
refuses by name, before the first sweep, what these doors cannot pair row for row: a grid of two or more dimensions;
node coordinates or time grids (`T` and `Nt`) that differ, compared exactly; and a Hamiltonian with a term that declares
`cross_density` that is not one of those two classes as shipped. Patching a library class at run time, or replacing an
instance's `__dict__`, is not supported at two or more populations. At one population, a grid of two or more dimensions
ends in numpy's broadcast error when the iterator sets the densities up.

The library's own `dm`, `dx` and `jacobian_fd` are taken on one population, their terms reading the own row built
from the `m` each evaluates at, which for `dm`'s finite difference is the perturbed `m`. No multi-population door reads
them.

Until #2335 the stack was handed as `m`. A body that still reads it from `m` gets its own population's values: one
that branches on `m`'s shape may raise, or may take its other branch with no error, as the coupling of
`tests/integration/test_multi_population_cross_coupling.py`, guarded on `m.shape[-1] % K`, did before it declared
`cross_density`: its cross term vanished.

---

## 4. Derivatives

Derivatives of order $p$ in dimension $d$ are **tensors of shape** `(d,) * p`, carried by
`DerivativeTensors`:

| order | name | shape | access | meaning |
|---|---|---|---|---|
| 0 | value | scalar | `derivs.value` | $u$ |
| 1 | gradient | `(d,)` | `derivs.grad[i]` | $\partial u / \partial x_i$ |
| 2 | Hessian | `(d, d)` | `derivs.hess[i, j]` | $\partial^2 u / \partial x_i \partial x_j$ |
| $p$ | $p$-th order | `(d,) * p` | `derivs[p][i_1, ..., i_p]` | $\partial^p u / \partial x_{i_1} \cdots \partial x_{i_p}$ |

In one dimension the shapes are `(1,)` and `(1, 1)`, not scalars. Derived quantities are properties
of the same object — `derivs.laplacian` is $\operatorname{tr}(\nabla^2 u)$, `derivs.grad_norm_squared`
is $|\nabla u|^2$. `DerivativeTensors.from_arrays`, `from_gradient` and `zeros` construct one;
`from_multi_index_dict` and `to_multi_index_dict` convert to and from the legacy format below.

**What a Hamiltonian receives is the momentum $p$, not a `DerivativeTensors`.**
`HamiltonianBase.__call__(t, x, p, m)` never sees one. `DerivativeTensors` is one of two argument
types of the per-point adapter `problem.H(x_idx, m_at_x, derivs=...)`; the other is the legacy
multi-index dict `{(1, 0): u_x, ...}`, which is still live. The adapter reduces either to $p$.

Who builds one:

- **HJB-WENO** never builds one. It evaluates $H$ and $\partial H/\partial p$ in one batch per stage, on gradient arrays.
- **HJB-GFDM** builds them only with `stencil=JointSOCP()`; its
  default batch path passes gradient arrays of shape `(N, d)`.
- **HJB-FDM** never builds one. It computes on NumPy (#2844) and evaluates $H$ in one batch on gradient arrays, in
  every dimension. A Hamiltonian evaluated in batch must give, at every node, what it gives at that node alone; `0.5*p[0]**2` does not, since in batch `p[0]` is node 0's momentum. A problem
  checks this when it takes the Hamiltonian (§ *Callable signatures*) and refuses such a Hamiltonian. Write it row-wise,
  as in `0.5*np.sum(p**2, axis=-1)`.
- **HJB semi-Lagrangian** passes arrays and does not use them. No FP solver uses them.

---

## 5. Volatility and diffusion

### Two quantities, never conflated

From the Itô dynamics $\mathrm{d}X_t = \alpha_t\,\mathrm{d}t + \Sigma\,\mathrm{d}W_t$:

- $\Sigma$ is the **volatility** — the SDE's noise matrix, and the primitive the user supplies.
- $A = \tfrac12 \Sigma\Sigma^{\mathsf{T}}$ is the **diffusion** — the PDE's second-order coefficient,
  appearing as $\operatorname{tr}(A\,D^2u)$.

In one dimension this is $D = \sigma^2/2$. That is not a separate rule; it is the scalar case.

The Fokker-Planck equation of those dynamics, the adjoint of the HJB term $\operatorname{tr}(A\,D^2u)$, is in Itô
form: $\partial_t m + \nabla\cdot(\alpha m) = \partial_i \partial_j (A_{ij}\, m)$, with the total flux
$J_i = \alpha_i m - \partial_j(A_{ij}\, m)$ (user ruling 2026-10-30, #2841). Since
$\partial_i \partial_j (A_{ij}\, m) = \nabla\cdot(A \nabla m) + \nabla\cdot(m\, \nabla\cdot A)$, with
$(\nabla\cdot A)_i = \partial_j A_{ij}$, it is $\nabla\cdot(A \nabla m)$, and $J = \alpha m - A \nabla m$, on a
region where every row of $A$ is divergence-free, as for a constant $A$. For a field, $A = D(x)\, I$, it is
$\Delta(D m)$: neither $D\,\Delta m$ nor $\nabla\cdot(D \nabla m)$, which differ from it wherever $D$ varies, and
under NO_FLUX with no drift its stationary density is $m \propto 1/D$. FP-FDM reads every varying $A$ through one
owner, `ito_diffusion`, and the particle FP's Euler-Maruyama step solves the same equation.

$\Sigma\Sigma^{\mathsf{T}}$, **not** $\Sigma^{\mathsf{T}}\Sigma$. For a square $\Sigma$ the two
coincide exactly when $\Sigma$ is normal ($\Sigma\Sigma^{\mathsf{T}} = \Sigma^{\mathsf{T}}\Sigma$) —
every symmetric $\Sigma$ is — so a non-normal $\Sigma$ gives two different matrices.

`problem.volatility` holds $\Sigma$ **as supplied** — a scalar, an array with its kind, or a
callable. `problem.diffusion` is $A$, derived on access. There is no scalar view of a non-scalar
volatility: a consumer that needs one calls `scalar_volatility(volatility, consumer=...)`, which
refuses a field, a tensor or a callable by name rather than averaging it.

### Where the volatility is supplied

In the model/domain/conditions form the volatility belongs to the model: `Model(volatility=..., volatility_kind=...)`.
The `Model` has no `diffusion` field.

The legacy constructor (§ *Component ownership*) takes `volatility=` or `diffusion=`, which are
mutually exclusive: supplying both raises, and the library neither guesses which was meant nor checks
them against each other.

A per-solve override is `volatility=` with the same `volatility_kind=` rule, on `solve_hjb_system`,
`solve_fp_system` and the coupling loops. One function, `resolve_volatility_override`, reads every
override.

### An array volatility declares its kind

A **scalar** volatility is $\sigma$ everywhere, isotropic: $A = \tfrac{\sigma^2}{2} I$. It takes no
kind, and declaring one raises. An **array** does not carry its own meaning, so it declares
`volatility_kind=`:

| `volatility_kind=` | what the array is | shape | diffusion |
|---|---|---|---|
| `"field"` | one $\sigma$ per grid point: isotropic noise whose strength varies in space, $\Sigma(x) = \sigma(x)\,I$ | the grid's shape, or with a leading time axis | $A(x) = \tfrac12\sigma(x)^2 I$ |
| `"tensor"` | the noise matrix $\Sigma$: anisotropic noise, with off-diagonal entries coupling the axes | `(d, d)` constant, or `(*grid_shape, d, d)` per point | $A = \tfrac12\Sigma\Sigma^{\mathsf{T}}$ |

The same numbers are two different problems. On a $2 \times 2$ grid in two dimensions,
`[[0.3, 0.1], [0.1, 0.2]]` read as a tensor is $A = \begin{pmatrix} 0.05 & 0.025 \\ 0.025 & 0.025 \end{pmatrix}$
at every point; read as a field it is four points with $\sigma = 0.3, 0.1, 0.1, 0.2$, each isotropic,
$A = 0.045\,I,\ 0.005\,I,\ 0.005\,I,\ 0.02\,I$.

**`volatility_kind` is required for any array and there is no default.** The library does not read
the kind from the shape: a rule that works on a $50 \times 50$ grid and guesses on a $2 \times 2$ one
produces a silently wrong diffusion exactly where fixtures and quick tests live.

- A **field** may vary in time, with the time axis leading: one row per time level $t_0, \dots, t_{N_t}$, so $N_t + 1$
  rows. Another number is refused by name, at construction and in a per-solve override that is read by level. A field
  is never resampled, so a problem that holds one refuses `solve(Nt=...)` with another $N_t$. Its rows record no
  times: they are the levels of the horizon the problem is built with, and `with_conditions` with another $T$ is
  refused by name. A callable of $t$ is taken at any horizon. A meshfree solver's per-solve override is indexed like its
  density, by collocation point.
- An array **per point**, a field or a tensor, is for the points of the domain the problem is built with. Its values
  are not moved to others, and `with_domain` with a domain that has other points is refused by name. So it is for
  `nonlocal_operator`, and for a source that `create_lions_source` or `create_nonlocal_source` returned. A domain with
  the same points and other boundary conditions is taken.
- A **tensor** is square. A non-square $(d, k)$ noise matrix is refused: no solver reads one, and its
  symmetric $(d, d)$ square root, `volatility_from_diffusion(A, kind="tensor")`, has the same $A$. Grid
  axes lead and matrix axes trail. A tensor on a 1-D problem is refused; there it is the scalar
  $\sqrt{\sum_k \Sigma_{1k}^2}$.
- A **callable** $\Sigma(t, x, m)$ is read per point, as returning $\sigma$; it declares
  `volatility_kind="tensor"` when it returns the matrix.
- A **per-axis vector** of shape `(d,)` is refused: the volatility it describes is the diagonal
  tensor, `np.diag(v)` with `volatility_kind="tensor"`.

The kinds are one rule wherever a volatility is accepted. A problem's volatility is shape-checked at
construction; an override's shape is checked by the solver that reads it.

**A solver that cannot discretise a kind refuses it by name rather than approximating it:**

| solver | accepts |
|---|---|
| FP-FDM | every kind, except a tensor that is not symmetric. With a Dirichlet wall: a scalar, a field, a scalar-valued callable or a constant diagonal tensor, and no callable drift |
| FP-particle | a scalar on the grid-drift path; on the callable-drift path also a field, a constant or per-point tensor and a per-point callable, but not a callable tensor |
| HJB-FDM | a scalar, a field, a scalar-valued callable, or a tensor only as a constant diagonal $\Sigma$ (none in 1-D) |
| HJB semi-Lagrangian | a scalar, or a constant $(d, d)$ tensor; a per-solve override only if it equals the problem's |
| FVM | a scalar, or a constant field read as its scalar |
| HJB-GFDM | a scalar, a field, or a space-only callable $\sigma(x)$ — no tensor |
| Howard (`HJBHowardSolver`) | a scalar or a field, at construction only — a per-solve override is refused |
| FP-GFDM, the FP semi-Lagrangian pair, the weak-form family | a scalar only |
| WENO | a scalar only; a per-solve override only if it equals the problem's |
| the three network solvers | a scalar only, read at each solve through `network_diffusion` as $D = \sigma^2/2$, the one owner they share (#1544, #1472) |

**Common noise is not a column of $\Sigma$.** A shared noise source does not average out in the
mean-field limit and makes $m$ a random measure flow; it enters through `StochasticMFGProblem`'s
`noise_process`, which samples realisations and solves a conditional MFG for each. Every column of
$\Sigma$ is idiosyncratic. With a `noise_process`, `CommonNoiseMFGSolver` solves each conditional problem with
`conditional_hamiltonian=` in place of the components' Hamiltonian or Lagrangian, and with
`conditional_terminal_cost=` in place of their `u_terminal`, or, where that is not given, with the components'
`u_terminal` as the problem was built. The components still need both, and every route reads them without a
`noise_process`. Off a network, in the components= form, the problem names `CommonNoiseMFGSolver`, and a subclass
of it, as the one route that reads its noise inputs; `problem.solve()` and every other solver refuse by name a
problem holding them, naming it. It names no route, and every route refuses them all, where the problem holds
`conditional_hamiltonian=`, `conditional_terminal_cost=` or `theta_initial=` without a `noise_process`; in the
model/domain/conditions form, from which `CommonNoiseMFGSolver` does not build its conditional problems; and on a
network, where the network solvers refuse the Hamiltonian of each conditional problem `CommonNoiseMFGSolver`
builds. The constructor's inputs are the one way to give the conditional problem: every route refuses by name a
`terminal_cost` or `g` of the problem's own, and a subclass's or an instance's own `H_conditional`,
`g_conditional`, `sample_noise_path`, `create_conditional_problem` or `has_common_noise`. Every route also refuses
a problem's own of any input, as for every MFGProblem (§ *A problem's inputs are given to its constructor*); with a
`noise_process` the advice names the input `CommonNoiseMFGSolver` reads instead, since it builds each conditional
problem from this problem's inputs. No input takes a terminal coupling with a noise process: its refusal advises the
problem without the noise, or a terminal cost in $(x, \theta)$ through `conditional_terminal_cost=`. The problem declares these from its state when a route is built (#3018).

### The reverse direction is the symmetric square root

`volatility_from_diffusion` converts $A$ back to $\Sigma$ with the **symmetric matrix square root**
(via `eigh`), not a Cholesky factor. The grid consumers that assemble a cross-derivative — FP-FDM and
HJB semi-Lagrangian's ADI step — validate a tensor as symmetric positive semi-definite and reject a
lower-triangular one. The particle solver accepts any square root, and the problem does not check. A
user-supplied $(d, d)$ volatility should therefore be the symmetric standard-deviation matrix.

### One converter

Every solver derives $A$ through `diffusion_from_volatility`. The inline forms that remain are the
CFL diagnostics, the GBM noise process's own Itô correction (that process's $\sigma$, not the agents'),
and `diffusion_from_volatility_torch`, the second owner for the torch substrate. No assembled operator computes its own $\tfrac12\Sigma\Sigma^{\mathsf{T}}$,
$\operatorname{diag}(\Sigma)^2/2$ or $\sigma^2/2$: an HJB solver dropping a cross term that its FP
partner keeps is one system solving two different problems.

The converter's scalar and field paths can differ in the last bit for the same $\sigma$ (#2428); do
not rely on a scalar and a constant field being bit-identical.

---

## 6. Callable signatures

Callables order their arguments

$$
(\,t,\; x,\; u,\; Du,\; D^{2}u,\; m,\; \ldots\,)
$$

— time, then space, then the $u$-derivative family in ascending order, then the measure, then any
further parameters. This holds for every callable the library accepts from a user, and for every
method of the operator family (`HamiltonianBase`, `LagrangianBase`, `ControlCostBase`).

**Slots that do not apply are omitted; the surviving ones never change order.** A Lagrangian's
control $\alpha$ occupies the $Du$ slot, being its conjugate variable.

| callable | signature |
|---|---|
| `HamiltonianBase.__call__`, `.dp`, `.dm`, `.dx`, `.optimal_control` | `(t, x, p, m)` |
| `LagrangianBase.__call__` (and `.dm` where a subclass defines it) | `(t, x, alpha, m)` |
| `u_terminal`, `m_initial` | `(t, x)` |
| `source_term_hjb`, `source_term_fp` | `(t, x, v, m)` |
| a solver's `source_term` | `(t, x)` |
| `potential` | `(t, x)` |
| `PotentialCost`'s and `PotentialEnergy`'s `V` | `(x)` |
| `coupling`, `coupling_dm`, `congestion_factor`, `congestion_factor_dm` | `(m)` |
| a graph coupling's `coupling_hjb`, `coupling_fp` | `(t, i, j, v_j, m_j)` |
| `ControlCostBase.optimal_control` / `.lagrangian` | `(p)` / `(alpha)` |
| `HJBHowardSolver`'s `control_lagrangian` | `(alpha)` |
| `HJBFDMSolver`'s `jacobian` | `(t, u, m)` |
| a conditional Hamiltonian / a conditional terminal cost | `(t, x, p, m, theta)` / `(x, theta)` |
| a level set's `velocity`, a sampler's `navigable`, Nitsche's `f` / `u_exact` | `(x)` |
| `ImplicitHeatSolver`'s `forcing` | `(t, x)` |
| a variational `lagrangian_func` / `terminal_cost_func` | `(t, x, v, m)` / `(x)` |
| volatility, diffusion, drift and PDE coefficient callables | `(t, x, m)` |
| a measure field's `field_fn` / `gradient_fn` | `(t, x, mu)` |
| a boundary value: `BCSegment.value`, `BoundaryConditions.default_value`, a meshfree `bc_value` | `(t, x)` |
| a region: `sdf_region`, `domain_sdf`, `obstacle_sdf`, a `predicate`, meshless Galerkin's `domain` (experimental, § *The meshless Galerkin pair is experimental*); `state_penalty`; `Mesh1D`'s `refinement_function` | `(x)` |
| `u_terminal`, `m_initial` on a network | `(t, x)`, `x` a node, an `int`, as below |
| a graph condition's `NodeBC.nodes` | `(num_nodes)` |
| a variational `state_constraints` / `velocity_constraints` entry | `(t, x)` / `(t, x, v)` |
| Howard's `alpha_star` / `running_cost` | `(t_idx, x, p, m)` / `(t_idx)` |

The order is chosen so the derivative family can grow: $D^2u$ is already a first-class object one
layer down (§ *Derivatives*), and a signature with $m$ between $x$ and $p$ leaves nowhere to put it.
Time-first also agrees with § *Arrays, grids and time* and with `scipy.integrate.solve_ivp`'s
`(t, y)`.

### A callable is read by the names it declares

**On the operator family, `t` has no default** and is always passed, and methods keep the order above. A callable you
hand the library is read by name instead: each parameter named for a slot is given that slot, by keyword, and a slot it
does not name is not passed. So order does not decide what a parameter reads, and a time-independent callable omits
`t`.

- **A parameter with a default that names no slot keeps its default.** One without a default is refused.
- **It is a function you write**, a `def` or a `lambda`, or a `functools.partial` of one. Any other callable is refused,
  with the advice to wrap it, such as `lambda t: s(t)` for an interpolant `s`: another callable's parameter names were
  not written for the slots, and an interpolant over time data names its argument `x`.
- **`*args`, `**kwargs` and positional-only parameters are refused.** Nothing reaches a starred parameter, since it is
  passed only the slots it names.
- **A partial that freezes a slot by keyword is refused**, since the slot passed by name would override it. A partial
  that freezes a named parameter by position keeps it. One refused for its other parameters is told to write a function
  passing the frozen value by keyword, such as `lambda x: g(x=x, t=0.25)`, because renaming the parameters of
  `partial(g, 0.25)` moves the 0.25 to another parameter.
- **Currying the measure needs a keyword**: `partial(H, m=mu)`, for your own calls.

**A reader with less to pass refuses more.** A boundary value is read where it is, so a reader with no point, such as
the FDM ghost layer, refuses one that declares `x`, even with a default, and one with no time refuses one that declares
`t` (#2512, row B2). `BCSegment.value` is bound, and refused, when the segment is built; `BoundaryConditions.default_value`,
a meshfree `bc_value`, and a `value` reassigned later are bound when first read.

**`u_terminal` and `m_initial` are functions of space.** `lambda x: ...` is read on the grid; `lambda t, x: ...` is read
at $t = T$ for `u_terminal` and $t = 0$ for `m_initial`. On a network they are read at each node, with the node as `x`
(below).

### `x` is a coordinate tuple

`x` holds one entry per coordinate, and each entry is a scalar or an array, all of one shape: `x[0]` is the first
coordinate, of one point or of every point. The library may hand either, so a body reads both the same way:

| reads a batch and a point the same | what it does on a tuple |
|---|---|
| `x[0]`, `a, b = x`, `np.hypot(*x)`, `sum(xi**2 for xi in x)`, `np.linalg.norm(x, axis=0)`, a constant | |
| | `x**2`, `x - 0.5`, `x[:, 0]`, `x[..., 0]`: raises |
| | `np.asarray(x)[:, 0]`, `float(x[0])`, `np.linalg.norm(x)`, `np.sum(x)`, `x[0][0]`, `np.max(x[0])`: refused by the check below |

A door that holds the points states their dimension. It hands them as it holds them: a problem's conditions and
potential in one row, `(N,)`, and a solver's drift, volatility and sources at the grid's shape, `(Nx, Ny)`. A door that
reads one point hands a tuple of scalars, at $d = 1$ too. A method you call with one point of your own as a coordinate
tuple, such as a Hamiltonian's `dp` or `optimal_control`, hands the body that tuple itself, except a default `dx`, which
hands it the finite-difference steps it builds from it, as tuples. A `VariationalMFGProblem` method takes `x` on a line,
a scalar or an array, and hands the body the one-entry tuple of it.

On a network a node plays `x`. The network solvers hand a network Hamiltonian the node as an `int`, which the network
geometry's `node_x` builds (#3012). A `NetworkHamiltonian` method you call yourself takes the node as an `int`, a numpy
integer or a one-entry array of integer dtype, one of the graph's nodes, and refuses any other form by name.

A `Conditions` callable on a network, `m_initial` or `u_terminal`, is read at each node, and takes the node as `x`: an
`int`, which the network geometry's `node_x` builds, the form a network Hamiltonian takes (#1472, the user's ruling of
2026-11-28); the check that validates it reads node 0 first. An error the callable raises at node 0 comes out of that
check as its `ValidationError`, naming node 0, as on a grid; one raised past node 0 keeps its type, with a note naming
the node. It is never handed the nodes as an array, and returns one number at each node, a number or an array holding
one, as on a grid. A problem on a network takes a `NetworkHamiltonian`, which it binds to its network geometry, and
refuses by name, when it is built, any other Hamiltonian and a subclass of it (#2901).

A region is read at one point, where the library reads one, or at points of shape `(N, d)`, one row per point. So a
predicate you call yourself, such as `sdf_region(sdf)(points)`, takes `(N, d)`, and refuses a 1-D array by name, since
it does not say whether it is $N$ points on a line or one point in $N$ dimensions: pass `points.reshape(-1, 1)` for
points on a line. Before #2875 such a predicate handed `(N,)` to a body written to it, which at $d = 1$ read it as $N$
points on a line; that read is gone. `sdf_gradient` and an implicit domain's `get_region_mask` read `(N,)` as one point
in $N$ dimensions, as they did before.

**One body you write is not handed a tuple.** A geometry's `signed_distance` is a method of the geometry and not a callable
it was handed, and it takes its points as an array of shape `(d,)` or `(N, d)`. So a subclass you write of `ImplicitGeometry`
reads an array there, as the library's own regions do.

### What the slots beside `x` hold

Each door states it, in `callable_protocols.py`'s `Slots`, and the check below reads the statement.

| slot | at | holds | a point read gets |
|---|---|---|---|
| `m`, `v` | `source_term_hjb`, `source_term_fp`; `m` at a volatility, diffusion, drift or coefficient | a field over the points `x` holds | the field whole, so `np.max(m)` may read it |
| `p`, `m` | a raw Hamiltonian, a conditional Hamiltonian, `alpha_star` | one value per point, in step with `x` | that point's |
| `v`, `m` | a variational Lagrangian | one value per point, in step with `x` | that point's |
| `cross_density` | a density term that declares it (§ *Several populations*) | one row per population, each one value per point | that point's column |
| `t`, `t_idx`, `mu`, `theta` | wherever they appear | one value for the call | that value |

**An array you are handed is a read-only copy.** So it is, alone or in a tuple, in every slot of a callable that is read
by name (§ *A callable is read by the names it declares*), in `x`, `p` and `m` of a method of a Hamiltonian you write
wherever a solve reads it, in what a control cost's methods are handed, and in the density a coupling cost's or a
terminal coupling's energy reads. A write that numpy checks, such as `m *= 0.5`, is refused, and the message says
`read-only`; one that it does not check, such as compiled code's through the array's memory, stays in the copy. Write
into a copy of your own, `m = m.copy()`, or into a new array, `0.5 * m`.

- **A function that numba compiled for a stated signature**, such as `"float64[:](float64[:])"`, takes writeable arrays
  only and refuses this one, whether it writes or not; the message says `No matching definition`. Leave the signature
  out, so that numba reads it at the call, or hand it a copy. Without a signature, numba refuses a body that writes, in
  its own words.
- **No guard** on what a geometry's `signed_distance`, an iterator's `iteration_callback`, a `nonlocal_operator`, a
  jump measure's `density`, a graphon kernel's `evaluate` and a graph's coupling operator are handed, the library's own
  arrays: do not write into those.

### A body must read a batch and a point the same

The library chooses when to loop and when to vectorize, so a body that reads differently comes back as a result and not
as an error. So a callable's batch read is compared with its reads of those points one at a time, and a difference, or a
raise of `TypeError`, `ValueError`, `IndexError`, `ArithmeticError`, `AttributeError` or `KeyError`, is refused: a
difference names the rows where the reads differ, and by how much at most and what was allowed there or, where a value
furthest apart is not finite in a read, that it is not; a raise names the read that raised. Any other raise reaches
you as it is.

- **The types (#3052).** A difference is refused as `ReadsDisagreeError`, and a return with no entry per point of the
  batch it was handed as its subtype `NoEntryPerPointError`. Both derive from `CallableRefusedError`, a refusal the
  library makes of a callable it was handed, and none of the three is a `ValueError`, so an `except ValueError` does not
  take them. Import them from `mfgarchon.types.callable_protocols`. A raise of one of the six types above is refused as
  a `ValueError` holding it.
- **Where a refusal is skipped.** The construction check (§ *What construction refuses as non-finite*) reads what that
  section lists at its own probe points, a batch the solve does not hand. A `NoEntryPerPointError` from any of those
  reads is skipped there, since a door with a field, a source or a volatility, may return an array for the solve's
  batch with no entry per point of the probe's; the solve's read of its own batch decides. A `ReadsDisagreeError` is
  raised there. A potential's or a `state_penalty`'s return with no entry per point is still refused at construction,
  by the comparison of the Hamiltonian's doors (§ *What construction compares*). `FPParticleSolver.solve_fp_system`'s
  drift route reads no batch of either source, so there a source's return with no entry per point is not refused
  (#3052's plan, the cost it accepts).

`BoundCallable.check_on` makes the comparison for a callable at its door, and keeps where it agreed
(#3033). A Hamiltonian's doors are compared with its methods instead, each in the forms its readers hand it, which
covers its batch against its points (§ *What construction compares*).

- **Where.** A door with samples when it accepts the callable compares there: `MFGProblem` for its conditions, its
  potential, its `state_penalty` and its Hamiltonian, on its grid. Any other door compares each batch it reads, before
  it returns the result, unless the record below holds that batch: a volatility or a source at a solver's steps, a
  solver's `source_term`, a drift at each step's particles, a measure field, a manufactured pair. A door that hands one
  point, or an empty batch, has nothing to compare.
- **What is compared.**
  - At the first read of points that stay, such as a grid's nodes: every row of the batch, each against its read alone.
  - At a later time on points already compared, for a body that reads the time, `t` or a time index `t_idx`: the
    samples, and two re-reads of the batch with other rows moved.
  - For a body that takes a field or a measure whole, `m`, `v` or `mu`: the samples and eight re-reads at its first
    read, and, if it reads the time, two at a later time, since each row alone would cost a read of the whole field.
  - At points that move, which a door marks with `moving_points`: the samples and two re-reads at every batch, and
    nothing is kept. These are a particle cloud's drift and volatility, a segment's or an edge's samples against an
    obstacle (`segments_clear`, the cloud geodesic), a Voronoi cell's clipping polygon, the meshfree particle handler's
    signed distance, a finite-difference gradient's stencil (`sdf_gradient`, `outward_normal_from_sdf`) and sampling's
    draws.
  - **With `MFGARCHON_COMPARE_EVERY_READ=1`:** a diagnostic, off by default, for a result that looks wrong or a body
    newly written. From the comparison of a batch read at a door that compares (*Where*; a Hamiltonian's doors at the
    consistency check's probes alone, *A Hamiltonian's doors are compared with its methods*) it removes the samples,
    since every row is compared against its read alone; the re-reads, since none is made; and the record, which is not
    consulted. Where a comparison is made and what a row read alone can show stay as they are. So does the margins'
    rule, but its largest value is then taken over every row: on 21 nodes, a source of 1 with one node at $10^8$, its
    batch read $10^{-3}$ high, was refused unset, at a later time at 3 of 3 rows compared, and solved with the variable
    at `1` (#3047's evidence).
    #3047's reproduction is refused with it set
    (`test_with_every_read_compared_a_volatility_that_misreads_at_another_density_is_refused`). What is particular to it:
    - A batch of fewer than two points, or of exactly $d$, is compared on a cycled batch (*The samples and the
      re-reads*), so a misread of that batch alone is accepted.
    - A traced read holds no values and is not compared (*The record*): a variational problem's Lagrangian read
      through its jitted path is not.
    - Unset or `0` leaves the comparisons above. Any other value is refused, with a `ValueError` naming the variable,
      at the first batch read at a door that compares; a program whose callables are read only at one point, at an
      empty batch, by a traced read or through a closure the library wrote never reads it.
    - The environment reaches the worker processes of a parallel common-noise solve.
    - Each batch compared costs one more batch read and one read of the body per row, a body that takes a field whole
      handed the field at each, so diagnose on a grid or a particle cloud small enough. On `problem.solve()`'s default
      scheme with `T=0.5`, 20 sweeps took 1.8 times as long on 101 nodes with `Nt=50`, a volatility `(x, m)` and both
      sources `(t, x, v, m)`, and 4.8 times on a `Mesh1D` of 100 elements with `Nt=50` and the sources alone, whose
      route takes no callable volatility; 5 sweeps on 21 × 21 nodes with `Nt=10` and all three took 1.04 times as
      long, where the solve's own work dominates. A particle solver's drift, handed a batch at the start and one a
      step, is read alone at every particle of each: on 40,000 particles, 200,000 point reads over 4 steps and 360,000
      over 8, against 15 and 27 with the variable unset (#3047's evidence).
- **The record.** A comparison that agrees keeps the batch's points, by value, and the time where the body reads it. A
  read at points and a time the record holds is not compared again; an array written in place holds other points, and
  is. The record holds the last 32 sets of points, and an older one is compared again. The times of a set are kept
  without limit: for a body that reads the time, each distinct time it is read at on one set of points adds about 90
  bytes, 8.3 MB at 100,000 times on 101 points (#3033's evidence). So a second solve on the same time grid adds nothing,
  and a sweep over `T` adds each solve's new times, for as long as the record lasts. A refusal raises and is not kept,
  so a later read compares again. A jax tracer holds no values to compare, and is read on the record its door made
  before tracing; with no record it raises. Where the record is kept, and so how long it lasts, depends on the door:
  - **With the body, while it lives, for every door that binds it to the same `Slots`:** a problem's `u_terminal` and
    `m_initial`; a solver's `source_term`; the volatility a solver reads through a
    `CoefficientField` or FP-FDM's tensor path, the particle solver's drift and volatility, `resolve_diffusion_source`
    and `composite_drift`; a region or signed distance, a boundary value, and a graph's node value, rule and selector;
    `PotentialEnergy`'s `V`; Nitsche's `f` and `u_exact`, and a 1-D
    mesh's refinement function; the optimal-transport initial density and running cost, and the variational initial
    guess and constraints; a raw Hamiltonian at the validator. A body accepted at one of these is read at the next,
    a new problem's included, with no comparison at points and a time the record holds.
  - **On the object that holds the binding:** a Hamiltonian's potential and its density terms; a measure field; a
    problem's `source_term_hjb` and `source_term_fp`, its `diffusion`, and its `state_penalty`, compared inside the
    potential it is composed into; a stochastic problem's conditional
    Hamiltonian and terminal cost; a variational problem's Lagrangian and terminal cost; a network's node terms; a
    manufactured pair; `ImplicitHeatSolver`'s forcing; Howard's `alpha_star`, running cost and control Lagrangian; a
    graph coupling; FP-FDM's callable drift, whose holder lasts one solve. A body handed to a new holder of these
    starts there with no record. A copy or a pickle of a holder carries its record; a `dataclasses.replace` of one,
    `VariationalMFGComponents` or `ManufacturedPair`, starts with none, and its body is compared again.

  One point, an empty batch, or a read with no `x` is not compared, and leaves the record as it was.
- **The samples and the re-reads.** The samples are spread across the batch at the golden ratio's multiples and are not
  its ends and middle, where a term such as $\sin 2\pi x$ is the same on a uniform grid. A re-read keeps one part of the
  rows, split by the same multiples, moves every other row to one of the points kept, with its per-point values, and
  hands a field whole. A row that reads its own point reads the same; one that reads the rest of its batch reads
  differently, unless what it reads there is tied between the parts, such as an extreme at two points. The samples and
  the split start at a turn taken from the value of the time alone, so a later time compares other rows and two solves
  of one problem compare the same ones; at a door with no time the turn is 0. A batch of fewer than two points, or of
  exactly $d$, is cycled up to a count that is neither, since a coordinate axis passes for a batch of $d$.
- **The margins.** Two reads agree within `relative` of their value plus `of_the_largest` times the largest finite value
  among the rows compared, and never less than $10^{-12}$ absolute. The $10^{-12}$ governs below a largest value of
  $10^{-2}$ on a batch and of 1 at a point, so there a misread that is a larger share of the largest value is accepted:
  on a batch, $10^{-4}$ of the largest value at $10^{-8}$, and all of it at $10^{-12}$. The caller of each comparison
  names its margin:
  - `MARGIN_ON_A_BATCH`, $10^{-8}$ and $10^{-10}$: a batch against its rows, a batch against itself with rows moved, and
    a Hamiltonian's door on a batch against its method at each row. A batch runs other instructions than one row does,
    a BLAS product or a sum in another order: a cubic `RBFInterpolator` of 60 random values at random points of the
    unit square reads its batch and its rows on 21 × 21 nodes up to $6.0 \times 10^{-10}$ apart at seed 6,
    $1.2 \times 10^{-10}$ of its largest value.
  - `MARGIN_AT_A_POINT`, $10^{-10}$ and $10^{-12}$: a Hamiltonian's door against its method at one point, which compute
    the same numbers, so a difference past round-off is another formula (#2901).

  A Hamiltonian's door other than `evaluate_H` is compared within the consistency check's noise floor in place of the
  absolute part (§ *What construction compares*).
- **The forms a return may take.** At every door a scalar holds at every point, and an array holds one entry per point:
  the batch's shape leading, each entry of one point's own shape. The comparison also reads a per-coordinate result with
  its axis first or last, but each door reads one: FP-FDM's drift the axis first, the particle solver's the axis last
  (#2875's stage 3 settles one). Two more are stated door by door in `Slots`, and are not inferred from the return:
  - At a door with a field, a body may read the field whole, so a point read that returns an array of the batch's shape
    holds its entry there. So `lambda t, x: S` with `S` of the grid's shape reads at `source_term_hjb`.
  - A volatility or a diffusion may return one fixed array, if every point's read returns that array too, and it is read
    under `volatility_kind`.

  Anything else has no entry per point and is refused by name, before it reaches a read by size that would take a
  transposed array in C order. So a body holding an array is refused at a condition, a potential, a solver's `source_term`,
  a region, a measure field, `PotentialCost` and an exact solution's field, and a constant vector is refused at a drift.
- **A Hamiltonian's doors are compared with its methods at the consistency check's probes** (§ *What construction
  compares*), never on a solve's first values, where a problem takes it (#3044). A `DualHamiltonian` declares
  `reads_a_batch` False (#2315, #3092), and its batch is not compared; on a network geometry no door is read (§ *What construction compares*).
- **A closure the library wrote is not compared.** The user's callable it wraps has its own door.

**What this does not catch.**

- The samples and the re-reads can miss: at a later time, at points that move, and for a body that takes a field. A
  body that misreads at a few rows of many can be accepted at one time or on one cloud, and refused at the next. On 101
  nodes, a potential that from some time on caps its value at the largest outside a core of 19 nodes is refused two
  steps after it starts, read over 20 steps forward or backward, and zero to two steps after over 10, 40, 50 or 100.
- A re-read cannot see what is tied between its parts. At points that stay, the next time splits elsewhere; at points
  that move, at a door with no time such as a region's, the split starts at the same place at each batch, so a batch
  that recurs with the same points is compared the same way each time, and what is tied there stays unseen.
- At a field door `m[0]` reads node 0 at every point, and the comparison cannot tell it from `np.max(m)`, since a point
  read gets the field whole. A body written to `x` as a field, such as `np.gradient(m, x[0])`, is refused, since `x` is a
  point on a point read.
- At a field door, a body that returns a stored table by position, or that changes one row only when it reads a batch,
  is accepted, since the samples and the re-reads keep each row at its position. The same body at a door without a
  field is refused, every row compared. At a field door, a body that returns the table at a point read too, as
  `lambda t, x: S` does, is accepted for a second cause, which `MFGARCHON_COMPARE_EVERY_READ=1` does not change: its
  point read is read at its row's entry (*The forms a return may take*), so no comparison of a batch with its points sees a table in another
  order. A source table built on 11 × 11 nodes with `indexing="xy"`, the grid's own transposed, solved with no
  refusal, unset and at `1`, its `U` 0.183 off (#3047's evidence).
- A body that reads its own point can still be refused, where its batch and its rows round apart by more than the
  margin on a batch. An interpolant with large weights does: a cubic `RBFInterpolator` of 300 random points of
  `[0, 1]`, its values a smooth field with 1 % noise, has a largest weight $5.7 \times 10^{10}$ times its largest value
  at the median over 40 seeds, and each of the 40 is refused as a volatility on 101 nodes. With `smoothing=1e-3` none
  is, nor with the linear kernel. A thin-plate spline of the same data is refused at 23 of 40, and none with
  `smoothing=1e-6`. In 2-D, a cubic one of 300 random values is refused at 15 of 40 on 31 × 31 nodes, and none with
  `smoothing=1e-3` (#3033's evidence).
- The absolute part is of the largest value among the rows compared, so one large row widens it for every row: beside
  a row of $10^8$, a batch read $10^{-3}$ off its row of 1 is accepted, and refused without that row.
- A body whose reads change between two reads, through a parameter it holds or a value it reads from outside, is read
  on the record it made: at points and a time the record holds, it is not compared again. A fresh binding of it is.
- The record keeps points and a time, and no other value a door hands, so at points and a time it holds, a read at
  another value of any other slot its door hands is not compared again (#3047). The doors hand five such slots: `m`,
  `mu`, `p`, `theta` and `v`. Each of these was accepted on the record: a volatility `(x, m)`, Howard's `alpha_star`, a
  variational problem's Lagrangian and a `MeasureField`'s `fn` at another `mu`, each refused by a fresh binding, and a
  stochastic problem's conditional terminal cost in a common-noise solve. On
  `problem.solve()`'s default scheme, with `T=0.5`, `Nt=10` and `max_iterations=5` on 21 nodes of `[0, 1]`, a volatility
  `(x, m)` whose batch read agrees at the density of its first read on the grid and is reversed at any other was read in
  81 batches at another density, none compared, and the solve returned.
- A body handed no `x` is not compared: a coupling, a congestion factor and their derivatives, Howard's running cost and
  control Lagrangian, and a network's node terms.
- A closure the library wrote is not compared, and the test is the module that defined it, or a mark the library sets
  on a closure it calls itself, so a body that sets its own `__module__` to the library's, wraps a library function with
  `functools.wraps`, or carries the mark, passes as one.

### The library refuses the old order on a class

A class is not read by name when it is called by its own methods, so a Hamiltonian or Lagrangian subclass is refused
when the class is created if its methods are out of order. An `MFGProblem` subclass's own `hamiltonian` or
`running_cost` is an input given outside the constructor, which every route refuses by name (#3018, § *A problem's
inputs are given to its constructor*).

*Not yet met (#2429): the per-point adapter `problem.H` / `problem.dH_dm` is not time-first and
defaults its time to 0, and some per-point solver paths call it without one.
`LagrangianBase.proximal(tau, z, *, t=0.0, x=None, m=None)` puts its step arguments first and defaults
its time to 0, and several private helpers put `t` last: the finite-difference ones take `(x, m, p, t)`,
`DualLagrangian._find_optimal_p` takes
`(x, alpha, m, t)`, and `NetworkHamiltonian._default_hamiltonian` takes `(node, m, p, t)`. `p` and a vector return are
next, in #2875's stage 3: `p` is `(N, d)` or `(d,)`, with the coordinate axis last.*

---

## 7. Solver method surface

The two solver entry points, as the base classes declare them:

```text
solve_hjb_system(M_density, U_terminal, U_coupling_prev,
                 volatility=None, source_term=None, volatility_kind=None)

solve_fp_system(M_initial, drift_field=None, volatility=None, show_progress=None,
                progress_callback=None, source_term=None, volatility_kind=None)
```

**Only the leading arrays are the positional contract; pass everything else by keyword.** The
implementations add parameters in different places — a `potential_field` for the value function
(§ *Hamiltonian and Lagrangian*), progress controls, `cross_density` — and on the semi-Lagrangian
pair, the network solver and the weak-form family `potential_field` is the second positional
parameter. `HJBHowardSolver` takes no `U_coupling_prev`; the network HJB solvers take no
`source_term`.

The FP solver's first argument is `M_initial` on every solver.

*Not yet met (#2429): `WeakFormHJBSolver.solve_hjb_system` still accepts the pre-v0.12 names
`M_density_evolution_from_FP`, `U_final_condition_at_T` and `U_from_prev_picard` for `M_density`,
`U_terminal` and `U_coupling_prev`, with no warning; `base_hjb.solve_hjb_system_backward`
(`M_density_from_prev_picard`, `U_final_condition_at_T`, `U_from_prev_picard`)
still uses these parameter names.*

**Solver-method array parameters and results are uppercase** (`U`, `M`, `U_terminal`, `M_density`,
`M_initial`, `SolverResult.U`, `SolverResult.M`); scalars and configuration are lowercase. The channel
names `potential_field` and `drift_field` are lowercase although they carry arrays. A name suffixed
`_coupling_prev` is outer-iteration state.

**Three nested loops.** The **outer** loop is the coupling (Picard / fixed-point) iteration; the
**middle** one is the time step; the **inner** one is Newton — or Howard policy iteration — within a
time step. Howard replaces the per-time-step Newton only, never the coupling loop.

On the coupling-level API — `MFGProblem.solve`, the coupling iterators, `PicardConfig` —
`max_iterations` and `tolerance` are the outer loop's. HJB-FDM and HJB-GFDM qualify theirs:
`max_newton_iterations`, `newton_tolerance`. Elsewhere the bare name does not mean the outer loop:
`HJBSemiLagrangianSolver(tolerance=)`, `NetworkHJBSolver(tolerance=)` and
`HJBHowardSolver(max_iter=, tol=)` are inner-loop settings. What the
outer and the Newton tolerance bound is in § *The measure*, *What a tolerance bounds*.

The fixed-point damping is `damping=`, a `DampingPolicy` (`mfgarchon.config.damping`), of two kinds. By schedule: one
`FieldDamping` for U and one for M, each with its theta, schedule, floor and first-sweep rule. By Aitken relaxation,
`DampingPolicy.aitken()`: one factor for U and M together, read off the last two sweeps' corrections.
**Aitken relaxation is the default of `FixedPointIterator`, and so of `problem.solve()` (#3181).** There is no proof that
it converges for a nonlinear map, and a solve that does not converge says `converged=False`. The Gauss-Seidel and Jacobi
block iterators, `GraphMFGSolver`, `RegimeSwitchingIterator`, `MultiPopulationIterator` and the warm-up of
`NewtonMFGSolver` keep a constant 0.5, and `FictitiousPlayIterator` its harmonic average.
`FixedPointIterator`, the Block iterators, `FictitiousPlayIterator`, `NewtonMFGSolver`, `GraphMFGSolver`,
`RegimeSwitchingIterator` and `MultiPopulationIterator` take it (#2997). The last three apply it to each component, node,
regime or population: under Aitken relaxation each one has its own factor, from its own corrections.
`PicardConfig.damping` holds one for a solve run from a config, on the two routes whose solve takes one,
`FixedPointIterator` and `FictitiousPlayIterator`: set, it decides; left None, the default, the route keeps its own; a
damping given to both the constructor and the config is refused. The Block iterators and `NewtonMFGSolver` take no
config: their solves take no `config=`, which is Python's own `TypeError` there (#2997), so their damping is the
constructor's alone, as on the three component routes, which take no config.

### The meshless Galerkin pair is experimental

Every method but the default is experimental (user ruling, 2026-12-25; #3057). The schemes and their known limits are in
[Choosing a Numerical Method](numerical_methods.md); this section holds the meshless Galerkin pair's.

`MeshlessGalerkinHJBSolver`, `MeshlessGalerkinFPSolver` and `NumericalScheme.MESHLESS_GALERKIN` are experimental (user
ruling, 2026-12-10; #3057). They ship with their limits stated here, and #2512's oracle count leaves their 18 cells out:
the gate prints them on a line of their own, `experimental:`. `scripts/oracle_pins.txt` records each unmet part of those
cells under a comment naming its issue, or the cell it awaits.

- **What the cells have not met**, on clouds with `delta` four times the spacing:
  - on a line: the field's convergence rate, $|U - g|$ at a Dirichlet wall, the MLS slope and the lumped gradient at a
    no-flux wall, $|M|$ at the FP's exit and $J_h \cdot n$ at its no-flux wall (#3071, #3072);
  - in the plane: the field's order, the readings at a wall and at the exit (#3070, #2672), and the sign of the exit
    density (#3060);
  - a prescribed density $m = g$ on a Dirichlet wall is refused, since no oracle checks a meshless density (#2581).
- **Their arrays are MLS coefficients, not values at the nodes** (#2672). A source term or $H(m)$ that reads $M$ as
  values reads the coefficients.
- **Safe Mode refuses the scheme**, since `problem.solve(scheme=NumericalScheme.MESHLESS_GALERKIN)` has no way to pass
  the nodes (#2569). Build the two solvers with `collocation_points=` and hand them over:
  `problem.solve(hjb_solver=..., fp_solver=...)`.
- **A coupled solve on a 2-D grid problem does not run**: the HJB is handed $u(T)$ in the grid's shape and refuses it
  with numpy's broadcast error (#3058).
- **A coupled solve refuses a pair whose two halves differ in a key its owner compares** (#3080): their nodes, `delta`,
  `degree`, `n_gauss`, the quadrature points a `domain` keeps, `nitsche_penalty` where either half's wall is not pure
  Neumann, and `streamline_diffusion_scale`. Each coupler and `MFGResidual` refuses it at construction, slot by slot on
  the multi-population, regime-switching and graph couplers, and so does `create_paired_solvers`;
  `check_solver_duality` reports it `NOT_DUAL`. `backend` is not compared, and neither is the FP's own
  `boundary_conditions=`: a no-flux HJB beside an FP given its own Dirichlet 0, and the reverse, are admitted (#3104).
- **The two halves' drift blocks are not each other's transpose** (#3083).
- **`streamline_diffusion_scale` is the SUPG strength $c$, a finite $c \ge 0$.** 0, the default on both solvers, turns it
  off, and 1 is the canonical value. A positive scale on the HJB requires `use_newton=True`, since the HJB adds it only
  on its Newton path, to the residual and the Jacobian.
  - **Without it, a coupled solve's density went negative** (#3060). On #3060's case at d85451207 (21 nodes on a line
    between no-flux walls, `delta` 0.15, $\sigma = 0.2$, $T = 0.5$, $u(T) = \sin(\pi x)$, Nt 5, three coupling
    iterations), the FP returned values down to $-20.8$ from $m_0 = 1$, the negative part of a level up to 80% of its
    positive part. The solve reports them, as § *The measure* says of the
    meshless FP, and does not refuse them: the scale is the caller's to choose (user ruling, 2026-12-10).
  - On the same case at Nt 50, equal scales of 0.001, 0.1 and 0.3 on the two halves left negative parts of 66%, 31%
    and 1.1% of a level's positive part, and 0.5, 0.7, 1 and 2 left none. No positive scale run on #3060's three other
    cases left one: 0.3, 0.5, 0.7, 1 and 2 on each, and 0.001 and 0.1 on the first case too. `measure_sd.py` and
    `scale_sweep.py`, attached to #3057 (comment 7584566798), ran them at d85451207.
  - No coupled solve has been run in 2-D (#3058). The FP alone, at a scale of 1 in the plane, left a negative value
    (`test_streamline_diffusion_cleared_the_line_and_not_the_plane`).

---

## 8. Arrays, grids and time

- **Time is the leading axis.** A solution field is `(Nt + 1, Nx_points)` in one dimension and
  `(Nt + 1, *grid_shape)` in general. `mfgarchon/types/arrays.py` records the layout; its aliases are
  bare `NDArray` and enforce nothing.
- **Spatial axes follow `indexing="ij"`**, so axis 1 is $x$ and axis 2 is $y$. Nothing checks the
  pairing of a tensor row or a grid spacing with its axis, and a mispairing is silent (#1911).
- $u$ is solved **backward** from $u(T,\cdot) = g$ and $m$ **forward** from $m(0,\cdot) = m_0$. Both
  are stored in the same forward-time layout, index 0 being $t = 0$.
- A spatial field carries no time axis. A per-point volatility tensor is `(*grid_shape, d, d)`, grid
  axes leading, matrix axes trailing.

*Not yet met (#2429): vector fields have two layouts — FP-FDM's `drift_field` is
`(Nt+1, d, *grid_shape)` and FP-FVM's is `(Nt+1, *grid_shape, d)`.*

### Counts: intervals versus points

**`Nx` counts intervals; `Nx_points` counts points**, and `Nx_points = Nx + 1` per axis. The spacing
is $L/N_x$. The same split holds in time: `Nt` counts steps, `Nt_points = Nt + 1`, `dt = T / Nt`, and
the time grid is `tSpace`, of length `Nt_points`. `Nt` is an integer of at least 1, and a problem's constructor and
`solve(Nt=...)` refuse anything else by name.

**The two halves live on different objects.** Time is the problem's: `problem.Nt`, `.Nt_points`,
`.dt`, `.tSpace`, and `problem.T`, supplied through `Conditions(T=...)`. Space is the domain's:
`grid.Nx`, `.Nx_points`, `.coordinates` (a tuple of read-only coordinate arrays, one per axis),
`.num_spatial_points` (the product of `Nx_points`) and `.get_spacing(axis)`. There is no
`problem.Nx`, no `problem.xSpace` and no `problem.dx`.

`problem.solve(Nt=...)` solves on a different time grid without changing `problem.Nt`, so a result's
time axis is that solve's `Nt + 1`, not `problem.Nt_points`.

**There is no scalar spatial step.** `get_spacing(axis)` returns a float on a uniform grid; on a
`spacing_type="custom"` grid it returns the array of local spacings,
`np.diff(grid.coordinates[axis])`. There `grid.spacing[axis]` is `None` and `get_grid_spacing()`
raises. A caller may not assume a number.

**A periodic axis of a `TensorProductGrid` is endpoint-inclusive.** On an axis declared periodic
(`periodic_dims=`) with `Nx_points=[11]`, `x[0]` and `x[-1]` are one physical point, and the spacing is
$L/N_x$. `periodic_layout` reads this layout, `PeriodicGridConvention.ENDPOINT_INCLUSIVE`, off the
period, the node count and the spacing (§ *Periodic axes* below).

A parameter named for one count and holding the other is a defect, not a style choice, and an array
shape is written with the point count. *Not yet met: several internals bind `Nx` to a point
count (#2429), and many docstrings write a shape with `Nx` or `Nx+1` where `Nx_points` is meant (#2236).*

### Periodic axes: which wrap, and how many nodes each spans

**Which axes wrap, and with what period, has one owner** (`periodic_axes` in
`geometry/protocols/topology.py`, #3125): the axes the domain declares when it is built (`periodic_dims=` on a
`TensorProductGrid` or a `Hyperrectangle`), each with the span of its bounds as its period. A boundary condition
does not decide it. On a domain with a periodic axis a BC governs the faces of the other axes. Wherever a BC meets
the periodic axes, when it is bound (`BoundaryConditions.bind_geometry`) and wherever a computation reads it beside
a domain or `periods=`, one function decides what is refused (`wrapped_axes` in `geometry/boundary/conditions.py`):
a segment naming a face of a periodic axis; and on a domain periodic on every axis, which has no face, a BC carrying
any segment or a `default_bc`. `BoundaryConditions(dimension=d)` passes, and so does `bc=None`. A face of a periodic
axis is not a face of the domain (`BoundaryConditions.box_faces`), so a segment placed by `region`, `sdf_region` or
`region_name` only on such a face governs none, and is refused where a segment that governs no face of a walled
domain is: by the owner's check before it resolves a face, and by the particle solver's check of the faces its
particles cross. A computation handed
an array and no geometry takes `periods=` as `periodic_axes` gave them for the grid the array lives on; one handed
both may pass periods that agree with the geometry's, and different ones are refused. A ghost buffer handed
`bc=None` wraps every axis, and refuses an axis that has no period.

**How many distinct nodes a wrapping axis spans has one owner** (`periodic_layout` in
`geometry/boundary/periodic.py`, #2910, #3125), decided per axis from its period $L$, its node count $n$ and its
spacing $h$: $n - 1$ where $L/h = n - 1$, the last node the first's twin (`ENDPOINT_INCLUSIVE`), and $n$ where
$L/h = n$, the last node one cell short of the period (`ENDPOINT_EXCLUSIVE`). Anything else is refused: it is
another grid, or an array that already holds ghost nodes. `periodic_spans`, and a grid's `periodic_axis_spans`, read
it, so a grid whose axes differ in layout spans each axis by its own.

The endpoint-exclusive layout can be solved only on a user's own grid class: a `TensorProductGrid` holds it as
`custom_coordinates`, which the grid solvers refuse. HJB-FDM, HJB-WENO, FP-FDM and FP-FVM solve on it, and `test_one_torus_in_two_layouts_gives_one_density` holds each to its answer on the inclusive grid of
the same torus. These refuse it (#2910):
- `HJBSemiLagrangianSolver`, whose interpolation and diffusion sweeps take the last node as node 0 again;
- the FP velocity builder in 1-D, where an exclusive axis has $n$ faces, and FP-FVM reads $n$ values as velocities at
  the nodes. A quadratic control cost can use the value function instead (`potential_field`); any other needs a grid
  that repeats its first node;
- `FPSLSolver`, which refuses any grid that is not a `TensorProductGrid`.

### Spatial parameters are per-axis sequences

A spatial quantity is a sequence with one entry per axis whatever the dimension: `Nx_points=[101]` in
1-D, `Nx_points=[101, 81]` in 2-D, and likewise `bounds`. A scalar `Nx` or `Nx_points` is accepted in
1-D and converted, without a warning; `bounds` has no scalar form, and a flat `(lo, hi)` is read as two
axes and refused. The sequence form is the convention, and library code uses it.

`Nx` and `Nx_points` are mutually exclusive and supplying both raises.

---

## 9. The measure

- **The library does not rescale `m_initial`.** A density whose integral is not 1 is reported and
  used as given; normalising is a modelling decision, not a requirement.
- **The library applies no processing of its own to data** (user ruling, 2026-11-04; `AGENTS.md` § *The library does
  not repair data*). A value is not moved to where the code would like it to be: no clip, floor, shift, regularization or
  renormalization of a density. A callable may do so at its own choice, which changes the equation being solved. The
  census of the sites that do not meet this yet is open under #2485.
  - **FP-FEM and the meshless FP keep a step's negative values.** The meshless FP is experimental
    (§ *The meshless Galerkin pair is experimental*). Nothing is added to the mass. Their size goes in a
    logged warning, one per FP solver in a solve, and a `warnings` filter does not see it, and in
    `result.metadata["fp_negative_density"]`: per time level, `fraction`, the negative part against that level's positive
    part, and `minimum`; then `cumulative`, `largest`, `largest_level`, `lowest`, `lowest_level`, `levels_negative` and
    `levels`. The record is a list on several FP solvers, and is in `info` on `NewtonMFGSolver`. A solver called
    alone holds it as `last_negative_density`. On the meshless FP these are MLS coefficients, not the density at a
    point (#2672). A level that is all NaN holds no negative in this record.
  - **A non-finite value function ends a coupled solve at the guard all seven couplers share.** It logs the site, the
    iteration and the minimum of the density that solve was handed, and returns `converged=False`, without raising. `np.log(m)`
    in a `coupling` or a `source_term_hjb` reached it on the six couplers that take FP-FEM, at 81 nodes and sigma 0.3, and on
    `FictitiousPlayIterator` on the meshless FP, at 21 points and sigma 0.1. A direct `H(t, x, p, m)` returns what the body
    returns. A solve can end otherwise:
    `NewtonMFGSolver` past its warm-up raises "a sweep's change must be finite" (#2578), as does a `source_term_fp` that goes
    non-finite on every coupler but `FixedPointIterator`; other HJB solvers on the meshless FP have raised their own errors,
    or stayed finite to `converged=False` with only the warning. A read that stays finite, such as `1/m`, is not caught, and
    only the warning covers it. A density with a negative past the round-off gate has no measure, so
    `ParticleMeasure.from_density`, and `track_measure_field` through it, refuses it.
  - **To clip a step anyway is a change of scheme, and it is the caller's:** a subclass of `FPFEMSolver` whose
    `solve_fp_system` clips what it returns has run, and the coupled solve converged with `np.log(np.maximum(m, 1e-10))`
    on 81 and 289 nodes where the solver alone blows up.
- **The measure has one owner**, `mfgarchon.utils.numerical.quadrature`, exposed on
  `TensorProductGrid` as `integrate`, `measure_weights` and `quadrature_weights`, and correct on
  graded axes. A bare `np.sum(m) * dx` is a *different functional* even on a uniform grid: it gives
  each end node a full cell and over-counts by $\tfrac{dx}{2}(m_0 + m_N)$. Each node owns its part of the
  domain between its bounds: half a cell for an end node on the wall, a full cell for a cell-centred one or on a
  periodic axis that leaves out its end node. A node outside the bounds by more than a rounding is refused (#2769).
  A `CartesianGrid` of the user's own that gives no `measure_weights` is measured by the same rule and under the same
  name, `grid`. A mesh carries its own measure, `mesh`: `MeshData.nodal_measure`, the integral of each vertex's order-1
  basis function, which sums to the measure of its cells (#3065). A cell whose computed volume is 0 or that gives a
  corner no positive weight, and an element that is not an order-1 line, triangle, quad, tetrahedron or hexahedron, are
  refused, and so are triangles in 3-D. This does not find every quad or hexahedron whose nodes are in a wrong order. A network is measured on its nodes. Another 1-D geometry's nodes are scattered points, measured by
  `uniform-cell`: their average times the length of the bounds, which counts a hole in the domain. In 2-D and 3-D it is
  `point-average`, the average alone, which is not an integral: the initial density's mass is then not known, the user
  is warned so, `initial_mass` holds the average and `mass_conservation_error` is `None`. A mesh with points in no cell,
  such as an order-2 one that lists its edge midpoints, is measured by `point-average` too (#3169, #3170).
  `MFGProblem.spatial_measure()` makes that choice, once
  per problem (#2555). It returns the measure as per-node `weights`, and its `integrate` is their
  weighted sum in every branch. A consumer that needs the weights reads them there rather than
  rebuilding them, and a geometry with an `integrate` but no `measure_weights` is refused (#1642).
  *Not yet met (#2429): live sites outside that fallback still measure with `np.sum(m) * dx`,
  mostly particle/KDE diagnostics, among them the mass figures #3067 lists.*
- **Mass conservation needs both the boundary condition and a conservative discretisation.** Under
  no-flux and periodic boundaries the divergence-form schemes, FVM and the splatting semi-Lagrangian
  solver conserve mass to rounding; FP-FDM's `gradient_upwind` and `gradient_centered` schemes did not,
  could lose most of it, and were removed in #2007. Under absorbing boundaries the invariant is that the mass lost equals the
  accumulated boundary flux. Conservation and discrete adjointness are separate properties, tested
  separately.
- **Renormalisation is a per-solver property, not a convention.** `FPSLSolver` does not rescale,
  because its splatting conserves; `FPParticleSolver` pins every slice to the caller's mass under `kde_normalization="all"`. Comparing
  $\int m$ across solvers therefore measures the solver as well as the physics.
- **A density converges in a named norm.** At $\sigma = 0$, for a given drift, `FPSLSolver`'s density converges
  in $W_1$, which is what its scheme's theory gives (Carlini–Silva, arXiv:1708.02042, Theorem 4.1: on
  $\mathbb{R}^d$ without a boundary, under its (H)-(Lip) and $\Delta x^2 = o(\Delta t)$, every limit point in
  $C([0,T];\mathcal{P}_1(\mathbb{R}^d))$ solves the equation; at $\sigma = 0$ with a Lipschitz drift that
  solution is unique). It does not converge pointwise where a component of the drift changes sign along its own
  axis, since the deposit's rate departs from the equation's there; in 1-D a compressive stagnation point on a node
  gets twice the equation's rate (#2468, #2645). Where $\sigma = 0$ drives mass into a wall, the exact law has an atom there
  and $L^1$ does not converge either. With $\sigma > 0$, away from walls, the density converges pointwise; where
  mass reaches a no-flux wall, at the default `diffusion_theta`, it need not (#1855). Beyond the semi-discrete
  steady state's wall bias, which is first order in $h$, the split step adds an excess of the same sign of about
  $K(1-\theta)\,|\alpha|\,\Delta t/h$, with $\Delta t$ the step the advection takes and
  $|\alpha|\,\Delta t/h \le 1$. On #1855's 1-D fixture $K$ is between 0.74 and 0.97 at the wall the drift points
  into, and between 0.80 and 1.76 at the other, where it rises with $|\alpha|\,\Delta t/h$. That excess does not
  refine away along $\Delta t \propto h$ at $\theta = 0.5$ and is absent at $\theta = 1$. The library leaves that
  trade-off to the caller; the sub-stepped case and the price are stated at `FPSLSolver`'s `diffusion_theta`. A peak
  value or a plot of an FP-SL density is a pointwise reading.

### What a tolerance bounds

**The outer coupling tolerance bounds a relative change, measured in the discrete $L^2$ norm** whose
measure is the problem's own, the owner above, not a scalar `dx` (ruled 2026-10-08): the change one
sweep makes, the map's output against its input and never the damped step (#1684), relative to the
output's size, for $u$ and for $m$. An iterator over several fields, whether populations, regimes or
graph nodes, takes the max over fields of each field's relative change in its own measure. There is no
absolute criterion unless the caller asks for one with `absolute_tolerance`. A non-finite change is
refused, not judged: the verdict raises, naming the value, and the max over fields raises first, naming
the field (#2578). All six coupling iterators read the owners: `MFGProblem.spatial_measure()` for the
measure, `sweep_change` for the change, and `check_convergence_criteria` for the verdict (#2555); the
three over several fields also read `worst_sweep_change` for the max over fields (#2578).
`tests/unit/test_alg/test_c1_change_has_one_owner_2512.py` holds to the owners everything under
`alg/numerical/coupling/`, and any other module of `alg/` that references `PicardConfig`, its `picard`
attribute, `BaseCouplingIterator`, `check_convergence_criteria`, `sweep_change` or `worst_sweep_change`;
those names approximate "takes the outer tolerance". It fails if one of them measures this change, or
decides on it, itself, through the shapes its docstring lists (#2512). `NewtonMFGSolver` stops on the
same kind of quantity, its Picard residual, the map's output against its input; its map is the Jacobi
one, where `FixedPointIterator`'s is Gauss-Seidel, with the same fixed point. After its warm-up and at
each iterate its Newton loop evaluates, it decides through `sweep_change` and
`check_convergence_criteria` on `solve(tolerance=)` (#2565).
`HomotopyContinuation`'s corrector, with its own `corr_tol`, and `PrimalDualMFGSolver`, which stops on an
optimisation residual and its own density change, are separate algorithms with their own tolerances.
This convention does not govern them (#2573).

**A converged solve returns the pair the tolerance judged.** A sweep measures the change of the pair it starts from. A
change that meets the criterion ends the solve at that pair; the damped update of it, whose own change no sweep has
measured, is taken only when the criterion is not met. The six coupling iterators and `NewtonMFGSolver` do so. A solve
whose budget runs out returns its last update, or its start under a budget of 0. So a start whose first sweep meets the
criterion comes back as it was given:

- a warm start's first level and terminal row are then the caller's, not $m_0$ and $u(T)$; the change that met the
  criterion includes their difference, but is taken over all time levels, so at that one level the difference can be
  larger than the tolerance;
- `mass_conservation_error` is then None, since no FP step of that solve produced the density.

**The norm of a convergence quantity has one owner**: `SpatialMeasure`'s `l1`, `l2` and `linf`, on the
measure `MFGProblem.spatial_measure()` returns and under the name it gives that measure: `grid`,
`mesh`, `uniform-cell`, `point-average` or `node-sum` (#2566), which § *The measure* defines. Each reduces the trailing spatial axes, so a
`(time, *spatial)` history gives one value per time row; `linf` is $\max|f|$ over the measure's nodes. Code
below `core` cannot import the measure and takes the norm from its caller, as `sweep_change` takes `l2=`.
Each criterion that reads it, with its quantity:
- the outer coupling tolerance: the change above, $\sqrt{\Delta t \sum_n \lVert f_n \rVert_{L^2}^2}$ over every
  time row, through `l2`;
- the FP-output rule's blow-up stop (`FPOutputRule`, #1489): the largest $L^1$ norm of $m$ at one time level,
  through `l1`, against `FP_MASS_BLOWUP_FACTOR` times the same figure in the solve's first FP output. A route
  whose components exchange mass (`MassInvariant.TOTAL`: `GraphMFGSolver`, `RegimeSwitchingIterator`) reads one
  figure, the largest over $t$ of the sum over components of each one's $L^1$ norm at $t$; the others read one
  figure per component;
- the inner HJB stop below: the residual through `l2`, and its bound through `osc` and `l2` (#1885).

The coupled routes' reported mass drift is not a criterion. It is read on the same measure, through `integrate` (#3065).

*Not yet met (#2566): the other iterations' own stops, the reports and public utilities that compute a norm
of their own, $W_1$ and the test oracles are its stages 3 and 4 (#3067). `tests/unit/test_alg/test_norm_of_a_convergence_quantity_has_one_owner_2566.py` allows each by qualified
name, with the stage that removes it, and fails on a place it has not classified.*

**The inner Newton tolerance bounds the stop's share of $u$'s error relative to $u$'s oscillation.** A step
from $U^{n+1}$ to $U^n$ stops at the first iterate $u$ with
$\lVert F_n(u)\rVert \le \tau_n = \mathrm{rtol}\,(\operatorname{osc} U^{n+1} + \Delta t\,\operatorname{osc}_P F_n(U^{n+1}))/T + \rho_n$,
`newton_tolerance` being rtol. Here $\lVert\cdot\rVert$ is the measure's `l2` and
$\operatorname{osc} v = \lVert v - \bar v\rVert$, with $\bar v$ the measure's mean; $\operatorname{osc}_P$ is taken
over the rows $P$ that hold the PDE, those the boundary condition does not replace, in the measure restricted to
them. $F_n(u) = (u - U^{n+1})/\Delta t + H - S$ on $P$, so a step's error in $u$ is about
$\Delta t\,\lVert F_n\rVert$, and a stable backward sweep accumulates about $T \max_n \lVert F_n\rVert$: the stop adds
about rtol to $u$'s error relative to its oscillation. **The stop is scale- and gauge-invariant:** scaling $u$ scales
$\tau_n$, and a constant added to $u$, from a source, a running cost or a terminal cost, moves neither oscillation,
since it reaches $F_n$ only on $P$ and uniformly there.
$\rho_n = 100\,\varepsilon\,(\lVert U^{n+1} - c\rVert + \Delta t\,\lVert F_n(U^{n+1})\rVert)/\Delta t$, with
$\varepsilon$ double precision's, holds the bound above rounding where both oscillations vanish. FDM's and GFDM's
Newton steps solve for $u - c$, with $c = c_0 - \Delta t\,\overline{F_n(c_0)}$ and $c_0 = \overline{U^{n+1}}$ taken as
a constant field, each of these two bars being the plain average over the nodes (`base_hjb.level_of_a_step`), so that a
constant in $u$ enters neither the bound nor the rounding that the diffusion multiplies by $4D/h^2$. A constant in the running cost enters the bound by what one step adds, in
$\Delta t\,\lVert F_n\rVert$. Where a wall is Dirichlet a row reads $u$ itself, and there, as with
`solver_type="fixed_point"` and in the weak form, $c = 0$:
$\rho_n$ then grows with a constant, and binds once $u$'s size exceeds $\mathrm{rtol}\,\Delta t/(100\,\varepsilon\,T)$
times its oscillation, $2.3 \times 10^6$ at rtol $10^{-6}$ and $N_t = 20$. **The solve as a whole is not
gauge-invariant, in three places:** 1-D FDM's Newton step cap is absolute (#3076), the outer Picard stop is relative
to $\lVert U\rVert$, so $U$'s constant mode lags (#2573), and Aitken's factor weighs $U$'s corrections by
$\lVert U\rVert$ too. The norm is the measure's `l2`, through
`base_hjb.hjb_residual_norm` on every path, and the line searches' merits and the 1-D step cap read it too; the
2026-10-08 ruling settled the norm and its owner (#2429 comment 6056719248, C2), and the 2026-12-10 ruling settled
the form (#1885). `base_hjb.hjb_step_threshold` forms $\tau_n$, and `base_hjb.checked_inner_tolerance` refuses a
`newton_tolerance` that is not a finite number greater than 0, on 1-D and n-D FDM, on GFDM and on the weak-form
Newton path.

**The fixed-point path** recovers $F_n(u)$ from $G(u) - u$ row by row, $-(G(u) - u)/\Delta t$ on $P$ and
$-(G(u) - u)$ on the replaced rows, and stops on the same $\lVert F_n(u)\rVert \le \tau_n$. The bound certifies the
iterate it measured, $u$; the point the solver returns is one relaxed step from it,
$u + \mathrm{relaxation}\,(G(u) - u)$, which is $G(u)$ itself at `HJBFDMSolver`'s default `relaxation=1.0`.

**GFDM's measure** is built once, at construction. When the collocation points are the grid's nodes, row for row in
C order to $10^{-9}$ of the finest spacing (`tensor_grid.points_are_grid_nodes`, which GFDM's density reading also
uses), it is the problem's `spatial_measure()`, its weights flattened in C order. Otherwise, shuffled grid nodes
included, it is the point-average measure over the collocation points, weights $1/n$, so no grid weight is applied by
index to a node it does not belong to. GFDM's stop, its Armijo merit, its $\tau_n$ and its failure record read it.

**The weak-form Newton path** (`WeakFormHJBSolver`, which `HJBFEMSolver` and the experimental `MeshlessGalerkinHJBSolver`
take with `use_newton=True`; § *The meshless Galerkin pair is experimental*) stops on the same bound, with its last
Newton correction $\delta$ over $\Delta t$ in the residual's place: $\lVert \delta/\Delta t\rVert \le \tau_n$, where the
first correction over $\Delta t$ stands for $F_n(U^{n+1})$. It needs no $M^{-1}$: $-\delta$ is the error of the iterate it
corrects, which $\Delta t\,\lVert F_n\rVert$ estimates, less the error it leaves. What it leaves is of second order where the
Jacobian is exact. At order 2 above 1-D and with streamline diffusion the Jacobian is approximate, Newton converges
linearly, and what it leaves is a share of the error. $P$ is the dofs that no condensed Dirichlet condition holds; a
held dof takes its value before the first correction, which is 0 there. The bound judges the iterate before the last
correction, and the solver returns the one after it. On FEM order 1 the measure is the
problem's; at order 2 and on the meshless solver it is the point average over the dofs. The order-2 basis integrates to
0 at a triangle's vertices, so its own weights are not a measure of them (#3169).

### A kernel density bandwidth is a factor

**In kernel density estimation, a `bandwidth` argument is a factor multiplied by the sample standard
deviation**, as in `scipy.stats.gaussian_kde`, and an absolute width goes through a separately named
keyword. `"scott"` and `"silverman"` mean scipy's definitions: $n^{-1/(d+4)}$ and
$\left(n(d+2)/4\right)^{-1/(d+4)}$ (ruled 2026-10-08). The kernel is a Gaussian with covariance
factor² × the sample covariance, full in every dimension, as scipy builds it. A kernel length scale that is
not a density estimate, such as a graphon's, is not covered. The owner is
`utils/numerical/particle/interpolation.py`: `estimate_kde_bandwidth` states the rules; `kde_factor`,
`kde_kernel_covariance` and `kde_kernel_widths` turn a bandwidth into a factor, a kernel and the kernel's per-axis
widths, refusing anything else by name; and `kde_sample_has_spread` decides, at the conditioning bound it states,
whether a sample has a kernel (#2556).
The library's own estimators read it there. The reflection estimator adds the sample's kernel at each image
of the evaluation point across a nearby wall, which is the method of images with each particle's image
carrying the reflected kernel; so its derivative normal to a wall vanishes on the wall for any sample covariance,
for a kernel narrower than the domain (one image per wall: a kernel that reaches the far wall would need the images'
images).
*Not yet met (#2556): public readers that take a number as an absolute width (`ParticleMeasure.to_density`,
`torch_utils.GaussianKDE`, `ParticleDensityQuery(bandwidth=)`, `beta_kde`, `create_ghost_particles`, and the
Wendland kernel of `gaussian_kde_gpu`), and `ParticleDensityQuery`, which states the rules itself, so
`FPParticleSolver`'s meshfree density query (a callable drift with no initial density) reads its Scott rule whatever
`kde_bandwidth` is.*

---

## 10. Geometry

### Signed distance — two polarities, and they are not interchangeable

| object | convention |
|---|---|
| `Domain.signed_distance`, including `DifferenceDomain` | $\varphi < 0$ **inside the navigable domain**, $\varphi > 0$ outside it |
| an **obstacle's** SDF — `obstacle_sdf` for stencil filtering, `obstacles_sdf` for cloud geodesics | $\mathrm{sd} \le 0$ **inside the obstacle**, $> 0$ navigable |

These are opposite, deliberately: a domain answers *are you in the region we solve on*; an obstacle
answers *are you in the thing we avoid*. `DifferenceDomain(box, obstacle)` is a **domain** and takes the
first convention — passing its `.signed_distance` where an obstacle SDF is expected blocks every
segment that samples the navigable region. For one obstacle, pass that obstacle's own
`.signed_distance`; for several, the SDF of their union (`UnionDomain(...).signed_distance`).

Consequences that are easy to invert:

- masking a field to the navigable region is `raw[sd <= 0] = 0` for an obstacle SDF and
  `raw[sd > 0] = 0` for a domain SDF;
- a soft wall that is 1 at and beyond the wall and decays into the navigable region is
  $\exp(\min(\varphi, 0)/\varepsilon)$ for a domain SDF and $\exp(-\max(\mathrm{sd}, 0)/\varepsilon)$ for
  an obstacle SDF;
- $-\varphi$ is the distance to the nearest boundary of any kind; an obstacle's $\mathrm{sd}$ is the
  distance to that obstacle only.

**A normal derived from an SDF points out of whatever that SDF is negative inside.** $\nabla\varphi$
is the outward normal of the domain; $\nabla\mathrm{sd}$ points out of the obstacle, into the
navigable region. Name which SDF a normal came from before using it.

### Normals on a boundary condition

A boundary condition written $\partial u/\partial n = g$ uses the **outward normal of the
computational domain**, at every wall, in every dimension.

### The graph Laplacian

**$L = D - A$, positive semidefinite, with $D$ the weighted degree** $D_{ii} = \sum_j w_{ij}$, the node
strength (ruled 2026-10-08). It enters diffusion with a minus sign:
$\partial_t m = -\tfrac{\sigma^2}{2} L m + \dots$, so the graph Laplace operator is $\Delta_G = -L$. The
owner is one function that forms $L = D - A$ from a weighted adjacency matrix (ruled 2026-10-08);
this file names it `graph_laplacian(adjacency)`, in `geometry/graph/laplacian.py`.
`SupportsGraphLaplacian` stays the interface consumers type against; it is not the owner. Every
implementer calls the owner and supplies only its adjacency. *Not yet met (#2429, #1951): the owner does
not exist yet, and the geometry getters, `NetworkData`, the network backends and `LaplacianCoupling` each
form $L$ without it (#2429 lists the sites); `node_degrees` returns the combinatorial degree on the igraph and
networkit backends and the strength on networkx; `LaplacianCoupling.compute_fp_source`
returns $+\kappa (Lm)_i$ as an FP source term, so it enters as $\partial_t m = +\kappa L m$, the
opposite sign; the network FP solver assembles $-\tfrac{\sigma^2}{2} L m$ inline from edge weights
rather than reading $L$, and its inline comment's sign contradicts its arithmetic; and the protocol's
docstring writes the diffusion as $-\sigma^2 L m$, without the $\tfrac12$.*

### Particles at a wall

**One owner applies a particle's wall rule for each boundary type** (reflect, absorb or wrap), and a
boundary helper never mutates the caller's array (ruled 2026-10-08). On a box, reflection is owned by
`reflect_positions` in `geometry/boundary/corner/position.py`, the module #521 consolidated; absorption by
`absorb_at_walls` beside it; and wrapping by `wrap_positions` in `geometry/boundary/periodic.py`. Each rule's
arithmetic on one axis is `corner.fold_axis` and `periodic.wrap_axis`, on NumPy or a backend's array module: the fold
lands in [lo, hi] and the wrap in [lo, hi), as the result's dtype holds them, and only a result rounding left outside
is moved, under a refusal bounded by the rule's own rounding (#2830). An absorbed
particle is removed and never moved, and the mass it carried leaves through the wall (§ 9). Its exit position is where
its reader last saw it: the contact for a reader of the path, the end for a reader of the end. A structural
guard (`test_particle_wall_has_one_owner_2550.py`) fails if a function under `mfgarchon/` outside the owners applies a
box wall rule to positions in one of the shapes its docstring lists: a modulo, a mirror or a shift by the box, or a
clip to it. It allows by name the owners' per-axis rules (`fold_axis`, `wrap_axis`), the contact loop, and code
that is not a box wall rule for particles: the semi-Lagrangian
departure-point folds (#2815), a KDE's reflection ghosts, and clips with another purpose (a control's or a field's
bounds, a point read for its segment, the geometry API's projections).

**The particle solver reads a step by its path.** It ends each CPU step at its first contacts with the particles'
boundary (`reflect_at_first_contacts`, #2733): it reflects a particle specularly at a contact, absorbs one at a
contact on an exit, and at a contact on a periodic face goes on with the rest of the step from its image on the
opposite face (#2704). It reads the boundary condition only at a contact on the box. The contact loop is the path
rule's owner; on the box its reflections agree with `reflect_positions`'s fold to rounding, short of its cap on
reflections per step (`test_contact_loop_2733.py`).

**At a corner one of whose faces is periodic** (`applicator_particle.periodic_corner_actions`, ruled 2026-10-26), a
face of an axis the geometry declares periodic wraps its axis, and the owner's corner order (priority, then DIRICHLET
before a natural condition, then a placed segment before a global one, then declaration order:
`BoundaryConditions._corner_key`) runs over the corner's other faces only and decides only whether the particle is
absorbed, the one bit a corner cannot split per axis. If it is not absorbed, each face at the corner that the step
crosses there, reaching its plane within the tie band along the path, acts on its own axis: a face of a periodic axis
wraps it, and any other face reflects the particle along it by its own segment. A face the step moves along or away from, or toward without reaching
it within the band, is not crossed there and takes no action; the path meets it later or not at all. Where the rule
bites differs by reader. For a
path it decides a tie, a step through a corner within the contact tolerance, which has probability zero outside that
band, and a step that starts at a corner, as placed initial particles can; it is there so the answer is determined.
For a reader that has only a step's end, an end past two faces has positive probability, and the rule carries real
weight there (#2550).

**A reader that has only a step's end** (`ParticleApplicator.apply`, public and no longer on the solver's path) reads
the end at its nearest point of the box. An end at or past a face, within the reader's reach band, is at that face. The
segment its nearest point takes, on one face that face's and at a corner the owner's corner order, decides whether the
particle is absorbed. If it is not, each face the end is at or past acts on its own axis: a face of
an axis the geometry declares periodic wraps it, and any other folds it by its own segment (`reflect_positions`). A face the nearest point is read on but the end has
not reached takes no action on its axis; at a corner its segment still takes part in the corner order, so it can decide
the absorption. This is the tie rule above, with "the step crosses it there" read as "the end is at or past it"
(#2550, #2803's shape).

**The bands**, in one place. An end reader's reach band is its own (`walls_reached`): `ParticleApplicator` takes an end
within `ONWALL_TOL` = 1e-10 of a face, absolute, as at it; `MeshfreeApplicator`'s absorbing mode takes a particle on or
past its geometry's box, band 0, or on its geometry's boundary at the geometry's own band (`is_on_boundary`; for an
`ImplicitDomain` `SDF_BOUNDARY_TOL` = 1e-8 on the signed distance). `ParticleApplicator` reads the segment at the
nearest point within `SDF_BOUNDARY_TOL` + |bound| · `BOUNDARY_REL_TOL` = 1e-8 + |bound| · 1e-12 of a face
(`_faces_at_point`), so it can read a face the end has not reached, which then takes no action on its axis. The path
reader's tolerance is `CONTACT_EPS` = 1e-12 of the box's diagonal (#2733 D4). A non-finite position is refused by
name, by the contact loop (`ImplicitDomain.first_contact`) and by the end readers' owner (`walls_reached`) alike.

**The 1-D helpers** (`utils/particle_utils.apply_boundary_conditions_numpy` / `_gpu`). The NumPy one folds and wraps
through the owners. The particle solver's 1-D GPU path calls the GPU one, which folds and wraps on the device through
the owners' per-axis rules (#2830); `test_particle_wall_owners_2550.py` pins it against the owners. Both refuse
"dirichlet" by name, since a function that returns positions cannot remove a particle and a clamp keeps the mass
that should leave; both refuse a non-finite position, as the owner's reach does. No helper measured mutates the caller's
array.

*Not yet met (#2693): on a geometry that is not a box, `MeshfreeApplicator`'s particle modes read its bounding box.*

### Pointwise and bulk must agree

Where a routine can produce a normal, a weight or a stencil either pointwise or in bulk, the two are
one implementation, and a neighbour set that changes size invalidates any matrix built from the
previous one. *Not yet met (#2429): SDF normals disagree between the pointwise and bulk paths at a
singular point, and three finite-difference SDF-gradient implementations coexist.*

### A shared Neumann condition

On a BC the HJB and the FP share, a NEUMANN face is the HJB's: $\partial u / \partial n = g$, the
boundary cost per unit of boundary local time. `NEUMANN(0)` is the reflecting pairing, and the FP reads it
as zero total flux, $J \cdot n = 0$ (`NO_FLUX`; ruled 2026-10-08). A `NEUMANN(g)` with $g \ne 0$ is
refused at the FP (user ruling 2026-10-09): $g$ says nothing about the agents' mass at the wall, and a
mass flux through the wall is not a Neumann condition. The two equations' BCs are then specified
separately: the shared BC keeps `NEUMANN(g)` for the HJB, and the FP solver is given
`boundary_conditions=no_flux_bc(...)` for reflected agents. A value that is not provably zero, such as a
callable, counts as $g \ne 0$. `BaseFPSolver` owns the reading, through `bc_utils.fp_view_of_shared_bc`, and
`get_boundary_conditions()` and each FP solver's own resolution end in it. A NEUMANN handed to an FP
solver explicitly would mean $\partial m / \partial n = g$, which no FP solver implements, so it is
refused, $g = 0$ included; a reflecting FP wall is `NO_FLUX` (#2512, row B3).

### A Robin condition at the FP

An FP Robin condition, for a constant $D$ (FP-FEM, its one consumer, refuses a varying one), is a condition on the
total flux $J = v m - D \nabla m$: `ROBIN(alpha, beta, g)`
means $J \cdot n = (D / \beta)(\alpha m - g)$, equivalently $\alpha m - (\beta / D)\, J \cdot n = g$ (user
ruling 2026-10-10). It is not $\alpha m + \beta\, \partial m / \partial n = g$ where the drift crosses the
wall: written as conditions equal to $g$, the two differ by $(\beta / D)(v \cdot n)\, m$. With $g = 0$ it is
an exit at a finite rate, $J \cdot n$ proportional to $m$. `FPFEMSolver` imposes it from its own
`boundary_conditions`, because its weak form leaves $J \cdot n$ on the boundary; no other FP solver accepts a
ROBIN.

On a BC the HJB and the FP share, a ROBIN face is the HJB's, $\alpha u + \beta\, \partial u / \partial n = g$,
and it is refused at the FP whatever its coefficients: they do not say what the FP's would be. As for a
shared Neumann value, the shared BC keeps the ROBIN for the HJB, and the FP solver is given its own
`boundary_conditions`. `bc_utils.fp_view_of_shared_bc` owns the refusal (#2512).

### A prescribed flux at the FP

`FLUX` prescribes the total flux, $J \cdot n = q$ with $J = v m - \nabla(D m)$ (§ 5) and $n$ the outward normal: $q$ is
mass per unit time per unit boundary measure, outward positive, and $q = 0$ is NO_FLUX (user ruling 2026-10-09,
B-1). It is a condition on the FP alone. A BC the HJB and the FP share carries none, and
`MFGProblem.get_boundary_conditions` refuses one there (B-2); an FP solver takes it as its own
`boundary_conditions`. FP-FDM's implicit step puts $-q/(\Delta x/2)$ on the half cell of each wall node per FLUX
face, and FP-FEM the load $-\int_\Gamma q\,\varphi\,dS$, each with its operator unchanged. So each step changes the
mass by exactly $-\Delta t \int_\Gamma q(t_{k+1})\,dS$, the integral on the scheme's own face quadrature (FP-FDM's
nodal values on the trapezoid face weights, FP-FEM's facet quadrature), on a step that conserves mass under NO_FLUX,
with no Dirichlet face (a Dirichlet row exchanges mass of its own),
and, on FP-FDM, where its positivity clip leaves the step alone.

B-3 refuses a step where the flux takes the density negative past the gate (`refuse_what_a_flux_takes_negative`, one
owner for both solvers; user rulings 2026-10-09 and 2026-10-30). First, where the negatives the flux's part makes, at
nodes the step without it leaves non-negative, are more than `MAX_CLIP_MASS_FABRICATION` of the step's mass. Otherwise,
where the step without it is within the gate and either the flux's part deepens that step's negatives past it, counted
without netting on the mass of the step that holds them, or the step with the flux is past the gate itself, as a flux
that drains the positive mass makes it; neither refuses a step with no negative. Any other step whose own negatives are
past the gate is the scheme's, the flux's share included: FP-FDM's guard refuses it, and FP-FEM keeps its negative
values and reports them, as on any step. Every other solver refuses FLUX by name (#2581).

### A capacity-limited exit at the FP

A `flux_capacity` $c$ on an exit caps its outflow per unit boundary measure: on the exit, $m \ge 0$,
$J \cdot n \le c$ and $m\,(c - J \cdot n) = 0$, a local complementarity, so the excess queues inside the domain (user
ruling 2026-10-09, A-1 and A-3). It is offered for a standalone FP solve only, and every coupled solver refuses an FP
solver whose BC carries one: paired with an HJB that reads $u = g$ at the exit it is not an equilibrium, since as
$c \to 0$ the FP side becomes a wall while the HJB side stays an exit (user rulings 2026-10-10 and 2026-10-31). The
exit a coupled MFG is to use is the finite-rate one, #2581's PR 3, not yet implemented. The refusal reads the FP solver
a coupled solver is handed: a user's object that wraps a capped FP-FDM and hides its BC is not seen, as a user's own
coupling loop around `solve_fp_system` is not (user ruling 2026-11-01). [AMENDED 2026-11-24, user ruling, #2991] Such a
wrapper defines `BaseFPSolver.prescribed_density` or forwards it to the FP-FDM it wraps, which names no capped node; a
cold start refuses one that does neither, by name. FP-FDM honours it on a `DIRICHLET` exit with value 0 of
its own `boundary_conditions`, on `divergence_upwind`, as an active set within each implicit step: every exit node
starts absorbing; a node whose outflow over the step would exceed $c\,|\text{face}|\,\Delta t$ takes the `FLUX(c)` row,
and the step is solved again until no absorbing node exceeds its cap. A node's outflow is read off its no-flux row, the
one the scheme already assembles at a no-flux wall, so the trapezoid mass plus what the exits let out is the mass at
the returned level 0 plus what a source added and a `FLUX` wall let in. (Level 0 is the caller's density at every
wall, capped or not, and an uncapped exit lets its level-0 content out in the first step, #2984.)
A cap on the shared BC, on another type, on a `DIRICHLET(g \ne 0)`, on `divergence_centered` (where the
complementarity can have two roots at a node), on a face that meets a face not governed by a `NO_FLUX` segment, or on
any other solver is refused by name (#2581, #2575). That rule is read on the faces, so which segment governs a corner,
by priority or declaration order, does not decide it. A corner of the capped face that a `NO_FLUX` face governs is a
wall node: the cap then holds on the capped face less that corner's half cell, an $O(h)$ difference.

### What is not settled here

The remaining boundary-condition convention — ghost-cell placement on vertex- versus cell-centred grids —
is being reworked. Until that lands, the open boundary-condition issue,
#1456, is the record, not this file.

---

## 11. Component ownership

The problem decomposes into components, each parameter owned by exactly one:

| component | holds | parameters |
|---|---|---|
| `Model` | the game rules | `hamiltonian` or `lagrangian`, `volatility`, `volatility_kind`, `coupling_cost`, `terminal_coupling` |
| `Conditions` | the problem data | `u_terminal`, `m_initial`, `T` |
| domain | the spatial arena | the grid or geometry |
| `MFGProblem` | the assembly | `model` + domain + `conditions` + `Nt`, and the assembly-level `source_term_hjb` and `state_penalty` |

`Conditions` holds **callables**, not arrays, so the same conditions work at any resolution. $T$ is
physics and belongs to `Conditions`; $N_t$ is discretisation and belongs to the assembly.

Composition is by whole component — `with_model`, `with_domain`, `with_conditions` — and single fields
change through `dataclasses.replace`. There are no per-field shortcuts.

### A problem's inputs are given to its constructor

A problem holds what its constructor built from what it was given (#3018). An assignment the constructor does not make
is refused at its own line, and every route refuses by name, when it is built, an override of an input the problem
holds.

- **An assignment** is decided where it is made (`MFGProblem.__setattr__`):
  - a name its constructor writes is written only there: a parameter of `MFGProblem.__init__`, a value it derives
    from them (`dt`, `tSpace`, `m_initial`, `u_terminal`, the geometry's `dimension`, ...), a private name that stores
    one (`_volatility`, ...), and a library subclass's own (`StochasticMFGProblem`'s `noise_process`, ...). Assigned
    at any time, before `super().__init__()`, in a method `MFGProblem.__init__` calls, after it, or on a built problem,
    it is refused, naming where the input is given in each form. A dataclass field of that name is refused too, advising
    renaming the field and passing the value to `super().__init__()`; so is a class that defines the name as a
    property, at construction, and a subclass's `__setstate__` that restores it by assignment, advising
    `super().__setstate__(state)`;
  - any other public name is assigned before `MFGProblem.__init__` has returned on the problem, in a subclass's
    constructor ahead of `super().__init__()`, and refused after. The refusal advises, for a name nothing defines,
    setting it there or keeping data of your own in the components' `parameters`, given as `MFGComponents(parameters=)`
    in the components= form (a built problem holds them read-only); for an input, the input that gives it; for an
    accessor, defining it on a subclass;
  - where the class defines the name as a property with a setter, the setter runs, and each assignment it makes is
    decided in turn;
  - a field of the problem's own components, private ones included, is refused once `MFGProblem.__init__` has
    returned, except `boundary_conditions` (below). The components a caller gave, and a copy of the problem's, stay
    the caller's;
  - `Model` and `Conditions` are frozen: a field write raises at its own line, and `dataclasses.replace` gives a
    varied copy, from which `with_model` and `with_conditions` build a problem.

  Not decided by it: a deliberate `object.__setattr__`, or a write to an item of `vars(problem)`; state a subclass's
  `__setstate__` restores without calling `super().__setstate__(state)`. Since stage 1b of #3092, a private name is
  refused after `MFGProblem.__init__` returns as any other name is, and so is an assignment to `__dict__`;
  `problem.m_initial *= 2` raises at the read-only array and changes nothing (§ *The separable case*, "After the
  build, every object a problem holds refuses writes"). Two consequences of the deliberate write: a class's own
  `__setattr__` that writes by `object.__setattr__` without calling `super().__setattr__` assigns any name, `T` among
  them, unrefused; and a subclass's `__setstate__` that restores by `self.__dict__.update(state)` without calling
  `super().__setstate__(state)` leaves the problem and everything it holds unmarked, so a later write to them is not
  refused: one to its components' `hamiltonian` is not read by the solve (#3026's review 3). `super().__setattr__` and
  `super().__setstate__(state)` keep the refusals. *Not yet met (#3021):* an assignment to what a route holds, a
  solver's `problem` among them, is not refused, and a route built before it does not read it again.
- **What a problem derives from its inputs is the problem's** (#3028). Its constructor derives the Hamiltonian and
  Lagrangian every route reads once, from its own components' fields as they are when it is built, and composes its
  soft wall or binds its network into those. In the components= form the components are the caller's description,
  copied, and hold nothing derived, so a copy of them, or a second problem built from them, starts from the inputs as
  given. A model/domain/conditions problem's constructor builds its components from its `Model` and `Conditions`, and
  they hold no field for the Model's `coupling_cost`, `terminal_coupling`, `volatility` or `volatility_kind`: the
  components= form refuses them, and a copy, a replace or a pickle of them, and a second problem is built from the
  `Model`, domain and `Conditions` that problem was given. A Hamiltonian or Lagrangian that carries what a problem
  composed with its soft wall, as `hamiltonian_class` and `lagrangian_class` hand it out or as an operator built from
  one holds it, is refused as an input, by `Model` and by `MFGComponents`: give the description that problem was given,
  `problem.components.hamiltonian` or `problem.components.lagrangian`, whichever is not None, and its wall as
  `state_penalty=`. The model form takes no Lagrangian (#2429), so a problem given one is built again in the
  components= form.
- **A problem's own of an input**, a subclass's or one set on the problem before `MFGProblem.__init__` runs: of each
  name `route_inputs.INPUTS` lists, the names that give a solve what it computes (the Hamiltonian's methods and
  properties, a subclass's `running_cost`, the coupling costs, the initial density and terminal condition, the domain,
  the volatility, the choice of solver, and the hooks `CommonNoiseMFGSolver` calls on a plain MFGProblem). The refusal
  names the input that gives it; for `get_boundary_conditions`, the inputs that take boundary conditions where the
  problem's domain does not, the components' in the components= form and, in the model/domain/conditions form, the
  allowance below. A name resolves to the problem's own where it differs from what it resolves to on the nearest class
  of the problem's MRO that is an MFGProblem the library defines; a name no library class defines is the problem's own
  wherever the problem has it.
- **A retired name**: a subclass's own `hamiltonian`, `terminal_cost`, `g`, `rho0`, `initial_density`, `f`, `sigma`,
  `setup_components`, `Dx` or `get_hjb_residual_m_coupling_term`, or one set on the problem before `MFGProblem.__init__` runs, that is not None
  (`route_inputs.RETIRED_NAMES`), names the library defined on a problem or taught one to define, and which no
  route reads. The refusal names the input that gives it: the Hamiltonian, the terminal condition, the initial density,
  the volatility, the Hamiltonian's `potential=` or `coupling=` for a running cost (`conditional_hamiltonian=` with a
  noise process), the domain, and the constructor for the components. A method of another name is the user's own.
- *Not yet met (#2684): the boundary conditions of a domain that holds none.* In the model/domain/conditions form
  such a domain (an implicit domain, a point cloud, a mesh without them) has no input for its boundary conditions,
  so `problem.components.boundary_conditions` may be assigned after construction: a route that reads it is not
  refused it, while the network solvers, which #3018's census found do not read it, refuse it, and so do
  `with_model`, `with_domain`, `with_conditions` and `solve(Nt=)`, since their rebuild drops it. The allowance goes
  when #2684 and the "BC data in Conditions" plan give it an input.

An accessor, each other public name (`route_inputs.ACCESSORS`), gives no solve anything, and a subclass's override of
one is the user's own; assigned on a built problem it is refused as any public name is.

*Not yet met (#2429): `Model(lagrangian=...)` cannot yet be assembled; `coupling_cost` and
`terminal_coupling` bind only on a `TensorProductGrid` and through HJB-FEM P1 on a triangle, quad,
tetrahedron or hexahedron mesh or a generated `Mesh1D` (#1642, #3065); and `Model`
defaults the volatility to `0.1` where the legacy constructor gives `0.0`. There is no stationary (ergodic) problem: `ErgodicConditions`, which
declared one that no `MFGProblem` accepted, is removed (#2648).*

A **legacy constructor**, the components= form `MFGProblem(geometry=, components=, T=, Nt=, …)`, also exists
(#2184). `volatility=`, `volatility_kind=` and `diffusion=` as `MFGProblem` keywords exist only there.

---

## 12. Names

`potential` is $V$, `coupling` is $f$, `source_term_hjb` is $S$, `volatility` is $\Sigma$,
`diffusion` is $A$, `control_cost` is the control-cost object and `lambda_` the scalar weight of any
control cost.

**The terminal cost $g$ has two canonical names**, and the pair is § *Solver method surface*'s case
rule rather than a duplication: `u_terminal` is the attribute, `U_terminal` the solver-method
parameter.

**Case tracks the owner, not the mathematical status.** Attributes of `Conditions` and `MFGProblem`
are lowercase whatever they hold — `conditions.u_terminal` is a callable and `problem.u_terminal` is
an array of the grid's shape, both lowercase, because the construction evaluates the callable once and
keeps both. Uppercase belongs to the solver methods' array parameters. Reading the case as "callable
versus array" is wrong in exactly the place it looks right.

**`control_cost` names two things.** On a Hamiltonian it is the `ControlCostBase` object. On a
control-cost constructor it is a scalar spelling of `lambda_` that is deprecated in documentation;
passing both scalars raises, and passing the object together with `lambda_` on its constructor is the
ordinary idiom. *Not yet met (#2429): the constructor keyword emits no warning, and three public
functions still take `control_cost` as a scalar.*

`obstacles` (plural) are geometric regions; the retired `obstacle` was a penalty, now `state_penalty`
or a `constraint=ObstacleConstraint(...)`.

### Symbols or words

A name is a mathematical symbol or a descriptive word according to what it stands for.

- **A symbol for the horizon and the discretisation**: `T`, `Nt`, `Nt_points`, `dt` and `tSpace` on the problem,
  `Nx` and `Nx_points` on the grid; and `lambda_`, the control-cost weight. Inside an algorithm, a
  local name may be the symbol of the formula being implemented (`p`, `dx`); a solver-method array
  keeps § *Solver method surface*'s uppercase (`U`, `M`).
- **A word for configuration and for the model's terms**: `max_iterations`, `tolerance`, `relaxation`;
  `potential`, `coupling`, `volatility`, `diffusion`. (A scalar coefficient: § *Not settled here*.)

The volatility shows where the line falls: a formula writes it $\Sigma$, or $\sigma$ when it is a
scalar (§ *Volatility and diffusion*), and the public API names it `volatility` (#2375 ruling 6).
*Not yet met (#2429): `VariationalMFGComponents` takes it as `noise_intensity`,
`MFGProblem.get_diffusion_coefficient_field` as `override`, and internal helpers as `tensor_field`,
`sigma_tensor`, `Sigma` or `override`.*

### Removed

Before 1.0 a name the library no longer wants is deleted, not deprecated (AGENTS.md § *Removal before 1.0*). Passing
or reading one raises Python's own `TypeError`, `AttributeError` or `ImportError`. Assigning one to an object, as
`solver.damping_factor = 0.3`, succeeds and does nothing, as it does for any name Python does not know; `PicardConfig`
and `MFGGridConfig` raise `ValueError`, and the frozen dataclasses `HamiltonianValues` and `GraphBCConfig` raise
`FrozenInstanceError`, for any unknown name. The solves of `FixedPointIterator`, `FictitiousPlayIterator`, the Block
iterators and `NewtonMFGSolver` take no `**kwargs` (#2997), so `return_tuple=`, `Niter_max=`,
`max_picard_iterations=`, `l2errBoundPicard=`, `picard_tolerance=`, the damping keywords #2997 removed and `damping=`
raise Python's own `TypeError` there, as does any keyword their signatures do not name. A removed key in a free-form
dict is not Python's to refuse: `MFGProblem` refuses a key of the free-form `components.parameters` dict named after one
of the 14 inputs it no longer reads, and accepts any other key.

Names deprecated only in a docstring, and `WeakFormHJBSolver.solve_hjb_system`'s three pre-v0.12 names (§ *Solver
method surface*), are not removed yet.

| removed | use |
|---|---|
| `sigma` (the agents' volatility, on every public API), `problem.sigma` | `volatility` |
| `sigma_kind` | `volatility_kind` |
| `sigma_at_n` | `volatility_at_n` |
| `sigma_function` | `volatility_function` |
| per-solve `volatility_field`, `volatility_matrix`, `diffusion_field`, `tensor_diffusion_field` | `volatility=` with `volatility_kind=` — the per-solve keyword always carried the volatility |
| `problem.volatility_field`, `problem.diffusion_field` | `problem.volatility`, `problem.diffusion` |
| `obstacle=` | `state_penalty`, or `constraint=ObstacleConstraint(...)` |
| `MFGComponents(potential_func=)` | the Hamiltonian's `potential=`, e.g. `SeparableHamiltonian(potential=...)`. It was stored and no solver added it to $H$ (#2554) |
| `MFGProblem(gamma=)` | the Hamiltonian's `coupling=` (with `coupling_dm=`). It was stored and nothing read it (#2554) |
| `problem.f_potential`, `problem.gamma` | nothing: they held the two inputs above (#2554) |
| `damping_factor`, `damping_factor_M`, and a number as `damping=` | `damping=`, a `DampingPolicy` (#2997), on every route that takes it |
| `relaxation`, `relaxation_M`, `relaxation_schedule`, `relaxation_schedule_M` (FixedPointIterator); `relaxation`, `relaxation_M` (the Block iterators); `learning_rate_schedule`, `initial_learning_rate`, `min_learning_rate`, `damp_value_function` (FictitiousPlayIterator); `picard_damping` (NewtonMFGSolver); `relaxation` (MultiPopulationIterator) | that route's constructor `damping=`, a `DampingPolicy` (#2997) |
| `PicardConfig`'s `relaxation`, `relaxation_M`, `relaxation_schedule`, `relaxation_schedule_M` | `PicardConfig.damping`, a `DampingPolicy`, which `FixedPointIterator` and `FictitiousPlayIterator` read (#2997) |
| `adaptive_relaxation`, `adaptive_relaxation_decay`, `adaptive_relaxation_min`, `use_anderson`, `anderson_depth`, `anderson_beta` (FixedPointIterator); `PicardConfig`'s `adaptive_relaxation`, `anderson_memory`; `AndersonAccelerator` | nothing: Aitken relaxation, the default, adapts the damping to the solve (#3181) |
| `MFGComponents(u_final=)` | `u_terminal=` |
| `velocity_field=` on `FPFDMSolver.solve_fp_system` | `drift_field=` |
| `m_initial_condition=`, `m_initial=` | `M_initial=` |
| `drift_field=` on the semi-Lagrangian FP solver, `FPNetworkSolver` and the weak-form family | `potential_field=` |
| `ControlCostBase.control_cost` | `lambda_` |
| `TensorProductGrid.num_points` | `Nx_points`; the `num_points=` argument stays |
| `problem.spatial_discretization` | `problem.geometry.Nx` (intervals) or `problem.geometry.Nx_points` (points). It held one count or the other depending on the constructor (#1889); the `spatial_discretization=` argument stays and counts intervals |
| `OptimizationSense`, `sense`, `sense_sign` | nothing — § *The library minimises* |
| `AdjointConsistentProvider`, `NormalDriftProvider` | nothing |
| `BCValueProvider`, `BaseBCValueProvider`, `ConstantProvider`, `is_provider`, `resolve_provider`, `BCProviderState`; `BoundaryConditions.has_providers` and `with_resolved_providers`; `MFGProblem.using_resolved_bc`; the `state=` argument of `BCSegment.get_value`, `segment_value`, `boundary_value` and `segment_robin_coefficients` | nothing: a boundary value is a constant or a callable g(t, x) (#2424) |

The `removed` changelog fragment of the removal before 1.0 lists the names it deleted and what replaces them.

`sigma` remains correct as the parameter of another distribution or kernel: a stochastic process's
own volatility (`OrnsteinUhlenbeckProcess(sigma=...)` and its siblings), a Lévy jump width
(`GaussianJumps`), a Gaussian blur width. Some names still say `sigma` while carrying the diffusion or
covariance tensor (#2426).

---

## 13. Not settled here

Known to be unstated or open. A claim about these must not be read out of this file.

- Discounting: whether a discount factor multiplies the running cost, the value function, or enters
  the Hamiltonian as a zeroth-order term.
- The Lévy compensator convention for jump models.
- The optimal-transport ground cost and how it scales with the time horizon.
- Boundary data when $\Sigma = 0$, where the equation degenerates and the admissible number of
  boundary conditions drops.
- The sign and normalisation of the reported Nash gap.
- The remaining boundary-condition family (§ *Geometry*).
- Whether a scalar coefficient of the model or of a method takes its textbook symbol or a word. The
  library has both: `lambda_`, `HJBGFDMSolver(delta=)` and `HJBSemiLagrangianSolver(diffusion_theta=)`
  are symbols;
  `discount_rate` and `coupling_coefficient` are words.
