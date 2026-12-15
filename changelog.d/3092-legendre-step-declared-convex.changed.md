- **A user Lagrangian's numerical Legendre step runs only on a Lagrangian declared convex in alpha** (Issue #3092;
  user ruling, 2026-12-11). The step is a local search, which can stop at a local optimum on a non-convex L.
  - **The two ways in.** A `LagrangianBase` subclass with no closed form declares `convex_in_alpha = True`, on the
    class or on an instance. A subclass that overrides `conjugate_argmax` with the closed form needs no declaration.
  - **Where an undeclared one is refused.** It is refused with a `TypeError` naming the class, the routine and both
    ways in: where the problem is built, and at its own `optimal_control`, `evaluate_hamiltonian` and `proximal`.
    `proximal`'s search needs the declaration even where `conjugate_argmax` is overridden.
  - **The declaration is its author's.** Only `True` or `False` is read; another value, `numpy.True_` among them, is
    refused by name. See `docs/user/CONVENTIONS.md`, "A Lagrangian's numerical Legendre step".
  - **`DualHamiltonian` takes a `LagrangianBase` and nothing else.** A function, a lambda or a `functools.partial` is
    refused with a `TypeError` naming its type.
  - **`DualHamiltonian` reads its Lagrangian's own step** (`evaluate_hamiltonian`, `conjugate_argmax`) in place of a
    search of its own, and its results change:
    - the search box is the Lagrangian's `control_bounds()`, where `DualHamiltonian` searched (-10, 10) whatever
      `control_bounds()` said;
    - in 1-D the search is a local bounded search, which finds the supremum under the declaration, where it was a
      grid of `n_search` points;
    - a maximiser on the edge of the fallback box, used when `control_bounds()` returns `None`, is refused, where
      `DualHamiltonian` returned the truncated value;
    - for a Lagrangian that is NaN on part of the box, where `DualHamiltonian` returned NaN, the search raises a
      `ConvergenceError` where it meets the NaN, or returns the maximiser over the finite part where it discards it.
  - **The step reads one point.** A `p` (for `proximal`, a `z`) of two or more dimensions is refused with a
    `ValueError`. A batch of shape (N, 1) was searched at its row 0 alone, with no error, and `evaluate_hamiltonian`
    returned one number for the batch, pairing that row's maximiser with every row.
  - **The semi-Lagrangian DPP reads the Lagrangian's box from its owner.** A box that is not `None` is read as given,
    where an empty one was replaced by (-10, 10).
  - **Every `SeparableLagrangian` subclass is refused at class creation,** and so is a `LagrangianBase` subclass
    that defines `legendre_transform`: a problem reads neither.
- **A problem described by a Lagrangian solves the Hamiltonian the library builds from it** (Issue #3092): the
  `SeparableHamiltonian` on a `SeparableLagrangian`'s control cost, potential and coupling, and `DualHamiltonian(L)`
  for any other `LagrangianBase`. `as_hamiltonian()` and `legendre_transform()` return that Hamiltonian, so
  `SeparableLagrangian.legendre_transform()` returns a `SeparableHamiltonian`, where it returned a `DualHamiltonian`.
- **`MFGProblem.lagrangian_class` is the Lagrangian one rule chooses, not the object given** (Issue #3092). For a
  separable game it is a `SeparableLagrangian` the library builds on the Hamiltonian's control cost, potential and
  coupling, where the cost is of a class the library ships, as before for a problem described by a Hamiltonian; a
  problem described by a `SeparableLagrangian` held the object given. For another `LagrangianBase` it is the one given,
  only where neither its class nor its instance overrides `conjugate_argmax` or `evaluate_hamiltonian`; otherwise
  `None`.
- **A `SeparableHamiltonian`, `QuadraticMFGHamiltonian`, `SeparableLagrangian` or `DualHamiltonian` refuses every
  attribute write once constructed,** on an instance of that class exactly, with a `TypeError` naming the attribute
  (Issue #3092). Build a new description, and a new problem from it.
- **An instance attribute that shadows its class makes a Hamiltonian or a control cost not as shipped** (Issue
  #3092), where a list of family methods decided it: an instance `_value` or `is_smooth`, which the list did not name,
  passed. The readers that require "as the library ships it" refuse such an instance where they check it. HJB-SL
  checks once, when it is built, so an attribute assigned after that is not refused; that is stage 1b of #3092.
- **The default `LagrangianBase.evaluate_hamiltonian` refuses a `p` of two or more dimensions** with a `ValueError`,
  before it reads `conjugate_argmax` (Issue #3092). It summed a batch into one number where `conjugate_argmax` is a
  closed form that reads a batch.
- **The semi-Lagrangian DPP reads a `SeparableLagrangian`'s box from its control cost's `effective_domain()`** in
  both dimensions (Issue #3092), with the fallback box where it is `None`. For a cost as the library ships it, that
  is the set its Hamiltonian reads. An `effective_domain` assigned on the cost's instance after HJB-SL is built is
  read there and not by the Hamiltonian; that is stage 1b of #3092.
