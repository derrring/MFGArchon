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
  - **A `SeparableLagrangian` subclass that overrides one of its methods is refused at class creation.** The methods
    are `__call__`, `optimal_control`, `evaluate_hamiltonian`, `proximal` and `conjugate_argmax`. The problem's H,
    built by `as_hamiltonian()` from the control cost, reads none of the overridden methods. `as_hamiltonian` stays
    overridable.
