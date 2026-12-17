- **Every object a built problem holds refuses writes** (Issue #3092, stage 1b). As `MFGProblem.__init__` returns, and
  as a pickled problem is loaded, the build walks what the problem holds: its components, the Hamiltonian and
  Lagrangian its routes read and what they hold, its geometry with its boundary conditions, and a user's subclass of
  any of these. Each such object then refuses every attribute write and delete, private names and `__dict__`
  included, with a `TypeError` naming its class and the attribute; the problem and its components refuse an
  assignment with the `NotImplementedError` they raised before. Except the components, which are the problem's own,
  and the arrays, these are the caller's own objects, not copies: to change anything, build a new object and a new
  problem from it. A copy of a held object accepts writes until a problem holds it. See `docs/user/CONVENTIONS.md`,
  "After the build, every object a problem holds refuses writes".
  - **The geometry and its boundary conditions are held** (user ruling, 2026-12-17). `set_boundary_conditions`, an
    assignment to `boundary_conditions`, `mark_region`, a graph geometry's node conditions, and on a network
    geometry an assignment to `network_data` and `create_network()`, are refused on a geometry a built problem holds.
    The components' `boundary_conditions`, read on a geometry that declares none, stays (#3018).
  - **Arrays are copied read-only.** After the build, `model.volatility` is the problem's read-only copy, not the
    array passed. `problem.m_initial *= 2` raises numpy's `ValueError: output array is read-only` and changes
    nothing, where it doubled the problem's array in place and then raised the assignment's `NotImplementedError`.
  - **Containers change type.** `solver_recommendations` and the components' `parameters` are read-only mappings
    (`mappingproxy`); `solver_compatible`, `spatial_bounds`, `spatial_shape` and a summed coupling cost's `costs` are
    tuples.
  - **A held sparse matrix is stored canonically:** duplicates summed and indices sorted, so its `nnz` and the order
    of its `data` and `indices` can differ from the matrix passed. Its values are the same.
  - **A built problem refuses an assignment to a private name, or to `__dict__`,** with the `NotImplementedError`
    of any other name; both were accepted, except a private name its constructor writes. **A delete on a built
    problem, or on its components, raises the `TypeError`,** where it was accepted.
  - **A library mixin's method that writes on a built problem is refused,** `enable_logging()` and `enable_timing()`
    included, where it was accepted.
