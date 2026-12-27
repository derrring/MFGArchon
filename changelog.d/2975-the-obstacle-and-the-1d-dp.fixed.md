- **`HJBFDMSolver` names a non-finite obstacle and, wherever it reads it, a non-finite `dp`** (#2975). Both raise
  `NonFiniteReadError` at the read.
  - **A constraint's obstacle that is NaN at a node** gave a NaN `U` in 1-D with no error, and on two or more
    dimensions "HJBFDMSolver did not converge" at the next step, or a NaN `U` where there was none. An obstacle that
    binds nowhere, -inf below or inf above, is taken as before.
  - **A constraint's `project` is handed a copy.** One that writes into the array it is given moved the caller's
    `U_terminal` into the set, so a terminal condition outside the set was not refused (#2036). Now it is.
  - **The Hamiltonian's `dp`** was named on two or more dimensions only. In 1-D the step said that it "could not be
    computed", with a residual of `inf` where the residual was finite; under `on_inner_failure='record'` it kept the
    iterate, and now it raises, as on two or more dimensions. A coupled solve's sweeps run under `'record'`, so a 1-D
    `problem.solve()` whose `dp` is NaN at a finite `p` now raises, also where only an early sweep met that `p` and the
    solve went on to converge. `BlockIterator(adjoint_mode="jacobian_transpose")`, which reads `dp` at the accepted
    `U`, returned a NaN density with no error in every dimension.
  - **The 1-D step tests its stop before it builds its matrix,** as the step above 1-D does. A start that is already a
    solution no longer reads `dp` or calls `jacobian=`. The answers are unchanged, with fewer matrices built.
