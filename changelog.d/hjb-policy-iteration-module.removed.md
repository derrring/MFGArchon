- **`mfgarchon.utils.numerical.hjb_policy_iteration` is removed whole** (#1919): `HJBPolicyProblem`,
  `policy_iteration_hjb`, `LQPolicyIterationHelper` and `create_lq_policy_problem`, with what `mfgarchon.utils.numerical`
  re-exported of them. The example `examples/basic/solvers/policy_iteration_lq_demo.py` goes with it.
  - The LQ helper's `evaluate_policy_1d` did not read the policy it was given: it called the solver's `solve_hjb_system`,
    which solves the whole HJB. The example built the problem and never used it.
  - `policy_iteration_hjb` took both steps from the caller, and `problem.solve()` could not reach it.
    `mfgarchon.utils.numerical.PolicyIterationSolver` runs the same loop, on an evaluation and an improvement
    that you pass as callables.
  - A solver slot that takes a caller's own evaluation and improvement is #1749's.
