- **Two generic policy-iteration loops are removed** (#1919, #3067). Nothing in the library called either, and
  `problem.solve()` could not reach them. A solver slot that takes a caller's own evaluation and improvement is #1749's.
  - **`mfgarchon.utils.numerical.hjb_policy_iteration`, whole:** `HJBPolicyProblem`, `policy_iteration_hjb`,
    `LQPolicyIterationHelper` and `create_lq_policy_problem`, with what `mfgarchon.utils.numerical` re-exported of them.
    The LQ helper's `evaluate_policy_1d` did not read the policy it was given: it called the solver's
    `solve_hjb_system`, which solves the whole HJB. The example `examples/basic/solvers/policy_iteration_lq_demo.py`
    built the problem and never used it, and goes too.
  - **`mfgarchon.utils.numerical.PolicyIterationSolver`.** Its `solve` took two callables and returned three values, so
    it did not fit where `NewtonSolver` and `FixedPointSolver` do.
