- **`HJBGFDMSolver` refuses `taylor_order` below 2** (#3057). A first-order fit has no second derivative, so without a
  `stencil=` the solver dropped the diffusion and returned the value function of another problem, with `converged=True`.
  **Such an answer is to be recomputed.** Order 1 is refused in two cases where it was consistent too: at zero volatility,
  and with a `stencil=` that `inner_solver="howard"` reads. In both, order 2 is at least as accurate.
