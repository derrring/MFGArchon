- **`HJBGFDMSolver` refuses `taylor_order` below 2** (#3057). A first-order fit has no second derivative, so the solver
  dropped the diffusion and returned the value function of another problem, with `converged=True`. **Such an answer is to be
  recomputed.** Order 1 is refused at zero volatility too, where it was consistent and less accurate than order 2.
