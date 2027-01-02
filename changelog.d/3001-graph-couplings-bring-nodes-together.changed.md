`LaplacianCoupling(A, kappa=)` is a diffusion across the graph: its sources are $-\kappa L u$ and $-\kappa L m$, where
they were $+\kappa L u$ and $+\kappa L m$ and moved mass from the lighter node to the denser. `AdjacencyCoupling`'s
default HJB source is $\alpha \sum_j A_{ij} (u_j - u_i)$, where it was the opposite (#3001). The signs are in
CONVENTIONS, *Sources that join nodes or regimes*. If you turned the sign yourself, with a negative `kappa` or `alpha`,
drop the minus.
