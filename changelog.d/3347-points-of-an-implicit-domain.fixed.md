- **A problem on an implicit domain takes the same memory in every unit of length** (#3347). The domain's points were counted
  as its volume over $0.1^d$, so building a problem on a square of side 1000 asked for 100 million of them. Their number now
  depends on the dimension alone: 100 in 1-D and 2-D, 1,000 in 3-D, 10,000 above. Assign `domain.num_spatial_points` before the
  problem is built for another number. A domain larger than about 1 in each direction had more points before, and
  `FPParticleSolver`, whose density grid has that many nodes, a finer grid.
- `sample_uniform` on a domain other than a box no longer draws up to 100 times the points it is asked for, and accepts 0.
