- **The nightly suite no longer fails when a slow runner pushes a long oracle past 900 s** (#3117). Three tests take
  1800 s in place of the suite's 900 s: the WENO HJB oracle's six 2-D cells, the joint-SOCP GFDM convergence test and
  the 2-D FDM inner-stop integration test. Each runs at most 477 s on a normal night; on the night of 2026-12-20 the
  runner ran the suite's tests a median 2.07 times slower, and two WENO cells were killed at 900 s. Cutting the unit
  oracles' cost is #3106.
