- **The nightly suite allows 1800 s, in place of 900 s, to the three tests a slow runner can push past 900 s** (#3117):
  the WENO HJB oracle's six 2-D cells, the joint-SOCP GFDM convergence test and the 2-D FDM inner-stop integration test.
  Each runs at most 477 s on a normal night. On 2026-12-20 the unit shard's runner ran its tests a median 2.09 times
  slower, and two WENO cells were killed at 900 s. Every other test keeps 900 s. Cutting the unit oracles' cost is
  #3106.
