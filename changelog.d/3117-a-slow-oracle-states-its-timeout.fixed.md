- **The nightly suite allows 1800 s, in place of 900 s, to the two tests a slow runner can push past 900 s** (#3117):
  the joint-SOCP GFDM convergence test and the 2-D FDM inner-stop integration test. The WENO HJB oracle's 2-D cells had it
  too, until #3174 brought each pair of levels under 10 s.
  Each runs at most 477 s on a normal night. On 2026-12-20 the unit shard's runner ran its tests a median 2.09 times
  slower, and two WENO cells were killed at 900 s. Every other test keeps 900 s. Cutting the unit oracles' cost is
  #3106.
