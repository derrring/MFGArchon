- **Anderson acceleration and the adaptive damping (#3181).** Aitken relaxation, `DampingPolicy.aitken()`, is what adapts the
  damping to the solve now.
  - `AndersonAccelerator`, its module `mfgarchon.alg.numerical.coupling.anderson_acceleration`, `AndersonOptions` and
    `DampingPolicy.anderson`.
  - `FieldDamping.adaptive` and `FieldDamping.adaptive_decay`.
  - `FixedPointIterator`'s result metadata `anderson_used` and `adaptive_damping`.
  - The example `examples/basic/solvers/acceleration_comparison.py`.
