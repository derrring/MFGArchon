- **One damping policy, set per field, on every coupling route** (#2997, stages 1a and 1b). `DampingPolicy` (`mfgarchon.config`) holds a
  `FieldDamping` for U and one for M, each with its theta, schedule (`none`, `constant`, `harmonic`, `sqrt`,
  `polynomial`, `exponential` or a callable), floor and first-sweep rule, or states Aitken relaxation (#3181).
  `FixedPointIterator`, the Block iterators, `FictitiousPlayIterator`, `NewtonMFGSolver`,
  `GraphMFGSolver`, `RegimeSwitchingIterator` and `MultiPopulationIterator` take it as `damping=`; the last three apply
  it to each component, node, regime or population. `PicardConfig.damping` holds one for a solve run from a config, on `FixedPointIterator` and
  `FictitiousPlayIterator`, whose solves take one: set, it decides; left None, the default, the route keeps its own;
  given both there and to the constructor, the solve refuses. The other routes take no config, so their damping is the
  constructor's alone. A policy whose schedules
  are named is written and read as a mapping, by `model_dump` and by a TOML table; one with a callable schedule has no
  such form, and `model_dump_json` raises.
  Presets: `DampingPolicy.constant(theta, theta_M=None)`, `DampingPolicy.aitken(start)` and
  `DampingPolicy.fictitious_play(alpha0, schedule, floor=, damp_value_function=)`.
