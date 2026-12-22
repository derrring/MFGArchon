- **`TensorProductGrid` computes its nodes and spacing in float64 whatever numeric type its bounds come in (#2836).** It
  computed the spacing in the bounds' own type, and from float32 bounds the nodes too.
  - Integer bounds no longer wrap: `(np.int8(-100), np.int8(100))` with 11 nodes declared a spacing of -5.6 for nodes 20
    apart, and `problem.solve()` gave a wrong answer with no error.
  - A grid with float32 bounds moves its nodes by float32's rounding, and results on it move with them.
  - `grid.bounds` holds Python floats.
