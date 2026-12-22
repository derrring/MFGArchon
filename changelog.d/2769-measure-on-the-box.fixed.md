- **The problem's measure covers the whole domain on a grid whose nodes stop short of its bounds (#2769, #2850, #3134).** A
  density's reported mass, `problem.initial_mass`, and the integrals of a coupling cost change on these domains, for
  $m = 1$ on $[0, 1]$ with $n$ nodes:
  - a `TensorProductGrid` with custom nodes that are cell-centred, stop short of one wall, or leave out the end node of a
    periodic axis: 1, before $1 - 1/n$. The strips beyond the end nodes were left out;
  - a `CartesianGrid` of your own with no `measure_weights()`, with its nodes on the walls: 1, before $n/(n-1)$. The end
    nodes counted a full cell each. On uneven nodes each node counted one spacing whatever its own cell was. With
    one end short of a wall the mass stays 1, and other integrals change by $O(h^2)$;
  - a `Mesh1D`, and a 1-D `Hyperrectangle`, `Hypersphere` or `PointCloudGeometry`: the length of the bounds, before
    $n/(n-1)$ times that. A density you scaled to make the old mass 1 now has another.
- **The measure is named `grid` on a `Mesh1D` and on a `CartesianGrid` of your own (#2850)**, before `uniform-cell`.
  `problem.initial_mass_measure` gives the name.
- **A grid whose nodes lie outside its bounds, by more than a rounding, is refused where it is measured
  (#2769):** when a problem is built on it, and by its `integrate` and `measure_weights`. It was measured over more than its domain.
- **A `CartesianGrid` of your own with neither `measure_weights()` nor nodes in the C order of its axes is refused when a
  problem is built on it (#3134).** So is one whose `get_bounds()` is `None`, or with an axis of one node. Each was
  measured on `get_grid_spacing()` alone.
- **A `measure_weights()` of your own that does not sum to the volume of `get_bounds()` cannot carry a coupling cost**
  (#2769). On cell-centred nodes, trapezoid weights sum to less and were accepted.
- A grid with its nodes on its bounds and its own weights, which every default `TensorProductGrid` is, is unchanged.
