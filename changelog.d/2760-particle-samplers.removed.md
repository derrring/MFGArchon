- `sample_from_density_gpu` and `sample_from_density_numpy` of `mfgarchon.utils.particle_utils` (#2760). They drew a node on a
  wall as often as an inner one, whose cell is twice as long. `sample_from_density` of
  `mfgarchon.utils.numerical.particle.sampling` draws by each node's cell.
