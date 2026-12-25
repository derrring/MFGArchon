- **`ParticleReflector`** of `mfgarchon.geometry.boundary` and `Hyperrectangle.get_boundary_normals`, which nothing in
  the library called (#2911). With `reflection_type="elastic"` the first left a particle that had passed a wall where it
  was. Use `MeshfreeApplicator.apply_particle_bc`, and `get_boundary_normal`.
