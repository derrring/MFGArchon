- **Every file under `examples/` runs, and asserts that its solves converged** (#3024). `python scripts/check_doc_pages.py
  --examples` runs them all, in the nightly run and in the release gate. `examples/README.md` is the one index. Five
  notebooks and ten scripts stay, repaired and in the model/domain/conditions form.
  - The tutorials are notebooks only. `04_particle_methods` is now `04_solver_configuration`, and `05_config_system` is
    `05_problem_variations`, after what they show.
