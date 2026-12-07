- **`scripts/update_ruff_version.py` no longer rewrites a `ruff==` line that had moved out of the
  file it targeted** (Issue #2123). #2123's defect, an unanchored `sed` that set every hook's pin in
  `.pre-commit-config.yaml` to the ruff version, was in the monthly workflow, which is deleted in
  this release. The pin's one live owner is `.pre-commit-config.yaml`, which `ci.yml` and
  `local_ci.sh` read at runtime. (`uv.lock` also materialises a ruff version, already three minors
  adrift, but nothing runs `uv sync`.)

  `update_ruff_version.py` gains a test — it had none — and `update_files` now verifies its own
  postcondition, so a bump that matches nothing raises instead of reporting success.
