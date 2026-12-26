- **Capability matrix** (`scripts/capability_matrix.py`, Refs #1706) — a bidirectional
  ratchet over what the solve surface can actually do, checked against oracles outside
  the code under test. Its cells: mass conservation for `FDM_UPWIND`, `SL_LINEAR`,
  `FDM_CENTERED` and `FVM_MUSCL`; FVM-vs-FDM agreement on one 1-D LQ problem; and
  two-regime `RegimeSwitchingIterator` non-negativity. Baseline in
  `scripts/capability_baseline.json`. Wired into `scripts/local_ci.sh` (~41 s, not in
  `--fast`) and into `nightly.yml` as a standalone job that also runs `--self-test`.
