"""Pinning tests for the discrimination ratchet (scripts/test_discrimination.py).

The sweep costs one full-suite run per mutation plus a baseline, which makes it a weekly job rather
than a gate. The duration is deliberately not stated here: `scripts/discrimination_killmatrix.json`
records `baseline_seconds` and a per-mutation `seconds`, and AGENTS.md carries the one-liner that
adds them up. (~~26 minutes, seven runs~~: both were wrong. 26 was 2.6x low against the file it
shipped beside, and `MUTATIONS` has held far more than six entries for as long as the matrix has
recorded them; the count is `len(td.MUTATIONS)`, owned by
`test_the_mutation_list_matches_the_parametrisation`.) These tests pin the parts that decide what
the sweep MEANS, which is where it can silently stop working:

- the three-way verdict, which separates "no test covers this convention" (a finding)
  from "the mutation never ran" (a harness fault). An earlier design had only two
  outcomes and reported four mutations killing 113, 17, 5 and 5 tests as INEFFECTIVE
  because their control test-path had been guessed wrong -- while the one genuinely
  uncovered convention looked identical to them.
- the ratchet, which fails on a loss -- a count that drops, a killer that departs -- and lists a
  gain without failing (user ruling, 2026-10-15; the monthly re-baseline records gains).
- the mutation anchors, which are literal source text and rot when the source moves.
"""

import ast
import importlib.util
import inspect
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "test_discrimination.py"
_BASELINE = _SCRIPT.parent / "discrimination_baseline.json"


@pytest.fixture(scope="module")
def td():
    spec = importlib.util.spec_from_file_location("test_discrimination", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["test_discrimination"] = module
    spec.loader.exec_module(module)
    return module


def _base(**counts):
    return {"mutations": {n: {"owner": "x", "status": "ok", "kill_count": c} for n, c in counts.items()}}


def _now(**counts):
    return {n: {"owner": "x", "status": "ok", "kill_count": c, "killed": []} for n, c in counts.items()}


# ---------------------------------------------------------------------------
# The ratchet
# ---------------------------------------------------------------------------


def test_identical_counts_report_no_problem(td):
    assert td.compare_to_baseline(_now(a=10), _base(a=10)) == ([], [])


def test_a_dropped_kill_count_is_caught(td):
    """Discrimination lost: a convention 10 tests noticed is now noticed by 9."""
    problems, gains = td.compare_to_baseline(_now(a=9), _base(a=10))
    assert len(problems) == 1
    assert gains == []
    assert "DISCRIMINATION LOST" in problems[0]


def test_a_raised_kill_count_is_listed_as_a_gain_not_a_regression(td):
    """Listed, so the log still says what got better; not failed, under the ruling of 2026-10-15."""
    problems, gains = td.compare_to_baseline(_now(a=11), _base(a=10))
    assert problems == []
    assert len(gains) == 1
    assert "IMPROVED" in gains[0]


def test_a_mutation_going_ineffective_is_caught_before_its_count(td):
    """An unapplied mutation reports zero kills, which would read as total loss.

    It is a harness fault, not a coverage collapse, and must be named as one --
    otherwise the fix attempted would be to the tests rather than to the mutation.
    """
    now = _now(a=0)
    now["a"]["status"] = "INEFFECTIVE"
    problems, _ = td.compare_to_baseline(now, _base(a=10))
    assert len(problems) == 1
    assert "INEFFECTIVE" in problems[0]
    assert "DISCRIMINATION LOST" not in problems[0]


def test_a_deleted_mutation_is_caught(td):
    """Deleting a mutation must not be a way to make a red ratchet go green."""
    problems, _ = td.compare_to_baseline({}, _base(a=10))
    assert len(problems) == 1
    assert "DISAPPEARED" in problems[0]


def test_a_new_mutation_is_listed_as_a_gain(td):
    """With a matrix, the path `main()` takes: a new mutation is in neither the baseline nor the matrix, and
    must not read as a baseline mutation whose killer set the matrix lacks (#2692 review 1)."""
    matrix = {"mutations": {"a": {"status": "ok", "killed": []}}}
    problems, gains = td.compare_to_baseline(_now(a=10, b=3), _base(a=10), matrix)
    assert problems == []
    assert len(gains) == 1
    assert "NEW mutation" in gains[0]


def test_an_uncovered_convention_holding_at_zero_is_not_a_regression(td):
    """UNCOVERED is a finding, but a stable one must not fail every run."""
    now = _now(a=0)
    now["a"]["status"] = "UNCOVERED"
    base = _base(a=0)
    base["mutations"]["a"]["status"] = "UNCOVERED"
    assert td.compare_to_baseline(now, base) == ([], [])


# ---------------------------------------------------------------------------
# The baseline that ships
# ---------------------------------------------------------------------------


def test_shipped_baseline_covers_every_declared_mutation(td):
    baseline = json.loads(_BASELINE.read_text())["mutations"]
    assert set(baseline) == {m.name for m in td.MUTATIONS}, (
        "scripts/discrimination_baseline.json is out of sync with MUTATIONS; regenerate with --write-baseline"
    )


def test_every_killer_node_id_still_resolves(td):
    """The killmatrix is a list of node IDs, and a node ID has an expiry date.

    ADMISSION (AGENTS.md): class 4, guards an instrument. `discrimination_killmatrix.json` is the
    only measurement-produced keep-list this repository has, and #2227 adjudicated a 243-file
    deletion against it. Nothing checked that its entries still name tests that exist -- so three
    had been stale since #2181/#2185 touched `test_fp_particle_solver.py`, and the deletion's
    acceptance had to be re-derived by hand instead of read off a gate. TWO of the three are a class
    rename -- file survives, `def` survives, the CLASS moved. The third is not: its class survives and
    the METHOD was deleted with `KDENormalization.INITIAL_ONLY`. An earlier version of this docstring
    called all three a rename. Either way a file-level check reports clean; only the node ID sees it
    (#2176).

    ~~Reported, not gated at zero: staleness accumulates legitimately between re-records, and
    failing the suite for it would push someone to re-record rather than to look.~~
    **[SUPERSEDED 2026-09-11, #2285]** Gated at zero, because the alternative was never built; since #3092,
    gated at equality with the IDs a deletion has orphaned, listed below with their PR.
    Measured: with a tolerance of 3, planting 1, 2 or 3 unresolvable killer IDs leaves this test
    GREEN and emits nothing -- the assertion message is the only channel and it is switched off
    below the bound. Nothing else reports stale killer node IDs either: no print or warn path in
    this file, and `report_discrimination.py`'s staleness line is about suite SIZE, a different
    quantity (control: the same grep finds `killed_by` in 6 files). So a non-zero tolerance did not
    trade a red for a report; it traded a red for silence, which is the INVISIBLE accumulation the
    paragraph above says must not happen.

    The cost argument was wrong too. A red does not force a 67-minute re-record: the message below
    says "this bound needs moving WITH a note saying why", which is a one-line bump. Re-recording is
    one of two options it offers, not the price of the red.

    MUTATION-VERIFIED in process: pretending the largest killer file is deleted takes the stale count
    3 -> 64, well past the bound. The first mutant tried moved it 3 -> 3 and looked like a dead
    guard -- the file chosen was created after the killmatrix was recorded and is not a killer at
    all, so mutant and control were the same case. A file that is not in the matrix SHOULD NOT move
    this count, and that is the control, not the mutant.
    """
    matrix = json.loads((_BASELINE.parent / "discrimination_killmatrix.json").read_text())["killed_by"]
    repo_root = _BASELINE.parent.parent
    tests_root = repo_root / "tests"

    #: REAL COLLECTION, not a text search for `def`. The old form stripped the parametrisation
    #: (`p.split("[")[0]`) and grepped the file for the function, so a node ID naming a CASE that can
    #: no longer be collected still "resolved" as long as its function survived. 444 of the 775 killer
    #: IDs were parametrised at `f25d3c6c` -- 57.3% -- so that was the size of the blind spot, and
    #: #2343's removal of `FPSLAdjointSolver` put two IDs into it while the test stayed green (#2358).
    #: Anchored to that commit on purpose: the figure is a property of one recorded matrix, and this
    #: very change makes it 442.
    #:
    #: Static parsing cannot substitute. `_surface_params()` builds ids as f"{name}-{bc_type.name}"
    #: from a LIVE class-introspection walk over `_SUPPORTED_BC_TYPES`, so `FPSLAdjointSolver-NEUMANN`
    #: is only producible by collection -- an AST fix misses exactly the case this exists for.
    #:
    #: `-q -q`, not `-q`: pytest.ini's addopts carries `--verbose`, so a single `-q` nets to
    #: verbosity 0 and prints the INDENTED TREE instead of flat node IDs. That yields zero parsed
    #: lines, which without the guards below would read as every ID dead.
    files = sorted({nid.split("::")[0] for nid in matrix})
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--collect-only", "-q", "-q", "-rs", *files],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=600,
    )
    collected = {line.strip() for line in proc.stdout.splitlines() if line.startswith("tests/") and "::" in line}

    #: A SKIPPED file is "not measured"; a file that merely collected nothing is DEAD. Those are
    #: different sets, and the difference is a regression the first version of this shipped: keying the
    #: carve-out on "collected zero" silenced every killer ID in any file one edit could empty.
    #: Measured -- renaming the only test in `test_particle_multi_exit.py` (1 test, 1 killer) left this
    #: GREEN, while the `def`-grep this replaced went RED and named it. At `c79c8c29`, where that
    #: predicate shipped, 31 killer IDs SAT in files a single ordinary edit could zero and 424 of 773
    #: could be hidden adversarially under the count floor -- properties of the superseded predicate,
    #: measured against that matrix, not of the check below.
    #:
    #: So the carve-out reads the SKIP REPORT (`-rs`), not the count. Four matrix files carry a
    #: module-level `pytest.importorskip` at column 0 -- skfem, igraph and cvxpy, covering 8 killer IDs.
    #: Those extras are installed here so all 8 collect; on a box without them pytest names the file in
    #: a `SKIPPED [1] path:line: ...` line and it is excused. A file that collects nothing and is NOT
    #: named there has simply lost its tests, and is reported.
    #: `-rs` does not disturb the parse: SKIPPED lines do not start with `tests/`, so `collected` is
    #: byte-identical with and without it (measured, set equality over 2657 IDs).
    skipped_files = {
        line.split()[2].split("::")[0].rsplit(":", 2)[0]
        for line in proc.stdout.splitlines()
        if line.startswith("SKIPPED [") and len(line.split()) > 2
    }
    stale = [
        (nid, "case not collected")
        for nid in matrix
        if nid.split("::")[0] not in skipped_files and nid not in collected
    ]

    #: CONTROL, and only the first of these two is one. Collapse the matrix to 5 entries and the
    #: bound `<= 3` PASSES while `len(matrix) > 100` fires -- that assertion is the whole thing
    #: standing between a collapsed keep-list and a silent green. ~~The `is_dir` line below has NO
    #: detection power ... a wrong root fails the whole pass and `returncode` fires first.~~
    #: [CORRECTED 2026-09-19, #2358] Inverted, and measured: point the root at `docs/` and `is_dir`
    #: fires FIRST, in 0.5 s, because it is asserted before the returncode line. The line called
    #: powerless is the one that reports. (~~all 614 read "file gone"~~ -- that was the entry count when
    #: this was written and it tracked the tip; the argument never depended on the figure, so it no
    #: longer states one. #2358.)
    assert len(matrix) > 100, f"killmatrix collapsed to {len(matrix)} entries; the check is inert"
    assert tests_root.is_dir(), "tests/ not found from the baseline's location; the walk is wrong"
    #: Both of these are load-bearing and neither existed before. A collection that fails, or that
    #: silently produces nothing, leaves `stale` empty and the check reads GREEN -- the same shape as
    #: the collapsed-matrix control above, one layer down.
    #: stderr, not only stdout: a deleted matrix file exits 4 with `ERROR: file or directory not
    #: found` on STDERR, and a stdout-only message reported it by accident, through pytest's repr of
    #: the whole CompletedProcess.
    assert proc.returncode == 0, (
        f"collection failed ({proc.returncode}), so nothing was measured:\n{proc.stderr[-1000:]}\n{proc.stdout[-1000:]}"
    )
    assert len(collected) > 2000, (
        f"collection yielded only {len(collected)} node IDs; the parse is wrong, not the matrix. "
        f"Check whether addopts changed the output format (see the `-q -q` note above)"
    )

    #: Every killer node ID a deletion has orphaned since the matrix was recorded, each with the PR that
    #: orphaned it. Equality, not a bound: an ID that goes stale unlisted fails, and so does a listed ID
    #: that resolves again, so the set holds no dead line. A count would pass whenever the same number of
    #: other IDs went stale: a bound of 3 once denoted three specific entries, and once they went it
    #: denoted nothing (#2285). The re-record that AGENTS.md § *Admission* schedules after the suite
    #: sweep's last PR empties this set (the approving session's ruling, 2026-12-12, #3092).
    known_stale = {
        "tests/unit/test_alg/test_hjb_fdm_upwind_hypothesis_2311.py::test_a_hamiltonian_inside_it_is_accepted[coupling_singular_at_vacuum-<lambda>-1]": "#3092",
        "tests/unit/test_alg/test_hjb_fdm_upwind_hypothesis_2311.py::test_a_hamiltonian_inside_it_is_accepted[coupling_singular_at_vacuum-<lambda>-2]": "#3092",
        "tests/unit/test_alg/test_hjb_fdm_upwind_hypothesis_2311.py::test_a_hamiltonian_inside_it_is_accepted[separable_quadratic-_quadratic-1]": "#3092",
        "tests/unit/test_alg/test_hjb_fdm_upwind_hypothesis_2311.py::test_a_hamiltonian_inside_it_is_accepted[separable_quadratic-_quadratic-2]": "#3092",
        "tests/unit/test_core/test_lagrangian_base_alpha_sign_1642.py::TestOptimalControlSign::test_base_agrees_with_analytic_separable_override[p0]": "#3092",
        "tests/unit/test_core/test_lagrangian_base_alpha_sign_1642.py::TestOptimalControlSign::test_base_agrees_with_analytic_separable_override[p1]": "#3092",
        "tests/unit/test_core/test_lagrangian_base_alpha_sign_1642.py::TestOptimalControlSign::test_base_agrees_with_analytic_separable_override[p2]": "#3092",
    }
    stale_ids = {nid for nid, _ in stale}
    assert stale_ids == set(known_stale), (
        f"stale killer node IDs not listed: {sorted(stale_ids - set(known_stale))[:8]}; listed IDs that resolve "
        f"again: {sorted(set(known_stale) - stale_ids)[:8]}. A deletion that takes a killer -- check it before "
        f"merging -- lists its IDs here with its PR; a listed ID that resolves again is removed."
    )


def test_shipped_baseline_records_the_scope_it_was_measured_at(td):
    """A count whose scope is unrecorded is not comparable to anything.

    A baseline written under `--paths tests/unit` would otherwise be indistinguishable
    from one written over the whole tree, and a later run would read the difference as
    discrimination lost.
    """
    at = json.loads(_BASELINE.read_text()).get("_measured_at")
    assert isinstance(at, dict), "provenance must be structured, not a bare sha"
    for key in ("commit", "swept_on", "paths", "markers", "collected", "excluded", "reproduce"):
        assert at.get(key), f"_measured_at is missing {key!r}"
    assert at["markers"] == td.MARKERS, "baseline marker set has drifted from the script's"
    assert at["excluded"] == td.SELF_TESTS


def test_each_artifact_reproduce_names_its_own_history(td):
    """`reproduce` tells the reader which file's history recovers the shipped tree. It must name
    the file it is IN.

    The kill matrix shipped an instruction to follow `discrimination_baseline.json`, because the
    string was duplicated at the two writer sites and only the baseline's copy was ever read. That
    is worse than the dangling sha beside it: a dangling sha fails loudly, while this SUCCEEDS and
    hands back the wrong commit. The two histories genuinely differ -- `b67d86cd` (#1903) touched
    the kill matrix and not the baseline.

    Asserted against `_provenance`, so the shipped strings and the writer cannot drift apart
    either; both artifacts are hand-editable and have been hand-edited (#2347).
    """
    for path in (_BASELINE, _SCRIPT.parent / "discrimination_killmatrix.json"):
        rel = f"scripts/{path.name}"
        shipped = json.loads(path.read_text())["_measured_at"]["reproduce"]
        assert shipped == td._provenance(rel)["reproduce"], (
            f"{rel}: the shipped `reproduce` differs from what the writer would emit for it. "
            f"Re-derive it with `_provenance({rel!r})` rather than editing the prose by hand"
        )
        named = {token.strip("`,.") for token in shipped.split() if token.strip("`,.").endswith(".json")}
        assert named == {rel}, f"{rel}: `reproduce` sends the reader to {sorted(named)}, not to itself"


def test_the_sweep_passes_its_self_exclusion_to_pytest(td, monkeypatch):
    """M1: the constant alone was pinned, the WIRING was not.

    Deleting the `--ignore` argument left all 19 pins green while the +1 contamination
    returned -- including the +1 that turns the one UNCOVERED convention into an
    apparently-covered one. This asserts the argument actually reaches pytest.
    """
    seen = {}

    class _Proc:
        stdout = "1 passed"
        returncode = 0

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        return _Proc()

    monkeypatch.setattr(td.subprocess, "run", fake_run)
    td._pytest(["tests"])
    assert f"--ignore={td.SELF_TESTS}" in seen["cmd"], (
        f"the sweep did not exclude its own tests; argv was {seen['cmd']}"
    )


_RED_BASELINE = """\
............F...........                                                 [100%]
=================================== FAILURES ===================================
____________ TestBackendCreationEdgeCases.test_auto_selection_logging ____________
>       assert len(captured.out) > 0
E       assert 0 > 0
=========================== short test summary info ============================
FAILED tests/unit/test_backends/test_backend_factory.py::TestBackendCreationEdgeCases::test_auto_selection_logging
1 failed, 23 passed
"""


def test_the_refusal_reports_why_the_baseline_was_red(td, monkeypatch):
    """Wiring, not the helper: `_failure_excerpt` can be correct while nothing calls it.

    Same shape as M1 above. A refusal naming the node id but not the assertion costs a
    full CI round-trip, and buys nothing when the red does not reproduce locally.
    """

    class _Proc:
        stdout = _RED_BASELINE
        returncode = 1

    # The two startup guards shell out to git, and this test replaces subprocess
    # wholesale; they have their own pins above and are not what is under test here.
    monkeypatch.setattr(td, "_assert_clean_tree", lambda: None)
    monkeypatch.setattr(td, "_assert_import_is_the_mutated_tree", lambda: None)
    monkeypatch.setattr(td.subprocess, "run", lambda cmd, **kw: _Proc())
    monkeypatch.setattr(td.sys, "argv", ["test_discrimination.py"])
    with pytest.raises(SystemExit) as exc:
        td.main()
    message = str(exc.value)
    assert "assert 0 > 0" in message, f"the refusal named the test but not the assertion; it said:\n{message}"


_EMPTY_BASELINE = """\
============================= test session starts ==============================
collected 0 items

============================ no tests ran in 0.01s =============================
"""


def test_the_other_refusal_reports_why_too(td, monkeypatch):
    """Two exits call the excerpt; one test reaching one of them pins one of them.

    The `base.failed` branch fires first whenever stdout carries a FAILED line, so the test
    above can never reach this one. A `--paths` typo is the case that gets here -- pytest
    collects nothing, exits non-zero, and the FAILED set is empty -- and it is the case whose
    inline comment says an unnoticed one produces six bogus UNCOVERED findings.
    """

    class _Proc:
        stdout = _EMPTY_BASELINE
        returncode = 5

    monkeypatch.setattr(td, "_assert_clean_tree", lambda: None)
    monkeypatch.setattr(td, "_assert_import_is_the_mutated_tree", lambda: None)
    monkeypatch.setattr(td.subprocess, "run", lambda cmd, **kw: _Proc())
    monkeypatch.setattr(td.sys, "argv", ["test_discrimination.py"])
    with pytest.raises(SystemExit) as exc:
        td.main()
    message = str(exc.value)
    assert "collected 0 items" in message, (
        f"the second refusal reported the exit code but not the output behind it; it said:\n{message}"
    )


def test_the_excerpt_starts_at_the_failures_banner(td):
    """Everything before the banner is progress dots, which crowd out the reason."""
    assert td._failure_excerpt(_RED_BASELINE).startswith("=")
    assert "[100%]" not in td._failure_excerpt(_RED_BASELINE)


def test_a_long_excerpt_keeps_the_tail_and_says_what_it_dropped(td):
    """With -q the short summary lands last, so truncating the head is the safe end.

    Silent truncation would read as "that was the whole failure" -- the shape this
    repo files under a silent instrument.
    """
    long_output = "=" * 3 + " FAILURES " + "=" * 3 + "\n" + "\n".join(f"line {i}" for i in range(500))
    excerpt = td._failure_excerpt(long_output, limit=10)
    assert excerpt.splitlines()[-1] == "line 499", "the tail, where the summary is, was dropped"
    assert "omitted" in excerpt, "truncation was silent"


# ---------------------------------------------------------------------------
# The mutation anchors -- literal source text, so they rot when the source moves
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("index", range(35))
def test_every_mutation_anchor_still_matches_exactly_once(td, index):
    """A silently unapplied mutation reports zero kills and reads as total blindness.

    `apply_mutation` raises on a miss, but only when the sweep is run -- which is
    weekly. This surfaces the rot on the next commit instead.
    """
    mut = td.MUTATIONS[index]
    source = (_SCRIPT.parents[1] / mut.path).read_text()
    assert source.count(mut.old) == 1, (
        f"mutation {mut.name!r}: anchor matches {source.count(mut.old)} times in {mut.path}, "
        f"expected exactly 1. The source moved; update the mutation."
    )


def test_the_mutation_list_matches_the_parametrisation(td):
    """The parametrize range above is a literal; this is what notices when it drifts."""
    assert (
        len(td.MUTATIONS) == 35
    )  # 23 on #2145, where mass_drift_reported_as_deviation_from_one is INEFFECTIVE; 25 since #2308; 26 since #2313;
    # 27 since #2342, which added the first mutation that DROPS a threaded argument rather than altering arithmetic;
    # 34 since #2981, seven on #2975's reads of a non-finite value; 35 since its review 4 split F1 from (a')


def test_the_end_of_run_guard_checks_the_mutated_files_only(td, monkeypatch):
    """It must not fire on the script's own --json output.

    Implemented as a whole-tree check it did exactly that: `--json` wrote the kill
    matrix into the repo, the end-of-run assertion saw a modified tracked file, and
    `--write-baseline` in the same invocation was refused -- with a message blaming
    the operator for a file the script had just created. The startup check stays
    whole-tree; only this one is scoped.
    """
    seen = {}

    class _Proc:
        stdout = ""

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        return _Proc()

    monkeypatch.setattr(td.subprocess, "run", fake_run)
    td._assert_mutations_restored(td.MUTATIONS)
    assert seen["cmd"][:4] == ["git", "status", "--porcelain", "--"], seen["cmd"]
    scoped = set(seen["cmd"][4:])
    assert scoped == {m.path for m in td.MUTATIONS}
    assert not any(p.endswith(".json") for p in scoped), "the guard must not watch its own outputs"


def test_main_uses_the_scoped_guard_at_the_end(td):
    """M1 again, third time: the function was pinned, the CALL SITE was not.

    Swapping the end-of-run call back to `_assert_clean_tree()` killed zero tests,
    because the test above exercises `_assert_mutations_restored` directly. Source
    inspection is the honest pin here -- driving `main()` means a full sweep, hours at the current
    matrix size --
    and it is the same technique the mutation-anchor tests already use.
    """
    body = inspect.getsource(td.main)
    assert "_assert_mutations_restored(selected)" in body, (
        "main() no longer uses the scoped end-of-run guard; a whole-tree check there "
        "fires on the script's own --json output and blocks --write-baseline"
    )
    # The whole-tree check belongs at startup and nowhere else: the run must begin from
    # a state it can prove it restored.
    assert body.count("_assert_clean_tree()") == 1


def test_the_kill_matrix_is_committed_beside_the_baseline(td):
    """The counts are the gate; the matrix is the evidence under them.

    Without it the population claims in #1715 -- "193 of 308 inert", "39 of 65" -- are
    unrecoverable by anyone, which is the shape of claim this whole campaign exists to
    stop shipping.
    """
    matrix = json.loads((_BASELINE.parent / "discrimination_killmatrix.json").read_text())
    # Owned by the module, not hand-added to the JSON: a hand-added key does not
    # survive the next --json, and this test caught exactly that regression once.
    assert matrix["_selection_regex_for_agreement_shaped"] == td.AGREEMENT_SHAPED
    # Compare the keys that identify the RUN, and not `reproduce`, which identifies the ARTIFACT.
    # This assertion used to require the two blocks to be byte-identical, and that is how the kill
    # matrix came to ship an instruction to follow `discrimination_baseline.json`'s history: the
    # string was duplicated at the two writer sites, and making them differ would have failed here.
    # A test that demands two files agree about something they should disagree about does not
    # merely miss the defect -- it holds it in place (#2349).
    # Everything EXCEPT `reproduce`, rather than a list of the keys that exist today. A hand-written
    # allow-list is closed under nothing: a provenance key added later falls outside both this
    # assertion and the one below, so the two artifacts could disagree about it silently. Re-review
    # of #2354 planted exactly that -- an extra `_measured_at` key differing across the two files
    # passed a key-listed comparison and failed this one.
    base_at = json.loads(_BASELINE.read_text())["_measured_at"]
    matrix_at = matrix["_measured_at"]
    assert {k: v for k, v in matrix_at.items() if k != "reproduce"} == {
        k: v for k, v in base_at.items() if k != "reproduce"
    }, "matrix and baseline record different runs"
    assert matrix_at["reproduce"] != base_at["reproduce"], (
        "each artifact's `reproduce` must name its OWN history; identical strings mean one of them "
        "sends the reader to the other file -- see test_each_artifact_reproduce_names_its_own_history"
    )
    baseline = json.loads(_BASELINE.read_text())["mutations"]
    for name, res in baseline.items():
        assert matrix["mutations"][name]["kill_count"] == res["kill_count"], (
            f"{name}: matrix and baseline disagree -- they came from different runs"
        )


def test_the_sweep_excludes_this_file(td):
    """This file must not be inside the population it measures.

    `test_every_mutation_anchor_still_matches_exactly_once` fails under every mutation
    by design, so leaving it in adds +1 to every kill count. Measured before the
    exclusion: 129/34/19/5/5/0 became 130/35/20/6/6/1 -- and that last +1 turned the
    one UNCOVERED convention into an apparently-covered one, which is the instrument
    deleting its own finding.
    """
    assert td.SELF_TESTS == "tests/unit/test_discrimination_ratchet.py"
    assert str(Path(__file__).resolve()).endswith(td.SELF_TESTS)


def test_every_mutation_changes_something(td):
    for mut in td.MUTATIONS:
        assert mut.old != mut.new, f"{mut.name}: old and new are identical"


def test_every_mutation_declares_a_verify_expression(td):
    """Without it there is no way to tell a live mutation from an unapplied one."""
    for mut in td.MUTATIONS:
        assert mut.verify.strip(), f"{mut.name}: empty verify"


# --- killer-set ratchet (#1901): the half a kill COUNT cannot express -------------------

_MATRIX = {
    "mutations": {
        "drift_coefficient_2x": {
            "kill_count": 2,
            "killed": ["tests/a.py::test_alpha", "tests/a.py::test_beta"],
            "status": "ok",
        }
    }
}


def _results(killed, status="ok"):
    """Shaped as `main()` writes it -- key "killed", not "failed".

    The first version of this fabricated "failed", matching the reader under test rather
    than the producer. Both agreed, all six tests passed, and in production every killer
    read as departed because `main()` writes "killed". A fixture that carries its own copy
    of the data shape can only prove self-consistency; `test_the_reader_uses_the_key_main_writes`
    below is the structural guard, because no value-level test can catch this.
    """
    return {"drift_coefficient_2x": {"status": status, "kill_count": len(killed), "killed": sorted(killed)}}


def _baseline_for(count):
    return {"mutations": {"drift_coefficient_2x": {"kill_count": count, "status": "ok", "owner": "x"}}}


def test_an_equal_size_killer_swap_is_caught(td):
    """The motivating case. `drift_coefficient_2x` held 19 -> 19 across a one-for-one swap.

    One test stopped noticing the convention and a different one started. The count ratchet
    reported no change, which is why a count is a weaker instrument than it reads (#1901).
    """
    results = _results(["tests/a.py::test_alpha", "tests/a.py::test_gamma"])
    problems, _ = td.compare_to_baseline(results, _baseline_for(2), _MATRIX)
    assert problems, "an equal-size swap passed: the killer-set ratchet is not wired in"
    assert any("STOPPED killing" in p and "test_beta" in p for p in problems), problems


def test_a_killer_leaving_is_a_loss_even_when_the_count_rises(td):
    """Two arriving and one leaving is a net gain by count and a real loss by coverage."""
    results = _results(["tests/a.py::test_alpha", "tests/a.py::test_gamma", "tests/a.py::test_delta"])
    problems, _ = td.compare_to_baseline(results, _baseline_for(2), _MATRIX)
    assert any("STOPPED killing" in p for p in problems), problems


def test_identical_killer_sets_report_nothing(td):
    """Control: the new check must be silent when nothing moved, or it is noise."""
    results = _results(["tests/a.py::test_alpha", "tests/a.py::test_beta"])
    assert td.compare_to_baseline(results, _baseline_for(2), _MATRIX) == ([], [])


def test_new_killers_alone_are_listed_as_a_gain_not_a_regression(td):
    """Listed, never failed, same contract as the counts (user ruling, 2026-10-15).

    The baseline is 3, not 2, on purpose: at 2 the pre-existing COUNT ratchet emits its own
    `2 -> 3 killed [IMPROVED]` for this same input, so `any("IMPROVED" in p)` was satisfied
    whether or not the killer-set arrival path existed at all. Independent review (#1903)
    blanked `arrived` and this test stayed green. At 3 the count is unchanged and only the
    arrival line can satisfy the assertion.
    """
    results = _results(["tests/a.py::test_alpha", "tests/a.py::test_beta", "tests/a.py::test_gamma"])
    problems, gains = td.compare_to_baseline(results, _baseline_for(3), _MATRIX)
    assert problems == [], problems
    assert any("IMPROVED" in p for p in gains), gains
    # Assert on the arrival line's own words, not on the ABSENCE of the count line. The first
    # version of this guard searched for `"killed ["` while the emitted text is `"killed  ["`
    # with two spaces, so it matched nothing and passed over a reverted baseline -- a guard
    # written to prove the witness is not the count ratchet, which could not detect the count
    # ratchet. Found by re-review (#1903); the wrong spacing came from this commit's own message.
    assert any("new killer(s)" in p for p in gains), f"the witness is not the arrival line: {gains}"


def test_an_ineffective_mutation_contributes_no_killer_noise(td):
    """Its zeros mean nothing, and the count ratchet already reports it.

    Without this the same mutation would be reported twice, once truthfully and once as a
    mass departure that is really just 'the mutation stopped applying'.
    """
    results = _results([], status="INEFFECTIVE")
    problems, _ = td.compare_to_baseline(results, _baseline_for(2), _MATRIX)
    assert any("INEFFECTIVE" in p for p in problems)
    assert not any("STOPPED killing" in p for p in problems), problems


def test_without_a_matrix_the_comparison_itself_is_silent(td):
    """The function degrades cleanly; `main()` is what refuses, and on a distinct code.

    Split deliberately: `compare_to_baseline(..., None)` returning nothing is the library
    contract, while "do not let a half-off gate exit 0" is a policy that belongs to the
    caller -- see `test_the_degraded_gate_cannot_exit_zero`.
    """
    results = _results(["tests/a.py::test_alpha", "tests/a.py::test_gamma"])
    assert td.compare_to_baseline(results, _baseline_for(2), None) == ([], [])
    body = inspect.getsource(td.main)
    assert "discrimination_killmatrix.json" in body, "main() no longer loads the matrix"
    # Loading it is not using it. Dropping the third argument leaves the string above present
    # -- the CANNOT MEASURE block still names the file -- so this assertion was green over a
    # dead killer-set gate: review mutated the call to `compare_to_baseline(results, baseline)`
    # and all 41 tests stayed green while `--check-baseline` reported "counts and killer sets"
    # over a comparison that never saw a killer set. Fourth recurrence of pinning the function
    # and not the call site, inside the change written to close that class.
    #
    # Parsed, not grepped. The first repair asserted the call text was PRESENT in the source,
    # and `inspect.getsource` returns comments: leaving the exact line in a `# superseded:`
    # comment while the real call dropped its argument passed all 41 tests -- the same false
    # green in a new costume, and this file quotes code inside comments constantly. It also
    # went red on `matrix=matrix` and on a wrapped call, both of which are correctly wired.
    # Measured by re-review (#1903): text pin 4/6, AST pin 6/6.
    calls = [
        node
        for node in ast.walk(ast.parse(textwrap.dedent(body)))
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "compare_to_baseline"
    ]
    assert calls, "main() no longer calls compare_to_baseline at all"
    wired = [
        c
        for c in calls
        if (len(c.args) >= 3 and not (isinstance(c.args[2], ast.Constant) and c.args[2].value is None))
        or any(
            k.arg == "matrix" and not (isinstance(k.value, ast.Constant) and k.value.value is None) for k in c.keywords
        )
    ]
    assert wired, (
        "main() loads the matrix but no longer hands it to the comparison: "
        f"{len(calls)} call(s) to compare_to_baseline, none passing a non-None matrix"
    )


def test_the_reader_uses_the_key_main_writes(td):
    """The blocker in #1903's first revision, and no value-level test could see it.

    `_compare_killers` read `now["failed"]` while `main()` writes `"killed"`, so `after` was
    empty on every real run and all 220 baseline killers reported as departed on an unchanged
    tree. The six new tests passed because their fixture fabricated `"failed"` too.

    Asserted against the source of both sides, not against a fixture -- a fixture is what
    failed here.
    """
    writer = inspect.getsource(td.main)
    reader = inspect.getsource(td._compare_killers)
    assert '"killed": sorted(killed)' in writer, "main() no longer writes the killer list as 'killed'"
    assert 'now["killed"]' in reader, "the killer-set reader is not reading the key main() writes"
    assert 'now.get("failed"' not in reader, "the reader still reads the results dict under 'failed'"
    assert 'now["failed"]' not in reader, "the reader still reads the results dict under 'failed'"


def test_end_to_end_an_unchanged_tree_reports_nothing(td):
    """The integration the unit fixtures cannot give: real writer shape into real reader.

    Replays the committed matrix as if the sweep had just produced it. Anything other than
    silence means the two halves disagree about their own data, which is what shipped.
    """
    matrix = json.loads((_BASELINE.parent / "discrimination_killmatrix.json").read_text())
    baseline = json.loads(_BASELINE.read_text())
    results = {
        name: {
            "owner": entry.get("owner", "x"),
            "status": entry["status"],
            "killed": list(entry["killed"]),
            "kill_count": entry["kill_count"],
        }
        for name, entry in matrix["mutations"].items()
    }
    assert td.compare_to_baseline(results, baseline, matrix) == ([], []), (
        "an unchanged tree is not silent: the reader and the writer disagree about their shape"
    )


def test_a_baseline_mutation_absent_from_the_matrix_is_reported_not_skipped(td):
    """Silently unchecked is class 2 of #1901 -- a verdict with no denominator."""
    results = _results(["tests/a.py::test_alpha", "tests/a.py::test_gamma"])
    results["a_mutation_the_matrix_never_saw"] = {
        "status": "ok",
        "kill_count": 1,
        "killed": ["tests/b.py::test_x"],
        "owner": "x",
    }
    baseline = _baseline_for(2)
    baseline["mutations"]["a_mutation_the_matrix_never_saw"] = {"kill_count": 1, "status": "ok", "owner": "x"}
    problems, _ = td.compare_to_baseline(results, baseline, _MATRIX)
    assert any("NO matrix entry for" in p and "a_mutation_the_matrix_never_saw" in p for p in problems), problems
    assert any("compared for 1 of 2" in p for p in problems), problems


def test_a_rename_reports_the_arrival_too(td):
    """Departure alone says 'investigate'; departure WITH an arrival says 'probably a rename'.

    Suppressing arrivals whenever anything departed hid that distinction on exactly the case
    the design calls its intended cost.
    """
    results = _results(["tests/a.py::test_alpha", "tests/a.py::test_beta_renamed"])
    problems, _ = td.compare_to_baseline(results, _baseline_for(2), _MATRIX)
    assert any("STOPPED killing" in p for p in problems), problems
    assert any("a rename? regenerate" in p for p in problems), problems


def test_the_degraded_gate_cannot_exit_zero(td):
    """A green run with half the gate off is invisible in a three-hour log."""
    body = inspect.getsource(td.main)
    assert "CANNOT MEASURE" in body, "the absent-matrix path no longer announces that it cannot measure"
    assert "sys.exit(2)" in body, "the absent-matrix path no longer exits on a code distinct from 0 and 1"


def test_the_regeneration_instruction_regenerates_both(td):
    """--write-baseline alone leaves the matrix stale, reddens the pinning test, and costs a
    second ~3h sweep."""
    body = inspect.getsource(td.main)
    assert "--json scripts/discrimination_killmatrix.json" in body, (
        "the failure text no longer tells the operator to regenerate the matrix too"
    )


def test_the_failure_parser_keeps_whole_node_ids(td):
    """A parametrisation label can contain spaces; `\\S+?` cut the ID at the first one.

    Harmless while both sides truncated identically. Not harmless once these strings are
    compared as identities: three params sharing a prefix collapse into one set member, and
    a kill_count of 1 stands for 3 distinct failing tests. Found by review (#1903).
    """
    spaced = (
        "FAILED tests/unit/test_alg/test_hjb_howard_solver.py::"
        "test_integrated_howard_matches_newton_nonlq[_v_quadratic-<lambda>-2.0-V+f(m), lambda=2]"
        " - AssertionError: boom"
    )
    assert td._FAILED.findall(spaced) == [
        "tests/unit/test_alg/test_hjb_howard_solver.py::"
        "test_integrated_howard_matches_newton_nonlq[_v_quadratic-<lambda>-2.0-V+f(m), lambda=2]"
    ]
    # Control: three params sharing a prefix must stay three, not collapse to one.
    trio = "\n".join(f"FAILED tests/a.py::test_p[x, case={n}] - AssertionError" for n in ("one", "two", "three"))
    assert len(set(td._FAILED.findall(trio))) == 3, "distinct parametrisations still collapse"
    # And the ordinary forms are untouched.
    assert td._FAILED.findall("FAILED tests/a.py::test_plain") == ["tests/a.py::test_plain"]
    assert td._FAILED.findall("ERROR tests/a.py::test_e - boom") == ["tests/a.py::test_e"]


def test_a_captured_log_error_line_is_not_read_as_a_kill(td, monkeypatch):
    """ADMISSION (AGENTS.md): class 4, guards an instrument. A failing test's captured log (pytest's "Captured log call"
    section) writes a record at ERROR level as "ERROR    <logger>:<file>:<line> <message>", which also starts with
    "ERROR ": #2981's sweep recorded two HJB-SL log lines as tests a mutation killed, and the matrix then named a file
    that does not exist. A kill is a node ID or a collection error's path, so it starts with `tests/`. Read through
    `_pytest`, so the run the sweep classifies carries the module that failed to collect and the count of setup-error
    headers, which pytest prints at the `--tb=short` `_pytest` passes; a teardown error's header is not one of them
    (#2973)."""
    out = "\n".join(
        [
            "ERROR    mfgarchon.alg.numerical.hjb_solvers.hjb_semi_lagrangian:hjb_semi_lagrangian.py:1174 Semi-Lagrangian "
            "solver failed at time step 4/4, substep 1/2 with NaN/Inf values.",
            "FAILED tests/a.py::test_p - AssertionError",
            "ERROR tests/b.py - ImportError",
            "_____________________ ERROR at setup of test_q _____________________",
            "____________________ ERROR at teardown of test_t ____________________",
            "ERROR tests/c.py::test_q - RuntimeError",
            "ERROR tests/c.py::test_t - RuntimeError",
        ]
    )
    seen = {}

    class _Proc:
        stdout = out
        returncode = 1

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        return _Proc()

    monkeypatch.setattr(td.subprocess, "run", fake_run)
    run = td._pytest(["tests"])
    assert run.failed == {"tests/a.py::test_p", "tests/b.py", "tests/c.py::test_q", "tests/c.py::test_t"}
    # Nor is it read as a module that failed to collect, which #2973's classification counts kills from.
    assert run.errored == {"tests/b.py", "tests/c.py::test_q", "tests/c.py::test_t"}
    assert (run.setup_errors, "--tb=short" in seen["cmd"]) == (1, True)


#: The baseline node IDs of the modules the `classify` pins below read; their baseline run counts 10 tests (#2973).
_BASELINE_IDS = {"tests/m.py": ["tests/m.py::test_a", "tests/m.py::test_b"], "tests/x.py": ["tests/x.py::test_k"]}


def _short_run(td, collected, returncode=1):
    """A mutated run where tests/m.py failed to collect, tests/y.py::test_e errored at setup, tests/x.py::test_k failed."""
    return td.Run(
        failed={"tests/x.py::test_k", "tests/m.py", "tests/y.py::test_e"},
        returncode=returncode,
        collected=collected,
        errored={"tests/m.py", "tests/y.py::test_e"},
        setup_errors=1,
    )


def test_a_module_that_fails_to_collect_is_read_as_its_baseline_tests_when_the_shortfall_is_exact(
    td, monkeypatch, tmp_path, capsys
):
    """ADMISSION (AGENTS.md): class 4, guards an instrument. Under `optimal_control_sign`, #2901's check refuses a
    sign-flipped control while a problem is built: a module that builds problems at import fails to collect, tests
    whose fixtures build one error at setup, and the run fell short by more than 1%, so the sweep called the mutation
    INEFFECTIVE although thousands of tests failed (#2973). Driven through `main()` with the baseline's node IDs, which
    it collects over the run's own paths: short by 4 of 5, which two modules' 3 baseline tests and 1 setup error
    account for. The mutation is ok, and the modules' tests are its kills in place of their paths."""
    name = td.MUTATIONS[0].name
    matrix = tmp_path / "matrix.json"
    ids = {
        "tests/m.py": ["tests/m.py::test_a", "tests/m.py::test_b"],
        "tests/n.py": ["tests/n.py::test_c"],
        "tests/x.py": ["tests/x.py::test_k"],
        "tests/y.py": ["tests/y.py::test_e"],
    }
    short = td.Run(
        failed={"tests/x.py::test_k", "tests/m.py", "tests/n.py", "tests/y.py::test_e"},
        returncode=1,
        collected=1,
        errored={"tests/m.py", "tests/n.py", "tests/y.py::test_e"},
        setup_errors=1,
    )
    seen = []
    code = _drive_main(
        td,
        monkeypatch,
        ["--only", name, "--paths", "tests/unit", "--json", str(matrix)],
        [td.Run(collected=5), short],
        baseline_ids=ids,
        seen_paths=seen,
    )
    out = capsys.readouterr().out
    row = json.loads(matrix.read_text())["mutations"][name]
    assert seen == [["tests/unit"]]
    assert (code, row["status"]) == (0, "ok"), out[-600:]
    assert row["killed"] == [
        "tests/m.py::test_a",
        "tests/m.py::test_b",
        "tests/n.py::test_c",
        "tests/x.py::test_k",
        "tests/y.py::test_e",
    ]
    assert (
        "short by 4: 3 baseline tests of 2 module(s) that failed to collect, counted as killed, and 1 test(s) that "
        "errored at setup" in out
    )


@pytest.mark.parametrize(
    ("collected", "returncode"),
    [(6, 1), (8, 1), (7, 2), (10, 3)],
    ids=["shortfall_exceeds_account", "account_exceeds_shortfall", "exit_2", "exit_3_no_shortfall"],
)
def test_a_run_the_account_does_not_explain_or_where_pytest_errored_is_ineffective(td, collected, returncode):
    """Of 10 baseline tests, the errored module's 2 and the setup error's 1 account for 3. Short by 4, or by 2, the
    account does not explain the run; pytest exiting 2 or 3 means the run did not end as a measurement, even with
    nothing short. Each is INEFFECTIVE (#2973)."""
    status, _, _ = td.classify(True, _short_run(td, collected=collected, returncode=returncode), 10, _BASELINE_IDS)
    assert status == "INEFFECTIVE"


@pytest.mark.parametrize(
    ("failed", "setup_errors", "ids", "killed", "note"),
    [
        (
            {"tests/y.py::test_e", "tests/y.py::test_f"},
            2,
            {},
            {"tests/y.py::test_e", "tests/y.py::test_f"},
            "  (short by 2: 2 test(s) that errored at setup)",
        ),
        (
            {"tests/m.py"},
            0,
            _BASELINE_IDS,
            {"tests/m.py::test_a", "tests/m.py::test_b"},
            "  (short by 2: 2 baseline tests of 1 module(s) that failed to collect, counted as killed)",
        ),
    ],
    ids=["setup_errors_only", "module_only"],
)
def test_one_kind_alone_is_read_when_it_accounts_for_the_shortfall(td, failed, setup_errors, ids, killed, note):
    """ADMISSION (AGENTS.md): class 4, guards an instrument. A test whose fixture builds a problem errors at setup under
    #2901's check and has no outcome: 111 did under `optimal_control_sign`, more than 1% on their own, and a module
    that stops building at import moves its tests to this kind (#2973). Short by 2 of 10, which 2 setup errors, or a
    module's 2 baseline tests, account for: ok, and the note names only the kind present."""
    run = td.Run(failed=set(failed), returncode=1, collected=8, errored=set(failed), setup_errors=setup_errors)
    assert td.classify(True, run, 10, ids) == ("ok", killed, note)


def test_a_teardown_error_does_not_complete_the_account(td):
    """ADMISSION (AGENTS.md): class 4, guards an instrument. A test that has an outcome and then errors at teardown is an
    ERROR node ID too. Counted as a test with no outcome, it made a run that also lost a test for no reason the run
    shows read exact, and ok (introduced by #2973's widening, found by its review 2). Of 10: tests/y.py::test_e errored
    at setup, tests/y.py::test_t passed and errored at teardown, and one test is missing. Short by 2, against 2 errored
    node IDs but 1 setup header: INEFFECTIVE."""
    errored = {"tests/y.py::test_e", "tests/y.py::test_t"}
    run = td.Run(failed=set(errored), returncode=1, collected=8, errored=set(errored), setup_errors=1)
    status, _, note = td.classify(True, run, 10, {})
    assert (status, note) == ("INEFFECTIVE", "  <-- pytest exited 1 having run 8 (baseline 10)")


def test_a_run_with_no_shortfall_is_classified_as_before(td):
    """The control: no module failed to collect, nothing short; the kills are the run's own (#2973)."""
    run = td.Run(failed={"tests/x.py::test_k"}, returncode=1, collected=10, errored=set())
    assert td.classify(True, run, 10, _BASELINE_IDS) == ("ok", {"tests/x.py::test_k"}, "")


def test_no_committed_killer_id_is_truncated(td):
    """The matrix is the gate's identity table now; a truncated entry is a silent collision."""
    matrix = json.loads((_BASELINE.parent / "discrimination_killmatrix.json").read_text())
    bad = [t for v in matrix["mutations"].values() for t in v.get("killed", ()) if t.count("[") != t.count("]")]
    assert not bad, f"truncated killer IDs in the committed matrix: {bad}"
    # The same IDs are also the keys of `killed_by`, and scanning only the half above is how
    # the first revision shipped a half-repaired file: two truncated keys survived here while
    # `mutations[].killed` was clean, so the artifact named 214 tests for a set of 212 and this
    # guard was green over the contradiction. Found by independent review (#1903).
    bad_kb = [k for k in matrix["killed_by"] if k.count("[") != k.count("]")]
    assert not bad_kb, f"truncated killer IDs among the killed_by keys: {bad_kb}"
    # Both halves name the same population, so a repair applied to one and not the other is
    # itself the defect -- check the identity, not just each side's well-formedness.
    #
    # Mirror what the producer actually builds. `killed_by` comes from `effective` alone
    # (`status == "ok"`), while `payload["mutations"]` carries every status, so an INEFFECTIVE
    # mutation keeps a non-empty `killed` that never reaches `killed_by`. A plain equality here
    # would be a false red the first time a mutation goes INEFFECTIVE with kills -- and the
    # message would blame the ID repair for something else entirely. Reachable, not theoretical:
    # `_FAILED` matches `^ERROR ` lines, so the broken-collection case that sets INEFFECTIVE is
    # exactly the case that fills `failed`. Found by re-review (#1903).
    named = {t for v in matrix["mutations"].values() if v.get("status") == "ok" for t in v.get("killed", ())}
    assert set(matrix["killed_by"]) == named, (
        f"killed_by and the effective mutations' killed sets disagree: "
        f"{sorted(set(matrix['killed_by']) - named)} only in killed_by, "
        f"{sorted(named - set(matrix['killed_by']))} only in mutations"
    )


def test_the_owner_prose_in_the_artifacts_matches_the_code(td):
    """`owner` is recorded in both JSONs and compared by nothing, so the two can drift silently (#2349).

    It is not decoration: it prints on every sweep and is the only place a reader learns what convention a
    mutation tests. The review of #2347 corrected two substantive errors in one such string -- a miscounted set of
    call sites, and an overstatement of what the row records -- both of which had already shipped into the
    artifacts. And because the fix was a hand-edit of the JSON (re-recording costs a full sweep -- derive it from
    the matrix, and note that 90 minutes, written here by an earlier commit ON THIS BRANCH, matches no
    total the matrix has ever recorded), it was correct and unverified until this.

    Every `owner` fixture in this file is a bare `"x"` placeholder, which is exactly where the check was missing.
    """
    _MISSING = object()
    baseline = json.loads((_SCRIPT.parent / "discrimination_baseline.json").read_text())["mutations"]
    matrix = json.loads((_SCRIPT.parent / "discrimination_killmatrix.json").read_text())
    matrix = matrix.get("mutations", matrix)
    declared = {m.name: m.owner for m in td.MUTATIONS}

    for label, recorded in (("baseline", baseline), ("kill matrix", matrix)):
        drifted = {
            # the VALUE uses `.get` too: subscripting here made the delete-key case raise a bare
            # `KeyError` before the assertion could print the diagnostic it exists for (re-review)
            name: entry.get("owner", "<missing>")
            for name, entry in recorded.items()
            # `.get(..., _MISSING)`, not `"owner" in entry`: a row whose key was hand-edited away
            # skipped the comparison and the whole file stayed green (review of #2354, planted)
            if isinstance(entry, dict) and entry.get("owner", _MISSING) != declared.get(name)
        }
        assert not drifted, (
            f"{label}: the recorded `owner` prose differs from `MUTATIONS` for {sorted(drifted)}. A sweep writes "
            f"the code's bytes, so either the script changed without a re-record or the artifact was hand-edited "
            f"into disagreement. Re-record, or correct the script."
        )


# ---------------------------------------------------------------------------
# Sharding, and where the killer-set reference comes from (#2389)
# ---------------------------------------------------------------------------


def _drive_main(td, monkeypatch, argv, runs, applied=None, baseline_ids=None, seen_paths=None):
    """Run `main()` over fabricated pytest runs, with every step that touches the tree stubbed.

    The mutation is never applied and nothing is restored, so this cannot mutate the checkout under
    `-n auto`. What remains real is the part under test: argument handling, where the reference is
    read, and the verdict. `applied`, when given, records which mutations the run selected; `baseline_ids` is the
    baseline collection's node IDs per module, empty unless given, and `seen_paths` records the paths it was asked for.
    """
    runs = iter(runs)

    def _ids(paths):
        if seen_paths is not None:
            seen_paths.append(paths)
        return baseline_ids or {}

    monkeypatch.setattr(td, "_pytest", lambda paths: next(runs))
    monkeypatch.setattr(td, "_baseline_node_ids", _ids)
    monkeypatch.setattr(td, "_assert_clean_tree", lambda: None)
    monkeypatch.setattr(td, "_assert_import_is_the_mutated_tree", lambda: None)
    monkeypatch.setattr(
        td, "apply_mutation", lambda mut, backups: None if applied is None else applied.append(mut.name)
    )
    monkeypatch.setattr(td, "restore", lambda backups: None)
    monkeypatch.setattr(td, "_mutation_is_live", lambda mut: True)
    monkeypatch.setattr(td, "_assert_mutations_restored", lambda selected: None)
    monkeypatch.setattr(td, "_provenance", lambda artifact: {})
    monkeypatch.setattr(td.sys, "argv", ["test_discrimination.py", *argv])
    with pytest.raises(SystemExit) as exc:
        td.main()
    return exc.value.code


def test_the_killer_reference_is_the_committed_matrix_not_this_runs_output(td, monkeypatch, tmp_path, capsys):
    """The weekly workflow passes `--json scripts/discrimination_killmatrix.json`, the same path
    `--check-baseline` reads its killer sets from, so the artifact's `reproduce` names the committed
    file (#2349). Read after that write, the reference was the run's own output: every killer set
    matched itself, and the half of the gate a count cannot express could never fire on the schedule.
    The input is the #1901 case, a one-for-one swap that holds the count.
    """
    name = td.MUTATIONS[0].name
    baseline = tmp_path / "discrimination_baseline.json"
    matrix = tmp_path / "discrimination_killmatrix.json"
    baseline.write_text(json.dumps({"mutations": {name: {"owner": "x", "status": "ok", "kill_count": 1}}}))
    matrix.write_text(json.dumps({"mutations": {name: {"status": "ok", "killed": ["tests/a.py::test_before"]}}}))
    code = _drive_main(
        td,
        monkeypatch,
        ["--only", name, "--check-baseline", str(baseline), "--json", str(matrix)],
        [td.Run(collected=10), td.Run(failed={"tests/a.py::test_after"}, returncode=1, collected=10)],
    )
    out = capsys.readouterr().out
    assert code == 1, (
        f"a killer swap passed with --json pointed at the reference (exit {code}): the check read the "
        f"run's own output as its reference\n{out[-600:]}"
    )
    assert "STOPPED killing" in out, f"exit 1, but not for the killer swap:\n{out[-600:]}"


@pytest.mark.parametrize(
    ("case", "recorded", "reference", "now", "code", "regressed", "listed"),
    [
        ("a gain", 1, ["test_a"], {"test_a", "test_b"}, 0, [], ["IMPROVED", "::warning"]),
        # The matrix disagrees with the count on purpose: nothing departs, so only the count path can fail it.
        ("a drop", 2, ["test_a"], {"test_a"}, 1, ["DISCRIMINATION LOST"], []),
        # Its exit 1 alone would also come from the arrival line beside it, so the departure is asserted in the
        # regression block by its own words; and the count's rise is still listed beside it (#2692 review 1).
        (
            "a departure while the count rises",
            1,
            ["test_a"],
            {"test_b", "test_c"},
            1,
            ["STOPPED killing"],
            ["IMPROVED"],
        ),
    ],
)
def test_check_baseline_fails_on_a_loss_and_lists_a_gain(
    td, monkeypatch, tmp_path, capsys, case, recorded, reference, now, code, regressed, listed
):
    """The weekly verdict (user ruling, 2026-10-15): exit 1 on a drop or a departure, exit 0 on a gain,
    which the output still lists. Driven through `main()` over a synthetic baseline and matrix, no sweep.
    Each line is asserted in its own block: gains print first, then the regressions under their heading."""
    name = td.MUTATIONS[0].name
    baseline = tmp_path / "discrimination_baseline.json"
    matrix = tmp_path / "discrimination_killmatrix.json"
    baseline.write_text(json.dumps({"mutations": {name: {"owner": "x", "status": "ok", "kill_count": recorded}}}))
    matrix.write_text(
        json.dumps({"mutations": {name: {"status": "ok", "killed": [f"tests/a.py::{t}" for t in reference]}}})
    )
    failed = {f"tests/a.py::{t}" for t in now}
    got = _drive_main(
        td,
        monkeypatch,
        ["--only", name, "--check-baseline", str(baseline)],
        [td.Run(collected=10), td.Run(failed=failed, returncode=1, collected=10)],
    )
    out = capsys.readouterr().out
    assert got == code, f"{case}: exit {got}, expected {code}\n{out[-800:]}"
    gains_block, _, regression_block = out.partition("Discrimination baseline mismatch:")
    if listed:
        assert "not a failure" in gains_block, f"{case}: no gains heading\n{out[-800:]}"
    missing = [t for t in listed if t not in gains_block] + [t for t in regressed if t not in regression_block]
    assert not missing, f"{case}: not in its block: {missing}\n{out[-800:]}"


def test_the_shards_partition_the_mutation_list(td):
    """Complete and disjoint for every N, so a mutation added later is always in exactly one shard.

    Listing names per shard in the workflow would drift: a new mutation in no list is unchecked, and
    nothing would say so.
    """
    names = [m.name for m in td.MUTATIONS]
    for n in range(1, len(names) + 2):
        shards = [[m.name for m in td.select_shard(td.MUTATIONS, k, n)] for k in range(1, n + 1)]
        flat = [name for shard in shards for name in shard]
        assert sorted(flat) == sorted(names), f"N={n}: the shards do not cover the mutation list"
        assert len(flat) == len(set(flat)), f"N={n}: a mutation is in two shards"


@pytest.mark.parametrize("text", ["0/5", "6/5", "5", "a/b", "1/0", "-1/5"])
def test_a_malformed_shard_is_refused(td, text):
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        td.parse_shard(text)


def test_a_shard_checks_its_own_mutations_and_still_sees_a_deleted_one(td):
    """`--only` or `--shard` runs a subset. Every baseline mutation outside it used to read as
    DISAPPEARED, so a subset could not pass `--check-baseline` at all. Restricting to the subset must
    not hide a mutation that was really removed from `MUTATIONS`: that one belongs to no shard.
    """
    baseline = _base(ours=1, other_shards=2, removed=3)
    restricted = td.restrict_to_selection(baseline, selected={"ours"}, declared={"ours", "other_shards"})
    problems, gains = td.compare_to_baseline(_now(ours=1), restricted)
    assert problems == ["  removed: mutation DISAPPEARED (baseline killed 3)"], problems
    assert gains == [], gains


def test_a_shard_cannot_write_the_baseline(td, monkeypatch, capsys):
    """A shard runs 1/N of the mutations; a baseline written from it silently drops the rest."""
    code = _drive_main(td, monkeypatch, ["--shard", "1/5", "--write-baseline", "x.json"], [])
    assert code == 2, f"--shard with --write-baseline was not refused at argument parsing (exit {code})"
    err = capsys.readouterr().err
    # The refusal's own words: an unknown `--shard` also exits 2, and its usage text names --write-baseline.
    assert "a shard runs 1/N" in err, f"exit 2, but not the shard refusal:\n{err}"


def test_a_shard_run_checks_its_slice_through_main_and_still_reports_a_deleted_mutation(
    td, monkeypatch, tmp_path, capsys
):
    """The path the workflow takes, `--shard K/N --check-baseline`, driven through `main()`.

    The function-level test above pins `restrict_to_selection`; this pins the call site. Review of
    #2396 planted three defects that left every other test green: the restriction skipped for
    `--shard`, `--shard` ignored so every shard ran every mutation, and the declared set taken from
    the baseline, which makes a mutation deleted from `MUTATIONS` vanish from every shard.
    """
    names = [m.name for m in td.MUTATIONS]
    mine = [m.name for m in td.select_shard(td.MUTATIONS, 1, 2)]
    baseline = tmp_path / "discrimination_baseline.json"
    matrix = tmp_path / "discrimination_killmatrix.json"
    rows = {n: {"owner": "x", "status": "ok", "kill_count": 1} for n in [*names, "deleted_from_the_code"]}
    baseline.write_text(json.dumps({"mutations": rows}))
    matrix.write_text(json.dumps({"mutations": {n: {"status": "ok", "killed": [f"tests/a.py::t_{n}"]} for n in names}}))
    applied = []
    runs = [td.Run(collected=10)] + [td.Run(failed={f"tests/a.py::t_{n}"}, returncode=1, collected=10) for n in mine]
    code = _drive_main(td, monkeypatch, ["--shard", "1/2", "--check-baseline", str(baseline)], runs, applied)
    out = capsys.readouterr().out

    assert applied == mine, f"shard 1/2 ran {applied}, not its slice {mine}"
    assert code == 1, f"a mutation deleted from MUTATIONS passed the shard (exit {code})\n{out[-800:]}"
    reported = out.split("Discrimination baseline mismatch:\n", 1)[-1].split("\n\n", 1)[0].splitlines()
    assert reported == ["  deleted_from_the_code: mutation DISAPPEARED (baseline killed 1)"], (
        f"the shard should report the deleted mutation and nothing from the other slice:\n{out[-1500:]}"
    )


def test_an_unknown_only_name_is_refused_not_dropped(td, monkeypatch, capsys):
    """`--only real --only typo` used to drop the typo and, with a subset now checked on its own,
    pass green over one mutation."""
    code = _drive_main(td, monkeypatch, ["--only", td.MUTATIONS[0].name, "--only", "no_such_mutation"], [])
    assert code == 2, f"an unknown --only name was not refused at argument parsing (exit {code})"
    assert "no_such_mutation" in capsys.readouterr().err


def test_write_baseline_does_not_need_the_reference_it_is_about_to_replace(td, monkeypatch, tmp_path):
    """`--write-baseline` exits before the check, so the reference is not loaded first: with it absent,
    the run records rather than refusing at start."""
    name = td.MUTATIONS[0].name
    written = tmp_path / "new_baseline.json"
    code = _drive_main(
        td,
        monkeypatch,
        ["--only", name, "--check-baseline", str(tmp_path / "absent" / "b.json"), "--write-baseline", str(written)],
        [td.Run(collected=10), td.Run(failed={"tests/a.py::t"}, returncode=1, collected=10)],
    )
    assert code == 0, f"--write-baseline with an absent reference exited {code} instead of recording"
    assert name in json.loads(written.read_text())["mutations"], "the baseline was not written"
