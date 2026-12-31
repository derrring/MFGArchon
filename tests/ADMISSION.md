# Which tests are committed

This is § *Admission* of `AGENTS.md`, and binds as that file does.

**Checking a change and committing a test are two acts.** Every change to code is checked by a run that would fail if the
change were wrong, and the PR names it. Most such runs are not committed. A committed test is one that every later change
must pass, so before a stable version there are few (user ruling, 2026-09-10).

## What is committed

1. **An exact answer.** Each solver has one test against a solution computed without the library: a closed form, a manufactured
   solution, a conservation law. Its rows are the boundary conditions the solver accepts, in the dimensions where the code
   differs, and it checks the value and the order of convergence. The default solve has one more on a grid and one on a mesh,
   through `problem.solve()`.
2. **A wrong result without an error** that no exact answer above would show. One test per fact, at the place that owns the
   fact. The PR says which wrong change turns it red.
3. **A refusal** of an input that would otherwise be solved as another problem. It asserts the exception's class and the name
   of the input, not the message's wording. The refusals of one constructor are rows of one test.
4. **A known defect,** as a strict xfail that names its issue and the exception.
5. **A tool the gate runs.** One test that the tool still finds what it is for.
6. **The pickle layouts of released versions** (user ruling, 2026-12-11).

**A wrong result** is a value the chosen method does not give, an input ignored or read in another of its meanings, a NaN, a
seed without effect, a change to the caller's own data, or a budget that is not kept.

## What is not committed

- A test that passes when the library is wrong: both sides come from the same code, the bound is wider than the defect, or the
  input cannot show the property.
- An expected value copied from the library's own output.
- A check that code runs, returns finite numbers or has a shape. The capability matrix asks that question.
- An assertion on a message's wording, on which internal function was called, or on the text of the source.
- A second test of a fact that a kept test already guards.

## Adding, changing and deleting

- **Adding.** The PR says which of the six it is and where the expected value comes from. The review reads every added test and
  has one that is none of the six deleted.
- **A test that a change breaks** is corrected when only its set-up moved. When its expected value moved, the change is wrong
  until the PR shows that the result was meant to change. When it is none of the six, it is deleted.
- **Deleting** needs a reason, not a proof. For a module, write down the few facts its tests must guard, keep the best test of
  each, and delete the rest by file. Do not judge assertion by assertion. The PR lists the facts and the tests kept, not the
  tests deleted. References to a deleted name are corrected in the same PR.
- **The user decides** the deletion of a target of `scripts/oracle_pins.txt`, unless another target of the same row stays.
- **The number of tests is compared with `main`'s** by the gate (`scripts/check_test_count.py`), which prints the change. The
  third PR in a row that raises it goes to the user (user ruling, 2026-12-16).

## Where a test lives

`tests/unit` for one module or function, `tests/integration` for a coupled solve. Both run in the local gate and nightly.
`examples/` holds user workflows and no tests.
