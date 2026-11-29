"""Which route reads which of a problem's inputs (#3018).

A problem declares the inputs it holds that only one route reads, or that no route reads
(`MFGProblem._inputs_read_by_one_route`), from its state when a route is built. Every route reads that declaration at its
entry through `refuse_what_this_route_does_not_read`, so an input that would be dropped is refused by name, naming the
route that reads it, before anything is solved.
"""

from __future__ import annotations

from typing import Any


def refuse_what_this_route_does_not_read(problem: Any, route: str) -> None:
    """Refuse by name each input ``problem`` holds that ``route`` does not read (#3018).

    The problem's declaration maps each such input, as the user named it, to the one route that reads it or to None; it
    is read now, so an input set after the problem was built, or carried through pickling, is seen. An object that is not
    an `MFGProblem`, such as a test's stand-in, declares nothing.
    """
    from mfgarchon.core.mfg_problem import MFGProblem  # mfg_problem imports this module

    if not isinstance(problem, MFGProblem):
        return
    unread = {name: reader for name, reader in problem._inputs_read_by_one_route().items() if reader != route}
    if not unread:
        return
    named = ", ".join(
        f"{name} (read by {reader})" if reader else f"{name} (no route reads it, as #3018's census found)"
        for name, reader in unread.items()
    )
    readers = sorted({reader for reader in unread.values() if reader is not None})
    if readers and None in unread.values():
        advice = f"Solve it with {' or '.join(readers)}, and remove the inputs no route reads"
    elif readers:
        advice = f"Solve it with {' or '.join(readers)}"
    else:
        advice = "Remove them"
    raise NotImplementedError(
        f"{route} does not read {named}, which this {type(problem).__name__} holds: each would be dropped from the "
        f"solve. {advice} (#3018)."
    )
