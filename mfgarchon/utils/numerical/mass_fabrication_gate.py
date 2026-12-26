"""One owner for "would clipping this density fabricate mass?"

A clip to zero followed by a rescaling to the total before it makes a solve that has failed look like a healthy one: the
result is finite, non-negative and conserves mass exactly, and all three are the repair's doing.

## What is tested

The mass the clip would create, relative to the mass present:

    fabricated = |sum of negatives| / sum of positives

It is not ``min(density)``, the returned total or whether a warning was emitted, since the repair puts those right.

The definition has this one owner. The threshold belongs to the scheme, whose discretisation error it has to clear, as a
solver's tolerance does. The default lies between round-off and a scheme that has failed, so it suits a scheme whose
negatives are one or the other. The network graph scheme's fraction runs from one to the other without a gap, and no value
separates its honest solves from its broken ones, so it passes its own (`fp_network.py`, `_MAX_NETWORK_CLIP_FABRICATION`;
#1758). Measure a scheme before it takes the default.

## What this cannot see

- **A passing gate does not certify a solve.** It rules out a step that repairs a sign violation large enough to matter. A
  solve that diverges with a positive density passes, and what stops that one is another invariant, not a stricter
  threshold.
- **The fraction is taken per step,** so refining the timestep shrinks what one step can fabricate. Where the spatial
  operator is the problem, a finer step can silence the gate while the answer gets worse. This was seen on GFDM. It is not
  shown for the other schemes.

## Weights

On a uniform quadrature the cell measure cancels in the fraction. On any other, such as a weak form's mass matrix, it does
not, and leaving the weights out measures another quantity than the solver's own mass. So ``weights=None`` says that the
quadrature is uniform. What decides it is the sum the caller itself compares to see whether mass changed, and not the
scheme's name.

## Not for input validation

A non-finite or negative initial density is the caller's error, and is refused where the problem is built, with a message
of its own. This gate is for a time step, and its message blames one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from mfgarchon.utils.numerical.quadrature import integrate_on_weights

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

__all__ = [
    "MAX_CLIP_MASS_FABRICATION",
    "clip_nonnegative_or_raise",
    "leave_out_or_raise",
    "mass_fabricated_by_clip",
    "negative_density_report",
    "refuse_what_a_flux_takes_negative",
]

# The largest fraction of the present mass a non-negativity clip may create before the solve is stopped. Round-off is
# ~1e-15; a failed scheme is O(1).
MAX_CLIP_MASS_FABRICATION = 1e-8


def _part_mass(part: NDArray[np.floating], where: NDArray[np.bool_], weights: NDArray[np.floating] | None) -> float:
    """The mass of ``part`` on the nodes ``where`` selects, on the caller's measure: the plain sum over those nodes for a
    uniform quadrature (``weights=None``), else the integral on ``weights`` through its one sum.
    `mass_fabricated_by_clip` and `refuse_what_a_flux_takes_negative` both measure with it, so the second's ``s0 <=
    threshold`` is the gate's own."""
    if weights is None:
        return float(part[where].sum())
    return float(integrate_on_weights(np.where(where, part, 0.0), np.asarray(weights)))


def mass_fabricated_by_clip(
    density: NDArray[np.floating],
    *,
    weights: NDArray[np.floating] | None = None,
) -> float:
    """Fraction of the present mass that clipping ``density`` to zero would create.

    Returns 0.0 when nothing is negative, and ``inf`` when there is no positive mass to
    measure against -- a density that is entirely non-positive is not a small error.
    """
    negatives = density < 0
    if not negatives.any():
        return 0.0
    if weights is not None and np.asarray(weights).shape != density.shape:
        raise ValueError(f"weights shape {np.asarray(weights).shape} does not match density shape {density.shape}")
    negative_mass = _part_mass(-density, negatives, weights)
    positive_mass = _part_mass(density, density > 0, weights)
    if positive_mass <= 0:
        return float("inf")
    return negative_mass / positive_mass


def negative_density_report(
    density: NDArray[np.floating],
    *,
    weights: NDArray[np.floating] | None = None,
) -> dict[str, Any]:
    """The negative part of ``density``, one row per time level, for a solver that keeps it.

    ``fraction`` is `mass_fabricated_by_clip` of each level, the negative part against that level's positive part. Nothing
    is added to the mass, so ``cumulative``, the sum of those fractions, is a size and not an injection. ``minimum`` is
    beside it because on weights that go negative, such as P2 on tetrahedra, a fraction is not a mass, so ``largest`` is
    by magnitude. A NaN does not hide what else a level holds: each reads the rest, and a level that is all NaN has a
    ``minimum`` of NaN and a ``fraction`` of 0, so a report can hold no negative while the density holds NaN.
    """
    levels = np.atleast_2d(np.asarray(density, dtype=float))
    fraction = [mass_fabricated_by_clip(level, weights=weights) for level in levels]
    minimum = [
        float(np.min(level[~np.isnan(level)])) if not np.isnan(level).all() else float("nan") for level in levels
    ]
    magnitude = np.abs(np.array(fraction))
    largest_level = 0 if np.isnan(magnitude).all() else int(np.nanargmax(magnitude))
    lowest_level = 0 if np.isnan(minimum).all() else int(np.nanargmin(minimum))
    return {
        "fraction": fraction,
        "minimum": minimum,
        "cumulative": float(np.nansum(fraction)),
        "largest": float(magnitude[largest_level]),
        "largest_level": largest_level,
        "lowest": minimum[lowest_level],
        "lowest_level": lowest_level,
        "levels_negative": sum(1 for value in minimum if value < 0.0),
        "levels": len(minimum),
    }


def clip_nonnegative_or_raise(
    density: NDArray[np.floating],
    *,
    context: str,
    remedy: str,
    weights: NDArray[np.floating] | None = None,
    threshold: float = MAX_CLIP_MASS_FABRICATION,
) -> NDArray[np.floating]:
    """Clip round-off negatives to zero, or stop the solve if the clip would matter.

    Args:
        density: the array about to be clipped.
        context: where this happened, in the caller's own terms -- scheme, timestep,
            whichever coordinates make the message actionable. It is quoted verbatim.
        remedy: what the caller should change. A diagnostic that names a defect without
            naming a next step gets read as noise.
        weights: the quadrature the caller's own mass functional uses. ``None`` says that the quadrature is uniform;
            see the module docstring.
        threshold: fraction of present mass the clip may create.

    Returns:
        The clipped array. **Not renormalised**: restoring the pre-clip total would hide what the clip added.
        Absorbing or source boundaries change mass legitimately and are the BC layer's business, not this function's.
    """
    fabricated = mass_fabricated_by_clip(density, weights=weights)
    if fabricated > threshold:
        raise ValueError(
            f"{context}: density went to {float(np.min(density)):.3e}. Clipping it to zero "
            f"would fabricate {fabricated:.3%} (fraction {fabricated:.3e}, threshold {threshold:.0e}) of the total "
            f"mass, so the solve is stopped rather than reporting a conserved density it did not compute. {remedy}"
        )
    return np.maximum(density, 0.0)


def refuse_what_a_flux_takes_negative(
    m0: NDArray[np.floating],
    m_q: NDArray[np.floating],
    *,
    context: str,
    time: float | None,
    unit: str,
    locate: Callable[[int], str],
    remedy: str,
    remedy_past_gate: str,
    weights: NDArray[np.floating] | None = None,
    threshold: float = MAX_CLIP_MASS_FABRICATION,
) -> NDArray[np.floating]:
    """A step with a prescribed flux, ``m0 + m_q``, or its refusal where the flux takes the density negative, past this
    gate, by mass that the flux decides (#2581, B-3). It refuses whether or not the caller clips.

    The step is linear in its right-hand side, so ``m0`` is the step without the flux and ``m_q`` the flux's own part.
    With ``F`` the mass of the negatives the flux alone makes (at the nodes ``m0`` leaves non-negative), ``D`` the depth
    it adds at ``m0``'s negative nodes (``sum over m0_i < 0 of w_i max(-m_q_i, 0)``, none netted against a node the
    flux fills), ``s0`` and ``s_step`` this gate's fraction of ``m0`` and of ``m0 + m_q``, the step is refused when

    1. ``F / pos(m0 + m_q) > threshold``, whatever the rest of the step does: the flux alone takes those nodes
       negative; round-off within the gate goes on to the caller; or
    2. ``s0 <= threshold`` and either (a) ``s0 + D / pos(m0 + m_q) > threshold``: the flux deepens the step's own
       negatives; or (b) ``s_step > threshold``: the step with the flux fails the gate itself, as a flux that drains the
       positive mass makes it, F, D and the step's own negatives counted together.

    Neither refuses a step with no negative (``s_step = 0`` leaves ``F = D = 0``). ``F`` and ``D`` are measured on the
    step that holds them, a zero ``F`` or ``D`` as 0 and any other on a step with no positive mass as infinite;
    ``pos(m0)`` enters only through ``s0``, which decides whether (2) applies. ``F`` is not added to (2a); ``s_step``
    counts it with the step's other negatives. So neither depends on how little mass the step without the flux holds:
    an inflow's round-off negatives in a nearly empty domain are measured against the mass the inflow brings.
    Otherwise a step whose own negatives are past the threshold is the scheme's, and the caller decides the step with
    the flux as it decides any step: FP-FDM's gate refuses it, and a weak-form FP solver keeps it and reports it.
    ``weights`` are the caller's measure of mass, so that ``s0 <= threshold`` holds on it.
    ``remedy`` follows a refusal; ``remedy_past_gate`` follows clause (1)'s when the step without the flux is itself
    past the gate, where the caller, not the flux, decides what a change of this step's q does. The state the step
    starts from holds what the flux did on the earlier steps. This function does not change the step.
    """
    step = m0 + m_q
    step_positive = _part_mass(step, step > 0, weights)
    own = mass_fabricated_by_clip(m0, weights=weights)
    taken = (step < 0) & (m0 >= 0)
    made = _part_mass(-step, taken, weights) if np.any(taken) else 0.0
    alone = 0.0 if made == 0 else (made / step_positive if step_positive > 0 else float("inf"))
    if alone > threshold:
        worst = int(np.argmin(np.where(taken, step, np.inf)))
        if own > threshold:
            tail = (
                f" The step without the flux is itself negative by {own:.3e} of the step's mass, past the threshold "
                f"{threshold:.0e}: the scheme's own step from this state does that before this step's flux is added. "
                f"{remedy_past_gate}"
            )
        else:
            tail = f" {remedy}"
        raise ValueError(
            f"{context}: the prescribed flux's part of the step would take the density negative at {int(taken.sum())} "
            f"{unit}(s) in the step to t={time}, the most at {locate(worst)} (m = {step[worst]:.3e}), where the step "
            f"without it is non-negative ({m0[worst]:.3e} there). It takes the density negative by {alone:.3e} of the "
            f"step's mass, past the threshold {threshold:.0e}, which the flux alone decides, so the step is refused "
            f"(#2581, user rulings 2026-10-09 and 2026-10-30, B-3).{tail}"
        )
    if own <= threshold:
        deepened = _part_mass(np.maximum(-m_q, 0.0), m0 < 0, weights)
        added = 0.0 if deepened == 0 else (deepened / step_positive if step_positive > 0 else float("inf"))
        if own + added > threshold:
            raise ValueError(
                f"{context}: in the step to t={time}, the step without the prescribed flux is negative by {own:.3e} of "
                f"the mass, within the threshold {threshold:.0e}, and the flux's part takes the density negative by "
                f"{added:.3e} more, past it. The flux decides, so the step is refused (#2581, user rulings 2026-10-09 "
                f"and 2026-10-30, B-3). {remedy}"
            )
        clipped = mass_fabricated_by_clip(step, weights=weights)
        if clipped > threshold:
            raise ValueError(
                f"{context}: in the step to t={time}, the step without the prescribed flux is negative by {own:.3e} of "
                f"the mass, within the threshold {threshold:.0e}, and the step with it by {clipped:.3e}, past it. The "
                f"flux decides, so the step is refused (#2581, user rulings 2026-10-09 and 2026-10-30, B-3). {remedy}"
            )
    return step


def leave_out_or_raise(
    probs: NDArray[np.floating],
    blocked: NDArray[np.bool_],
    *,
    context: str,
    why: str,
    remedy: str,
    threshold: float = MAX_CLIP_MASS_FABRICATION,
) -> NDArray[np.floating]:
    """The non-negative weights ``probs`` with the ``blocked`` entries left out and the rest renormalised to sum to 1,
    or a refusal when the blocked share of the total is more than a clip may change the caller's measure.

    The counterpart of `clip_nonnegative_or_raise` for mass the library cannot place rather than mass a clip would
    create: the same threshold, compared the same way, and a message of the same shape -- the share, why it cannot be
    kept, and the caller's choices. At or below the threshold the mass is left out silently, as a clip of that size
    is. The callers compute ``blocked`` only; leaving out and renormalising are here.
    """
    total = float(probs.sum())
    fraction = float(probs[blocked].sum()) / total if total > 0 else float("inf")
    if fraction > threshold:
        raise ValueError(
            f"{context}: {why} Leaving it out would drop a fraction {fraction:.3e} of the total mass (threshold "
            f"{threshold:.0e}), so the solve is stopped rather than run on a measure the caller did not give. The "
            f"total is the net sum, so a negative entry lowers it and raises this fraction: a density must also be "
            f"non-negative. {remedy}"
        )
    kept = np.where(blocked, 0.0, probs)
    return kept / kept.sum()
