"""
K populations, each an `MFGProblem` of its own, coupled through their Hamiltonians.
"""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mfgarchon.core.mfg_problem import MFGProblem


@dataclass
class MultiPopulationProblem:
    """K single-population problems solved together by `MultiPopulationIterator`. It is a container, not an
    `MFGProblem`.

    Population k has its own Hamiltonian H_k, whose coupling may read every population's density: a coupling that
    declares ``cross_density`` receives them stacked. A population's own ``Model.coupling_cost`` reads its own
    density alone.

    Parameters
    ----------
    populations : list[MFGProblem]
        One problem per population. ``T`` and ``Nt`` are read from the first; that the others share them is not
        checked here.
    population_names : list[str] or None
        One name per population. None names them pop_0, pop_1, ...

    Examples
    --------
    >>> from mfgarchon import MFGProblem, Model
    >>> prob_A = MFGProblem(model=Model(hamiltonian=H_A), ...)
    >>> prob_B = MFGProblem(model=Model(hamiltonian=H_B), ...)
    >>> multi = MultiPopulationProblem(populations=[prob_A, prob_B], population_names=["commuters", "residents"])
    >>> multi.K
    2
    """

    populations: list[MFGProblem]
    population_names: list[str] | None = None
    _: KW_ONLY  # The fields below are keyword-only
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if len(self.populations) < 1:
            raise ValueError("At least one population required.")
        if self.population_names is None:
            self.population_names = [f"pop_{k}" for k in range(len(self.populations))]
        if len(self.population_names) != len(self.populations):
            raise ValueError(
                f"population_names length ({len(self.population_names)}) "
                f"must match populations length ({len(self.populations)})."
            )

    @property
    def K(self) -> int:
        """Number of populations."""
        return len(self.populations)

    @property
    def T(self) -> float:
        """Terminal time (from first population)."""
        return self.populations[0].T

    @property
    def Nt(self) -> int:
        """Number of time steps (from first population)."""
        return self.populations[0].Nt

    def get_population(self, k: int) -> MFGProblem:
        """The k-th population's MFGProblem."""
        return self.populations[k]
