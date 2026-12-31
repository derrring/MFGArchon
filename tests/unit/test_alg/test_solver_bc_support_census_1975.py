"""Which solvers declare their BC support. #1975 #1977

The reasoning, the history and the physics live in #1975.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil

import pytest

from mfgarchon.alg.base_solver import BaseNumericalSolver

# --------------------------------------------------------------------------------------
# Population
# --------------------------------------------------------------------------------------


def _population() -> dict[type, list[str]]:
    """Concrete `BaseNumericalSolver` subclasses -> every name they are bound under anywhere in
    `mfgarchon.alg`. `walk_packages` never yields the root, so `mfgarchon.alg` is imported
    explicitly.

    Deliberately no `cls.__module__ != module.__name__` filter: it hid the cross-module alias at
    `network_solvers/__init__.py` from the test written to catch that case (#1976 review)."""
    import mfgarchon.alg as alg_pkg

    found: dict[type, list[str]] = {}
    for mod_name in ["mfgarchon.alg"] + [
        m.name for m in pkgutil.walk_packages(alg_pkg.__path__, prefix="mfgarchon.alg.")
    ]:
        module = importlib.import_module(mod_name)
        for name, cls in inspect.getmembers(module, inspect.isclass):
            if not issubclass(cls, BaseNumericalSolver) or inspect.isabstract(cls):
                continue
            found.setdefault(cls, [])
            if name not in found[cls]:
                found[cls].append(name)
    # `names[0]` is the canonical name, and it must be `cls.__name__` rather than whichever
    # binding `inspect.getmembers` yields first: getmembers sorts alphabetically, so the alias
    # `HJBNetworkSolver` would otherwise displace `NetworkHJBSolver` as the row's identity.
    for cls, names in found.items():
        names.sort(key=lambda n: (n != cls.__name__, n))
    return found


_GATED = {
    # #1977: the FEM pair joined on 2026-08-17. Declaring was not enough -- the gate reads the
    # `supported_bc_types` property and had to be CALLED; both were added with the declaration.
    # Behavioural cover: tests/unit/test_alg/test_bc_gate_fires_behaviourally_1977.py
    # #2581: the FP pair (FDM's implicit step, FEM) declares FLUX, a prescribed mass flux. Behavioural cover:
    # tests/unit/test_alg/test_fp_flux_bc_2581.py, and test_flux_bc_class_check_2581.py for every other class.
    "FPFEMSolver": {"DIRICHLET", "NEUMANN", "NO_FLUX", "REFLECTING", "ROBIN", "FLUX"},
    "HJBFEMSolver": {"DIRICHLET", "NEUMANN", "NO_FLUX", "REFLECTING", "ROBIN"},
    "FPFDMSolver": {"DIRICHLET", "NEUMANN", "NO_FLUX", "FLUX"},
    "FPFVMSolver": {"NEUMANN", "NO_FLUX"},
    "FPParticleSolver": {"DIRICHLET", "NEUMANN", "NO_FLUX", "REFLECTING"},
    "FPSLSolver": {"NEUMANN", "NO_FLUX"},
    "HJBFDMSolver": {"DIRICHLET", "NEUMANN", "NO_FLUX"},
    "HJBGFDMSolver": {"DIRICHLET", "NEUMANN", "NO_FLUX", "ROBIN"},
    "HJBSemiLagrangianSolver": {"NEUMANN", "NO_FLUX"},
    # #2512 S4, 2026-10-07: the gate runs from WeakForm*Solver.__init__ -> get_boundary_conditions().
    # Behavioural cover: tests/unit/test_alg/test_meshless_galerkin_declares_bcs.py
    "MeshlessGalerkinFPSolver": {"DIRICHLET", "NEUMANN", "NO_FLUX", "REFLECTING"},
    "MeshlessGalerkinHJBSolver": {"DIRICHLET", "NEUMANN", "NO_FLUX", "REFLECTING"},
}

#: Declares nothing, so `BaseMFGSolver._validate_bc_support` (`mfgarchon/alg/base_solver.py`) no-ops on it. #1977.
_UNGATED = {
    "FPNetworkSolver",
    "NetworkHJBSolver",
    "NetworkPolicyIterationHJBSolver",
    "WeakFormFPSolver",
    "WeakFormHJBSolver",
}

#: Same class bound under more than one name. `NetworkFPSolver` is a second binding in the
#: defining module (`fp_network.py:588`); `HJBNetworkSolver` is a cross-module re-export alias
#: (`network_solvers/__init__.py`) that only becomes visible without a defining-module filter.
_ALIASES = {"FPNetworkSolver": ["NetworkFPSolver"], "NetworkHJBSolver": ["HJBNetworkSolver"]}

#: Do a solver's boundary job without being solver subclasses, so no predicate here reaches them.
#: Named, not discovered, and incomplete: other non-subclass classes branch on a BC type too.
#:
#: ~~"Apply BC segments"~~ [CORRECTED 2026-08-17] -- true of one of the three. `HJBHowardSolver`
#: reads `seg.bc_type` and branches on DIRICHLET (`_build_static`). `BoundaryHandler` probes
#: `segments` for truthiness only, to classify "mixed" (`create_bc_config`). `ImplicitHeatSolver`
#: forwards `bc` to `laplacian_operator` and otherwise mentions a segment
#: only inside a `__repr__` f-string (:293). The roster is right; the verb was not.
_NOT_REACHED = {
    "HJBHowardSolver": "mfgarchon.alg.numerical.hjb_solvers.hjb_howard",
    "ImplicitHeatSolver": "mfgarchon.alg.numerical.pde_solvers.implicit_heat",
    "BoundaryHandler": "mfgarchon.alg.numerical.gfdm_components.boundary_handler",
}


def test_the_population_is_exactly_the_two_sets():
    got = {names[0] for names in _population().values()}
    want = _GATED.keys() | _UNGATED
    assert got == want, f"added {sorted(got - want)}, removed {sorted(want - got)}"


def test_the_alias_bindings_are_unchanged():
    got = {names[0]: names[1:] for names in _population().values() if len(names) > 1}
    assert got == _ALIASES, f"alias bindings changed: {got}"


def test_no_solver_is_bound_under_a_name_the_census_does_not_know():
    known = _GATED.keys() | _UNGATED | {a for v in _ALIASES.values() for a in v}
    unknown = {n for names in _population().values() for n in names} - known
    assert not unknown, f"names not in any set: {sorted(unknown)}"


@pytest.mark.parametrize("solver", sorted(_GATED))
def test_each_gated_solver_declares_exactly_this(solver):
    cls = next(c for c, n in _population().items() if n[0] == solver)
    got = {t.name for t in cls._SUPPORTED_BC_TYPES}
    want = _GATED[solver]
    assert got == want, f"gained {sorted(got - want)}, lost {sorted(want - got)}"


def test_exactly_these_solvers_declare_nothing():
    ungated = {n[0] for c, n in _population().items() if getattr(c, "_SUPPORTED_BC_TYPES", None) is None}
    assert ungated == _UNGATED, f"newly silent {sorted(ungated - _UNGATED)}; now declaring {sorted(_UNGATED - ungated)}"


@pytest.mark.parametrize(("name", "module"), sorted(_NOT_REACHED.items()))
def test_the_named_unreached_classes_are_still_unreached(name, module):
    cls = getattr(importlib.import_module(module), name)
    assert not issubclass(cls, BaseNumericalSolver), f"{name} is now a solver subclass"


def test_the_gate_reaches_four_classes_this_file_does_not():
    """The population predicate is `BaseNumericalSolver`; `_validate_bc_support` and
    `honors_inhomogeneous_neumann` live on `BaseMFGSolver`, a strict superclass. An undisclosed
    population predicate is a scope claim, so the gap is computed rather than described."""
    from mfgarchon.alg.base_solver import BaseMFGSolver

    reached = set()
    for mod_name in ["mfgarchon.alg"] + [
        m.name
        for m in pkgutil.walk_packages(importlib.import_module("mfgarchon.alg").__path__, prefix="mfgarchon.alg.")
    ]:
        for _, cls in inspect.getmembers(importlib.import_module(mod_name), inspect.isclass):
            if issubclass(cls, BaseMFGSolver) and not inspect.isabstract(cls):
                reached.add(cls)
    outside = {c.__name__ for c in reached} - {n[0] for n in _population().values()}
    assert outside == {
        "PrimalDualMFGSolver",
        "SinkhornMFGSolver",
        "VariationalMFGSolver",
        "WassersteinMFGSolver",
    }, f"changed: {sorted(outside)}"
    assert all(getattr(c, "_SUPPORTED_BC_TYPES", None) is None for c in reached if c.__name__ in outside)


def test_the_permissive_default_is_claimed_by_inheritance():
    """`honors_inhomogeneous_neumann` defaults to True on `BaseMFGSolver`, so a solver that never
    mentions it claims to honour an inhomogeneous flux."""
    field = "honors_inhomogeneous_neumann"
    own, inherited = set(), {}
    for cls, names in _population().items():
        owner = next((k.__name__ for k in cls.__mro__ if field in k.__dict__), None)
        if owner is None:
            continue
        (own.add(names[0]) if owner == names[0] else inherited.setdefault(owner, set()).add(names[0]))
    assert own == {
        "FPFDMSolver",
        # Issue #2294: FPFEMSolver declares it False. `_build_advection` assembles div(v m) on the
        # volume basis with no facet term, so this weak form's natural condition is the total flux
        # J.n, not dm/dn -- the same distinction `_run` below is the external oracle for. It moved
        # from inherited to own, which is the direction #1975 exists to encourage: an inherited
        # default is invisible to a census, and this one was inherited True while the value was
        # being dropped.
        "FPFEMSolver",
        "FPFVMSolver",
        "FPParticleSolver",
        "FPSLSolver",
        # Issue #1936: the first HJB solver to state it, False. On no path does a Neumann value reach
        # every place it touches a wall, and with diffusion no path measured converged with g.
        "HJBSemiLagrangianSolver",
        # #2512 S4: both assemble no boundary load, and neumann_bc(value=0.7) solved identically to 0.0.
        "MeshlessGalerkinFPSolver",
        "MeshlessGalerkinHJBSolver",
    }
    # `FPSLSolver` was here as the parent of `FPSLAdjointSolver`, the one solver that inherited
    # this from a sibling rather than the base. #2343 removed that alias, so every remaining
    # inheritance is from `BaseMFGSolver` -- i.e. from the permissive default, which is exactly
    # the claim-by-nobody this test exists to keep visible.
    assert set(inherited) == {"BaseMFGSolver"}
    assert all(getattr(cls, field) is True for cls, n in _population().items() if n[0] in inherited["BaseMFGSolver"])


def test_no_solver_inherits_its_bc_declaration_from_a_sibling():
    """The other half of what `FPSLAdjointSolver` was the only instance of.

    That alias inherited TWO declarations from `FPSLSolver`: `honors_inhomogeneous_neumann`, which
    the test above covers, and `_SUPPORTED_BC_TYPES`, which nothing covered. #2343 recorded the loss
    for one field and not the other, so this closes it rather than leaving the pair half-pinned.

    Inheriting a BC-TYPE declaration from a sibling is the sharper case of the two: the value is a
    set of `BCType` members the parent chose for its own discretisation, and a subclass on a
    different wall treatment silently claims that set. `BaseMFGSolver` is the only legitimate owner
    a solver can inherit it from, and a non-base owner is a decision someone has to make on purpose.
    """
    field = "_SUPPORTED_BC_TYPES"
    own, inherited = set(), {}
    for cls, names in _population().items():
        owner = next((k.__name__ for k in cls.__mro__ if field in k.__dict__), None)
        if owner is None:
            continue
        (own.add(names[0]) if owner == names[0] else inherited.setdefault(owner, set()).add(names[0]))
    # Pinned to the exact set, not to truthiness, matching the idiom above. `<=` below is the right
    # assertion for the sibling property and is therefore NOT self-guarding the way the `==` two
    # functions up is: a `_population()` silently narrowed to only these owners leaves `inherited`
    # empty and the check green. This closes that path.
    assert own == {
        "FPFDMSolver",
        "FPFEMSolver",
        "FPFVMSolver",
        "FPParticleSolver",
        "FPSLSolver",
        "HJBFDMSolver",
        "HJBFEMSolver",
        "HJBGFDMSolver",
        "HJBSemiLagrangianSolver",
        "MeshlessGalerkinFPSolver",
        "MeshlessGalerkinHJBSolver",
    }, f"the set of solvers declaring their own supported BC types moved: {sorted(own)}"
    assert set(inherited) <= {"BaseMFGSolver"}, (
        f"a solver inherits {field} from a non-base parent: "
        f"{ {k: sorted(v) for k, v in inherited.items() if k != 'BaseMFGSolver'} }. Decide whether "
        f"that parent's BC set is the claim this solver means to make, then pin it here"
    )
