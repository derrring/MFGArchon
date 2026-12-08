"""What the structural guards share: walking one scope of an AST, planting rivals in a copy of the tree, and the shapes
of a norm.

A structural guard scans `mfgarchon/` for a rival to an owner, and proves its rules can fire by planting a rival in a
copy of the tree and scanning that (audit session ruling, 2026-10-09, #2512 comment 6073690080). The C1 guard
(`test_c1_change_has_one_owner_2512.py`), row B3's (`test_fp_reads_the_shared_bc_through_its_owner_2512.py`) and
#2566's (`test_norm_of_a_convergence_quantity_has_one_owner_2566.py`) import from here.

**The shapes of a norm** (`norm_shape`) are one predicate, which #2566's census and both norm guards read (#2566 plan
v2.1, section 6): #2566's guard takes every operand, and C1's takes a difference.
"""

from __future__ import annotations

import ast
import re
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

REPO = Path(__file__).resolve().parents[1]
ALG = Path("mfgarchon") / "alg"
#: Every node that opens a scope of its own.
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def name_of(node: ast.AST) -> str | None:
    """The name a ``Name`` or ``Attribute`` ends in, else None."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def own_nodes(scope: ast.AST) -> Iterator[ast.AST]:
    """The nodes of ``scope`` itself: a nested function or lambda is its own scope and is not entered."""
    stack = list(ast.iter_child_nodes(scope))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, FUNCTIONS):
            stack.extend(ast.iter_child_nodes(node))


def copy_alg(tmp_path_factory, label: str) -> Path:
    """A copy of `mfgarchon/alg` under a fresh temporary root, to plant rivals in."""
    root = tmp_path_factory.mktemp(label)
    shutil.copytree(REPO / ALG, root / ALG)
    return root


def planted_scan(
    scan: Callable[[Path], tuple[list[str], list[str]]],
    root: Path,
    target: Path,
    planted: str,
    anchor: str | None = None,
) -> list[str]:
    """Plant ``planted`` in ``target`` under ``root``, before ``anchor`` or at the end, return ``scan``'s
    sites for ``root``, and restore ``target`` (or remove it, if the plant created it)."""
    original = target.read_text() if target.exists() else None
    try:
        if anchor is None:
            target.write_text((original + "\n\n" if original else "") + planted)
        else:
            assert original is not None, anchor
            assert original.count(anchor) == 1, anchor
            target.write_text(original.replace(anchor, planted + anchor))
        return scan(root)[1]
    finally:
        if original is None:
            target.unlink(missing_ok=True)
        else:
            target.write_text(original)


# ---------------------------------------------------------------------------------------------------------------------
# The shapes of a norm (#2566)
# ---------------------------------------------------------------------------------------------------------------------

#: A name a spacing, a cell volume or a quadrature weight goes by: a factor that makes a sum an integral.
SPACING = re.compile(
    r"^(dx|dt|dy|dz|dV|dv|dA|dh|h|hx|ht|Dx|Dt|delta_x|delta_t|spacing|grid_spacing|cell_volume|cell_vol|volume|vol|"
    r"weights?|w|quad_weights|quadrature_weights|mass_weights|measure_weights|areas?|cell_areas?|lengths?)$|"
    r"(^|_)(dx|dt|dV|spacing|weights?|volumes?|areas?)($|_)",
    re.IGNORECASE,
)
_ABS = frozenset({"abs", "absolute", "fabs"})
_SUMS = frozenset({"sum", "nansum", "mean", "nanmean"})
_MAXES = frozenset({"max", "amax", "nanmax"})
_INNER = frozenset({"dot", "vdot", "inner"})
_QUADRATURE = frozenset({"trapz", "trapezoid", "simpson", "simps", "cumulative_trapezoid", "cumtrapz"})
#: A distance from an optimal-transport library: POT's ``ot.wasserstein_1d``, ``ot.emd2``, ``ot.sinkhorn2``.
_TRANSPORT = re.compile(r"(^|\.)(wasserstein\w*|emd2?|sinkhorn2?|sliced_wasserstein\w*)$")


def dotted(node: ast.AST) -> str:
    """A call target spelled out: ``np.linalg.norm``, ``self.integrate``, ``integrates[]``."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{dotted(node.value)}.{node.attr}"
    if isinstance(node, ast.Call):
        return f"{dotted(node.func)}()"
    if isinstance(node, ast.Subscript):
        return f"{dotted(node.value)}[]"
    return type(node).__name__


def _called(node: ast.AST, names: frozenset[str]) -> bool:
    return isinstance(node, ast.Call) and name_of(node.func) in names


def is_spacing(node: ast.AST) -> bool:
    """A spacing-named value, a product or a square root of one, or a call that returns weights or a volume."""
    if isinstance(node, (ast.Name, ast.Attribute)):
        return bool(SPACING.search(name_of(node) or ""))
    if isinstance(node, ast.Call):
        if name_of(node.func) in {"sqrt", "prod"} and node.args:
            return any(is_spacing(a) for a in node.args) or any(is_spacing(n) for n in ast.walk(node.args[0]))
        return bool(re.search(r"spacing|weights|volume", dotted(node.func), re.IGNORECASE))
    if isinstance(node, ast.BinOp):
        return is_spacing(node.left) or is_spacing(node.right)
    if isinstance(node, ast.Subscript):
        return is_spacing(node.value)
    return False


def _reduced(call: ast.Call) -> list[ast.AST]:
    """What a reduction may reduce: its first argument, and the receiver of a method (``x.sum(0)``)."""
    return [*call.args[:1], *([call.func.value] if isinstance(call.func, ast.Attribute) else [])]


def _is_sum(node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        return name_of(node.func) in {"sum", "nansum", "dot", "vdot", "einsum", "inner"}
    return isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult)


def _core(node: ast.AST) -> ast.AST:
    """The field a reduction measures: through ``abs``, ``square``, a power of 2 and a spacing factor."""
    while True:
        if _called(node, _ABS | {"square", "real", "float"}) and node.args:
            node = node.args[0]
        elif isinstance(node, ast.BinOp) and (
            isinstance(node.op, ast.Pow) or (isinstance(node.op, ast.Mult) and is_spacing(node.right))
        ):
            node = node.left
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult) and is_spacing(node.left):
            node = node.right
        else:
            return node


def same_operand(operand: Callable[[ast.AST], bool]) -> Callable[[ast.AST, ast.AST], bool]:
    """The default pairing: a product of a value with itself, the value accepted by ``operand``."""
    return lambda a, b: ast.dump(a) == ast.dump(b) and operand(a)


def norm_shape(
    node: ast.AST,
    operand: Callable[[ast.AST], bool] = lambda _: True,
    pair: Callable[[ast.AST, ast.AST], bool] | None = None,
) -> str | None:
    """The shape of a norm, an integral or a distance that ``node`` computes of a field ``operand`` accepts, or None.

    ``pair`` decides a product of two values, ``a * b`` inside a sum or an inner product: by default the same value
    twice, accepted by ``operand``. The shapes, the first that matches:

    - ``norm``: a call named ``norm`` (``np.linalg.norm``, ``torch.norm``, an imported ``norm``);
    - ``max-abs``: ``max``, ``amax`` or ``nanmax`` of ``abs(x)``, or ``abs(x).max()``;
    - ``sum of squares``: ``sum``, ``nansum``, ``mean`` or ``nanmean`` of ``x**2``, a pair's product, ``square(x)``,
      or of one of these times any weight, as a call or a method;
    - ``sum of abs``: the same reductions of ``abs(x)``;
    - ``inner product``: ``a @ b``, ``dot``, ``vdot`` or ``inner`` of a pair;
    - ``sqrt``: a square root of a sum or mean of products, squares or ``abs``, or of any inner product, unless that
      sum is a shape itself;
    - ``sum times a spacing``: a sum of a product with a spacing-named factor, or a sum times one, unless that sum is a
      shape itself;
    - ``quadrature``: ``trapezoid``, ``trapz``, ``simpson`` and their kin;
    - ``transport distance``: a Wasserstein, EMD or Sinkhorn distance, from POT or a method, between two operands;
    - ``weighted accumulation``: ``acc += f * w`` with a spacing-named ``w``;
    - ``integral of abs or square``: a call of an ``integrate`` held as a name or an attribute, or of an element of a
      list named ``...integrates``, on ``abs(x)``, ``square(x)`` or ``x**2``.

    A shape is a selection by what is called, not a definition of a norm: a norm taken inside a callee it is handed,
    a ``getattr`` or a registry dispatch is not seen.
    """
    pair = pair or same_operand(operand)
    if isinstance(node, ast.AugAssign):
        v = node.value
        if (
            isinstance(node.op, ast.Add)
            and isinstance(v, ast.BinOp)
            and isinstance(v.op, ast.Mult)
            and (is_spacing(v.left) or is_spacing(v.right))
            and operand(_core(v))
        ):
            return "weighted accumulation"
        return None
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.MatMult) and pair(node.left, node.right):
            return "inner product"
        if isinstance(node.op, ast.Mult):
            for summed, factor in ((node.left, node.right), (node.right, node.left)):
                if _is_sum(summed) and is_spacing(factor) and norm_shape(summed, operand, pair) is None:
                    inner = _reduced(summed) if isinstance(summed, ast.Call) else [summed]
                    if any(operand(_core(x)) for x in inner):
                        return "sum times a spacing"
        return None
    if not isinstance(node, ast.Call):
        return None
    fn, args = name_of(node.func), node.args
    if fn == "norm" and args and operand(args[0]):
        return "norm"
    if fn in _MAXES and any(_called(x, _ABS) and x.args and operand(x.args[0]) for x in _reduced(node)):
        return "max-abs"
    if fn in _SUMS:
        if any(_squared(x, operand, pair) for x in _reduced(node)):
            return "sum of squares"
        if any(_called(x, _ABS) and x.args and operand(x.args[0]) for x in _reduced(node)):
            return "sum of abs"
    if fn in _INNER and len(args) == 2 and pair(args[0], args[1]):
        return "inner product"
    if fn == "sqrt" and args and _sqrt_of_a_sum(args[0], operand, pair):
        return "sqrt"
    if _is_sum(node) and args and isinstance(args[0], ast.BinOp) and isinstance(args[0].op, ast.Mult):
        product = args[0]
        if (is_spacing(product.left) or is_spacing(product.right)) and operand(_core(product)):
            return "sum times a spacing"
    if fn in _QUADRATURE and args and operand(_core(args[0])):
        return "quadrature"
    if _TRANSPORT.search(dotted(node.func)) and (
        dotted(node.func).split(".")[0] in {"ot", "self"} or ".ot." in dotted(node.func)
    ):
        if len(args) >= 2 and operand(args[0]) and operand(args[1]):
            return "transport distance"
    held = name_of(node.func.value) if isinstance(node.func, ast.Subscript) else None
    integral = fn == "integrate" or (held is not None and held.endswith("integrates"))
    if integral and args and (_called(args[0], _ABS | {"square"}) or _power_of_two(args[0])):
        inner = args[0].args[0] if isinstance(args[0], ast.Call) and args[0].args else _core(args[0])
        if operand(inner):
            return "integral of abs or square"
    return None


def _power_of_two(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Pow)
        and isinstance(node.right, ast.Constant)
        and node.right.value == 2
    )


def _squared(node: ast.AST, operand: Callable[[ast.AST], bool], pair: Callable[[ast.AST, ast.AST], bool]) -> bool:
    """``x**2``, a pair's product, or ``square(x)``, alone or times any weight."""
    if _power_of_two(node):
        return operand(node.left)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        if pair(node.left, node.right):
            return True
        return _squared(node.left, operand, pair) or _squared(node.right, operand, pair)
    return _called(node, frozenset({"square"})) and bool(node.args) and operand(node.args[0])


def _sqrt_of_a_sum(radicand: ast.AST, operand, pair) -> bool:
    """A square root's radicand, through ``abs``, ``float`` and ``real`` and a scalar factor: a sum or mean of
    products, squares or ``abs`` that is not a shape itself, or an inner product of any two values."""
    while _called(radicand, _ABS | {"float", "real"}) and radicand.args:
        radicand = radicand.args[0]
    if isinstance(radicand, ast.BinOp) and isinstance(radicand.op, ast.Mult):
        right = radicand.right
        radicand = right if _is_sum(right) or isinstance(right, ast.Call) else radicand.left
    if isinstance(radicand, ast.Call) and name_of(radicand.func) in _SUMS:
        if norm_shape(radicand, operand, pair) is not None:
            return False
        return any(
            (
                any(isinstance(x, ast.BinOp) and isinstance(x.op, (ast.Pow, ast.Mult)) for x in ast.walk(reduced))
                or _called(reduced, _ABS | {"square"})
            )
            and operand(_core(reduced))
            for reduced in _reduced(radicand)
        )
    if _called(radicand, _INNER) and radicand.args:
        return norm_shape(radicand, operand, pair) is None and operand(radicand.args[0])
    if isinstance(radicand, ast.BinOp) and isinstance(radicand.op, ast.MatMult):
        return norm_shape(radicand, operand, pair) is None and operand(radicand.left)
    return False
