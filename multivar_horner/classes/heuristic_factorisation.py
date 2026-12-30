"""heuristic (greedy) search for a good factorisation"""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from multivar_horner.classes.factorisation_data import (
    FactorisedNode,
    Monomial,
    MonomialFactor,
    Node,
    PolynomialNode,
    ScalarFactor,
)
from multivar_horner.classes.factorisation_processing import create_polynomial_node

type _Exponents = tuple[tuple[int, ...], ...]
type _Candidate = tuple[ScalarFactor, int, int]  # (factor, count, immediate_savings)


@dataclass(frozen=True, slots=True)
class _ExpandTask:
    exponents: _Exponents
    idxs: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _AssembleTask:
    factor: ScalarFactor
    has_remainder: bool


def find_heuristic_factorisation(exponents: np.ndarray) -> Node:
    """finds a good factorisation by keeping the best of three greedy strategies

    Tries:
    1. iteratively factoring out the most commonly used factor,
    2. iteratively factoring out the factor with the highest immediate multiplication savings, and
    3. a factor-reuse-aware variant of savings-greedy that rewards already-used scalar factors.

    Compares the three trees by exact deduplicated multiplication count (``count_tree_ops``)
    and returns the cheapest one (ties keep the earlier strategy).

    Args:
        exponents: the exponents of all monomials with shape (num_monomials, dim)
    """
    best_tree = _factorise(exponents, np.arange(len(exponents)))
    if (
        len(exponents) <= 1
        or exponents.shape[1] == 0
        or int(np.count_nonzero(exponents, axis=0).max()) < 2
    ):
        return best_tree

    exp_tuples: _Exponents = tuple(map(tuple, exponents.tolist()))
    root_candidates = _candidate_factors(exp_tuples)
    if not root_candidates:
        return best_tree

    idxs = tuple(range(len(exp_tuples)))
    best_ops = count_tree_ops(best_tree)
    for reuse_aware in (False, True):
        candidate_tree = _build_greedy(
            exp_tuples,
            idxs,
            reuse_aware=reuse_aware,
            root_candidates=root_candidates,
        )
        candidate_ops = count_tree_ops(candidate_tree)
        if candidate_ops < best_ops:
            best_tree = candidate_tree
            best_ops = candidate_ops
    return best_tree


def count_tree_ops(tree: Node) -> int:
    """Counts the exact number of multiplications required to evaluate ``tree``.

    Matches the ``num_ops`` attribute of ``HornerMultivarPolynomial``: every unique
    scalar factor :math:`x_d^e` counts as ``e - 1`` multiplications, every unique
    monomial factor of ``k`` scalar factors counts as ``k - 1`` multiplications, and
    every tree multiplication (internal node or non-constant leaf monomial) counts as 1.
    """
    scalars: set[ScalarFactor] = set()
    monomials: set[MonomialFactor] = set()
    tree_mults = 0
    stack: list[Node] = [tree]
    while stack:
        node = stack.pop()
        if isinstance(node, FactorisedNode):
            tree_mults += 1
            scalars.add(node.factor)
            stack.append(node.factorised)
            if node.remainder is not None:
                stack.append(node.remainder)
        else:
            for monomial in node.monomials:
                factor = monomial.factor
                if factor is not None:
                    tree_mults += 1
                    if isinstance(factor, MonomialFactor):
                        monomials.add(factor)
                        scalars.update(factor.scalar_factors)
                    else:
                        scalars.add(factor)
    num_exp_ops = sum(scalar.exponent - 1 for scalar in scalars)
    num_mon_ops = sum(len(monomial.scalar_factors) - 1 for monomial in monomials)
    return num_exp_ops + num_mon_ops + tree_mults


def choose_most_common_factor(exponents: np.ndarray) -> tuple[int, int] | None:
    """
    Returns:
        the dimension and the exponent of the scalar factor which is contained in the most monomials
        or None if there is nothing to factorise
        NOTE: the lowest dimension is being picked if multiple factors are equally common
    """
    if len(exponents) <= 1:
        return None
    # the smallest exponent of a variable is contained in all monomials depending on this variable
    # -> no other exponent of the same variable can be more common
    usage = np.count_nonzero(exponents, axis=0)
    dim = int(np.argmax(usage))  # the first maximum
    if usage[dim] == 0:
        return None
    exponents_dim = exponents[:, dim]
    return dim, int(exponents_dim[exponents_dim > 0].min())


def _factorise(exponents: np.ndarray, coefficient_idxs: np.ndarray) -> Node:
    option = choose_most_common_factor(exponents)
    if option is None:
        return create_polynomial_node(exponents, coefficient_idxs)

    dim, exponent = option
    contains_factor = exponents[:, dim] >= exponent
    # NOTE: indexing with a mask creates a copy
    factorised_exponents = exponents[contains_factor]
    factorised_exponents[:, dim] -= exponent
    remaining = ~contains_factor
    return FactorisedNode(
        factor=ScalarFactor(dim, exponent),
        factorised=_factorise(factorised_exponents, coefficient_idxs[contains_factor]),
        remainder=(
            _factorise(exponents[remaining], coefficient_idxs[remaining])
            if remaining.any()
            else None
        ),
    )


def _candidate_factors(exponents: _Exponents) -> list[_Candidate]:
    """Returns ``(factor, count, savings)`` for each scalar factor in at least two monomials."""
    if len(exponents) <= 1:
        return []
    candidates: list[_Candidate] = []
    num_dims = len(exponents[0])
    for dim in range(num_dims):
        counts = Counter(m[dim] for m in exponents if m[dim] > 0)
        if not counts:
            continue
        running = 0
        for exp in sorted(counts, reverse=True):
            running += counts[exp]
            if running >= 2:
                candidates.append(
                    (ScalarFactor(dim, exp), running, (running - 1) * exp)
                )
    return candidates


def _factor_out(
    factor: ScalarFactor, exponents: _Exponents, idxs: tuple[int, ...]
) -> tuple[_Exponents, tuple[int, ...], _Exponents, tuple[int, ...]]:
    dim, exp = factor.dimension, factor.exponent
    f_exp: list[tuple[int, ...]] = []
    f_idx: list[int] = []
    r_exp: list[tuple[int, ...]] = []
    r_idx: list[int] = []
    for monomial, idx in zip(exponents, idxs):
        if monomial[dim] >= exp:
            f_exp.append((*monomial[:dim], monomial[dim] - exp, *monomial[dim + 1 :]))
            f_idx.append(idx)
        else:
            r_exp.append(monomial)
            r_idx.append(idx)
    return tuple(f_exp), tuple(f_idx), tuple(r_exp), tuple(r_idx)


def _make_leaf(exponents: _Exponents, idxs: tuple[int, ...]) -> PolynomialNode:
    # Mirrors create_polynomial_node directly on tuples to avoid np.ndarray round-trips.
    monomials: list[Monomial] = []
    for idx, exp_vec in zip(idxs, exponents):
        scalars = tuple(
            ScalarFactor(dim, exp) for dim, exp in enumerate(exp_vec) if exp > 0
        )
        if not scalars:
            monomials.append(Monomial(idx, None))
        elif len(scalars) == 1:
            monomials.append(Monomial(idx, scalars[0]))
        else:
            monomials.append(Monomial(idx, MonomialFactor(scalars)))
    return PolynomialNode(tuple(monomials))


def _build_greedy(
    exponents: _Exponents,
    idxs: tuple[int, ...],
    *,
    reuse_aware: bool = False,
    root_candidates: list[_Candidate] | None = None,
) -> Node:
    """Builds a factorisation tree iteratively by greedy multiplication savings."""
    existing_scalars: set[ScalarFactor] = set()
    work: list[_ExpandTask | _AssembleTask] = [_ExpandTask(exponents, idxs)]
    results: list[Node] = []
    is_root = True

    while work:
        task = work.pop()
        if isinstance(task, _AssembleTask):
            remainder = results.pop() if task.has_remainder else None
            factorised = results.pop()
            results.append(FactorisedNode(task.factor, factorised, remainder))
            continue

        if is_root and root_candidates is not None:
            candidates = root_candidates
        else:
            candidates = _candidate_factors(task.exponents)
        is_root = False
        if not candidates:
            results.append(_make_leaf(task.exponents, task.idxs))
            continue

        if reuse_aware:
            chosen = max(
                candidates,
                key=lambda c: (
                    c[2] + ((c[0].exponent - 1) if c[0] in existing_scalars else 0),
                    c[1],
                    -c[0].dimension,
                ),
            )[0]
            existing_scalars.add(chosen)
        else:
            chosen = max(candidates, key=lambda c: (c[2], c[1], -c[0].dimension))[0]

        f_exp, f_idx, r_exp, r_idx = _factor_out(chosen, task.exponents, task.idxs)
        work.append(_AssembleTask(chosen, bool(r_exp)))
        if r_exp:
            work.append(_ExpandTask(r_exp, r_idx))
        work.append(_ExpandTask(f_exp, f_idx))

    return results[0]


def _build_savings_greedy(exponents: _Exponents, idxs: tuple[int, ...]) -> Node:
    return _build_greedy(exponents, idxs, reuse_aware=False)


def _build_factor_aware_greedy(exponents: _Exponents, idxs: tuple[int, ...]) -> Node:
    return _build_greedy(exponents, idxs, reuse_aware=True)
