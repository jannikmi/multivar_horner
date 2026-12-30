"""heuristic (greedy) search for a good factorisation"""

from collections import Counter, defaultdict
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

# coefficient index -> {dimension: positive exponent}, in dimension order
type _Terms = dict[int, dict[int, int]]


@dataclass(slots=True)
class _ExpandTask:
    """A subpolynomial indexed by both row and dimension.

    Each column maps a coefficient index to a positive power. Cache the best
    (savings, count, -dimension, power) per column until that column changes.
    """

    terms: _Terms
    columns: dict[int, dict[int, int]]
    ranks: dict[int, tuple[int, int, int, int]]
    changed: set[int]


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

    terms = _sparse_terms(exponents)
    best_ops = count_tree_ops(best_tree)
    for reuse_aware in (False, True):
        candidate_tree = _build_greedy(terms, reuse_aware=reuse_aware)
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


def _sparse_terms(exponents: np.ndarray) -> _Terms:
    """Keep the original coefficient and variable indices, including constant terms."""
    terms: _Terms = {i: {} for i in range(len(exponents))}
    # np.nonzero visits the entries in row-major order, including for strided inputs.
    rows, dims = np.nonzero(exponents)
    for row, dim, power in zip(
        rows.tolist(), dims.tolist(), exponents[rows, dims].tolist()
    ):
        terms[row][dim] = power
    return terms


def _expand(terms: _Terms) -> _ExpandTask:
    columns: dict[int, dict[int, int]] = defaultdict(dict)
    for idx, term in terms.items():
        for dim, power in term.items():
            columns[dim][idx] = power
    return _ExpandTask(terms, columns, {}, set(columns))


def _best_factor(task: _ExpandTask, used: set[tuple[int, int]]) -> ScalarFactor | None:
    """Rank factors by savings, then by number of occurrences and lowest dimension."""
    for dim in task.changed:
        powers = task.columns[dim]
        if len(powers) < 2:
            task.ranks.pop(dim, None)
            continue
        best = (0, 0, 0, 0)
        counts = Counter(powers.values())
        # In descending order the running count includes all monomials
        # divisible by this power, without an array indexed by the exponent.
        count = 0
        for power in sorted(counts, reverse=True):
            count += counts[power]
            if count < 2:
                continue
            savings = (count - 1) * power
            if (dim, power) in used:
                savings += power - 1
            score = (savings, count, -dim, power)
            best = max(best, score)
        task.ranks[dim] = best
    task.changed.clear()
    if not task.ranks:
        return None
    _, _, neg_dim, power = max(task.ranks.values())
    return ScalarFactor(-neg_dim, power)


def _factor_out(task: _ExpandTask, factor: ScalarFactor) -> _ExpandTask:
    """Remove divisible terms and track which columns of the remainder need new ranks.

    Any factor used while processing the removed terms belongs to an affected
    dimension too, so other ranks stay valid even with the reuse bonus.
    """
    dim, exp = factor.dimension, factor.exponent
    selected = [i for i, p in task.columns[dim].items() if p >= exp]
    # When every term is divisible there is no split. Only this column
    # changes, even if the polynomial contains many other common factors.
    if len(selected) == len(task.terms):
        child = task
    else:
        child = _expand({idx: task.terms.pop(idx) for idx in selected})
        for col, entries in child.columns.items():
            for idx in entries:
                del task.columns[col][idx]
            task.changed.add(col)

    child.changed.add(dim)
    for idx in selected:
        term = child.terms[idx]
        if term[dim] == exp:
            del term[dim]
            del child.columns[dim][idx]
        else:
            term[dim] -= exp
            child.columns[dim][idx] = term[dim]
    return child


def _make_leaf(terms: _Terms) -> PolynomialNode:
    monomials: list[Monomial] = []
    for idx, term in terms.items():
        scalars = tuple(ScalarFactor(dim, exp) for dim, exp in term.items())
        if not scalars:
            monomials.append(Monomial(idx, None))
        elif len(scalars) == 1:
            monomials.append(Monomial(idx, scalars[0]))
        else:
            monomials.append(Monomial(idx, MonomialFactor(scalars)))
    return PolynomialNode(tuple(monomials))


def _build_greedy(terms: _Terms, *, reuse_aware: bool) -> Node:
    """Visit the factorised part before its remainder so reuse is deterministic."""
    used: set[tuple[int, int]] = set()
    # Each strategy has its own rows; the two children of a split are disjoint.
    work: list[_ExpandTask | _AssembleTask] = [
        _expand({idx: term.copy() for idx, term in terms.items()})
    ]
    results: list[Node] = []

    while work:
        task = work.pop()
        if isinstance(task, _AssembleTask):
            rest = results.pop() if task.has_remainder else None
            results.append(FactorisedNode(task.factor, results.pop(), rest))
            continue

        chosen = _best_factor(task, used)
        if chosen is None:
            results.append(_make_leaf(task.terms))
            continue

        if reuse_aware:
            used.add((chosen.dimension, chosen.exponent))
        factorised = _factor_out(task, chosen)
        has_remainder = factorised is not task
        work.append(_AssembleTask(chosen, has_remainder))
        if has_remainder:
            work.append(task)
        work.append(factorised)

    return results[0]
