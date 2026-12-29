"""stochastic local search for a factorisation with few multiplications

Inspired by stochastic local search for expression simplification (arXiv:1409.5223),
adapted to per-subpolynomial Horner factorisation trees with shared-factor deduplication.
"""

import math
import random
import time
from numbers import Integral, Real

import numpy as np

from multivar_horner.classes.factorisation_data import (
    FactorisedNode,
    Monomial,
    MonomialFactor,
    Node,
    PolynomialNode,
    ScalarFactor,
)
from multivar_horner.classes.heuristic_factorisation import find_heuristic_factorisation

DEFAULT_MAX_ITERATIONS = 100
DEFAULT_SEED = 0
DEFAULT_RESTART_LIMIT = 25

_Exponents = tuple[tuple[int, ...], ...]
_Candidate = tuple[ScalarFactor, int, int]  # (factor, count, immediate_savings)


def count_tree_ops(tree: Node) -> int:
    """Counts the exact number of multiplications required to evaluate ``tree``.

    Matches the ``num_ops`` attribute of ``HornerMultivarPolynomial``: every unique
    scalar factor :math:`x_d^e` counts as ``e - 1`` multiplications, every unique
    monomial factor of ``k`` scalar factors counts as ``k - 1`` multiplications, and
    every tree multiplication (internal node or non-constant leaf monomial) counts as 1.
    """
    scalars: dict[ScalarFactor, None] = {}
    monomials: dict[MonomialFactor, None] = {}
    tree_mults = 0
    stack: list[Node] = [tree]
    while stack:
        node = stack.pop()
        if isinstance(node, FactorisedNode):
            tree_mults += 1
            scalars[node.factor] = None
            stack.append(node.factorised)
            if node.remainder is not None:
                stack.append(node.remainder)
        else:
            for monomial in node.monomials:
                factor = monomial.factor
                if factor is not None:
                    tree_mults += 1
                    if isinstance(factor, MonomialFactor):
                        monomials[factor] = None
                        for scalar in factor.scalar_factors:
                            scalars[scalar] = None
                    else:
                        scalars[factor] = None
    num_exp_ops = sum(scalar.exponent - 1 for scalar in scalars)
    num_mon_ops = sum(len(monomial.scalar_factors) - 1 for monomial in monomials)
    return num_exp_ops + num_mon_ops + tree_mults


def validate_stochastic_options(
    max_iterations: int | None,
    max_time: float | None,
    seed: int | None,
) -> tuple[int | None, float | None, int | None]:
    """Validates and resolves the budget and random seed options."""
    if max_iterations is None and max_time is None:
        max_iterations = DEFAULT_MAX_ITERATIONS

    resolved_iters: int | None = None
    if max_iterations is not None:
        if isinstance(max_iterations, (bool, np.bool_)) or not isinstance(
            max_iterations, Integral
        ):
            raise TypeError(
                f"max_iterations must be a non-negative integer or None, got {type(max_iterations).__name__}"
            )
        resolved_iters = int(max_iterations)
        if resolved_iters < 0:
            raise ValueError(
                f"max_iterations must be non-negative, got {max_iterations}"
            )

    resolved_max_time: float | None = None
    if max_time is not None:
        if isinstance(max_time, (bool, np.bool_)) or not isinstance(max_time, Real):
            raise TypeError(
                f"max_time must be a non-negative finite real number or None, got {type(max_time).__name__}"
            )
        try:
            resolved_max_time = float(max_time)
        except OverflowError as exc:
            raise ValueError(
                f"max_time must be a non-negative finite number, got {max_time}"
            ) from exc
        if not math.isfinite(resolved_max_time) or resolved_max_time < 0.0:
            raise ValueError(
                f"max_time must be a non-negative finite number, got {max_time}"
            )
        if resolved_max_time == 0.0:
            resolved_max_time = 0.0  # normalize -0.0

    resolved_seed: int | None = None
    if seed is not None:
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral):
            raise TypeError(
                f"seed must be an integer or None, got {type(seed).__name__}"
            )
        resolved_seed = int(seed)

    return resolved_iters, resolved_max_time, resolved_seed


def _candidate_factors(exponents: _Exponents) -> list[_Candidate]:
    """Returns ``(factor, count, savings)`` for each scalar factor in at least two monomials."""
    if len(exponents) <= 1:
        return []
    candidates: list[_Candidate] = []
    num_dims = len(exponents[0])
    for dim in range(num_dims):
        col = sorted((m[dim] for m in exponents if m[dim] > 0), reverse=True)
        n = len(col)
        if n < 2:
            continue
        i = 0
        while i < n:
            exp = col[i]
            while i < n and col[i] == exp:
                i += 1
            if i >= 2:
                candidates.append((ScalarFactor(dim, exp), i, (i - 1) * exp))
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


def _build_greedy_tree(
    exponents: _Exponents,
    idxs: tuple[int, ...],
    rng: random.Random | None = None,
    eps: float = 0.0,
    top_k: int = 4,
    mode: str = "savings",
) -> Node:
    """Builds a greedy or epsilon-randomized factorisation tree iteratively."""
    # Work items: (0, exp, idxs) to expand, (1, factor, has_rem) to assemble
    work: list[tuple[int, object, object]] = [(0, exponents, idxs)]
    results: list[Node] = []

    while work:
        kind, a, b = work.pop()
        if kind == 1:
            factor = a
            has_rem = bool(b)
            assert isinstance(factor, ScalarFactor)
            remainder = results.pop() if has_rem else None
            factorised = results.pop()
            results.append(FactorisedNode(factor, factorised, remainder))
            continue

        cur_exp = a
        cur_idx = b
        assert isinstance(cur_exp, tuple) and isinstance(cur_idx, tuple)
        candidates = _candidate_factors(cur_exp)
        if not candidates:
            results.append(_make_leaf(cur_exp, cur_idx))
            continue

        if mode == "count":
            candidates.sort(key=lambda t: (t[1], t[2], -t[0].dimension), reverse=True)
        else:
            candidates.sort(key=lambda t: (t[2], t[1], -t[0].dimension), reverse=True)

        if rng is not None and eps > 0.0 and len(candidates) > 1 and rng.random() < eps:
            pool = candidates[: min(top_k, len(candidates))]
            weights = [t[2] for t in pool]
            chosen = rng.choices(pool, weights=weights, k=1)[0][0]
        else:
            chosen = candidates[0][0]

        f_exp, f_idx, r_exp, r_idx = _factor_out(chosen, cur_exp, cur_idx)
        work.append((1, chosen, bool(r_exp)))
        if r_exp:
            work.append((0, r_exp, r_idx))
        work.append((0, f_exp, f_idx))

    return results[0]


def _build_factor_aware_greedy(
    exponents: _Exponents,
    idxs: tuple[int, ...],
    existing_scalars: set[ScalarFactor],
) -> Node:
    """Builds a factor-reuse-aware greedy factorisation tree iteratively."""
    work: list[tuple[int, object, object]] = [(0, exponents, idxs)]
    results: list[Node] = []

    while work:
        kind, a, b = work.pop()
        if kind == 1:
            factor = a
            has_rem = bool(b)
            assert isinstance(factor, ScalarFactor)
            remainder = results.pop() if has_rem else None
            factorised = results.pop()
            results.append(FactorisedNode(factor, factorised, remainder))
            continue

        cur_exp = a
        cur_idx = b
        assert isinstance(cur_exp, tuple) and isinstance(cur_idx, tuple)
        candidates = _candidate_factors(cur_exp)
        if not candidates:
            results.append(_make_leaf(cur_exp, cur_idx))
            continue

        best_key: tuple[int, int, int] | None = None
        chosen = candidates[0][0]
        for factor, count, savings in candidates:
            reuse_bonus = (factor.exponent - 1) if factor in existing_scalars else 0
            key = (savings + reuse_bonus, count, -factor.dimension)
            if best_key is None or key > best_key:
                best_key = key
                chosen = factor

        existing_scalars.add(chosen)
        f_exp, f_idx, r_exp, r_idx = _factor_out(chosen, cur_exp, cur_idx)
        work.append((1, chosen, bool(r_exp)))
        if r_exp:
            work.append((0, r_exp, r_idx))
        work.append((0, f_exp, f_idx))

    return results[0]


def _collect_node_paths(tree: Node) -> list[tuple[tuple[int, ...], FactorisedNode]]:
    """Collects paths to all internal ``FactorisedNode`` instances iteratively."""
    out: list[tuple[tuple[int, ...], FactorisedNode]] = []
    stack: list[tuple[tuple[int, ...], Node]] = [((), tree)]
    while stack:
        path, node = stack.pop()
        if isinstance(node, FactorisedNode):
            out.append((path, node))
            if node.remainder is not None:
                stack.append(((*path, 1), node.remainder))
            stack.append(((*path, 0), node.factorised))
    return out


def _extract_subproblem(
    tree: Node, path: tuple[int, ...], exponents: _Exponents, idxs: tuple[int, ...]
) -> tuple[_Exponents, tuple[int, ...]]:
    """Extracts the reduced exponents and coefficient indices at ``path`` lazily."""
    cur_node = tree
    cur_exp = exponents
    cur_idx = idxs
    for step in path:
        if not isinstance(cur_node, FactorisedNode):
            raise TypeError("path descends into a leaf node")
        f_exp, f_idx, r_exp, r_idx = _factor_out(cur_node.factor, cur_exp, cur_idx)
        if step == 0:
            cur_node = cur_node.factorised
            cur_exp, cur_idx = f_exp, f_idx
        else:
            if cur_node.remainder is None:
                raise ValueError("path descends into a missing remainder node")
            cur_node = cur_node.remainder
            cur_exp, cur_idx = r_exp, r_idx
    return cur_exp, cur_idx


def _replace_at_path(tree: Node, path: tuple[int, ...], new_sub: Node) -> Node:
    """Returns a new tree with the node at ``path`` replaced by ``new_sub`` (iterative)."""
    if not path:
        return new_sub
    spine: list[tuple[FactorisedNode, int]] = []
    cur: Node = tree
    for step in path:
        if not isinstance(cur, FactorisedNode):
            raise TypeError("path descends into a leaf node")
        spine.append((cur, step))
        if step == 0:
            cur = cur.factorised
        else:
            if cur.remainder is None:
                raise ValueError("path descends into a missing remainder node")
            cur = cur.remainder
    rebuilt = new_sub
    for parent, step in reversed(spine):
        if step == 0:
            rebuilt = FactorisedNode(parent.factor, rebuilt, parent.remainder)
        else:
            rebuilt = FactorisedNode(parent.factor, parent.factorised, rebuilt)
    return rebuilt


def find_stochastic_factorisation(
    exponents: np.ndarray,
    *,
    max_iterations: int | None = None,
    max_time: float | None = None,
    seed: int | None = DEFAULT_SEED,
) -> Node:
    """Finds a factorisation with few multiplications using stochastic local search.

    Starts from the best of the default most-common-factor heuristic, a savings-greedy
    factorisation, and a factor-reuse-aware greedy factorisation, so the returned tree
    never requires more multiplications (``count_tree_ops``) than the default heuristic.
    Then iteratively perturbs subtrees (accepting improving and sideways moves) with
    periodic randomized restarts to escape local optima.

    With a fixed ``seed`` and no ``max_time``, the restart schedule does not depend on
    ``max_iterations``, so increasing ``max_iterations`` strictly extends the same
    trajectory and monotonically improves or maintains ``count_tree_ops``.

    Args:
        exponents: the exponents of all monomials with shape ``(num_monomials, dim)``
        max_iterations: maximum number of local search iterations. If both
            ``max_iterations`` and ``max_time`` are ``None``, defaults to
            ``DEFAULT_MAX_ITERATIONS`` (100).
        max_time: optional soft wall-clock time budget in seconds (checked between
            iterations, not inside baseline construction or individual tree builds).
            When combined with ``max_iterations``, the search stops as soon as either
            limit is reached.
        seed: seed for the random number generator (``None`` for non-deterministic runs)

    Returns:
        the best factorisation tree found within the search budget
    """
    max_iterations, max_time, seed = validate_stochastic_options(
        max_iterations, max_time, seed
    )

    best_tree = find_heuristic_factorisation(exponents)
    if len(exponents) <= 1:
        return best_tree

    exp_tuples: _Exponents = tuple(map(tuple, exponents.tolist()))
    if not _candidate_factors(exp_tuples):
        return best_tree

    idxs = tuple(range(len(exp_tuples)))
    best_ops = count_tree_ops(best_tree)

    for baseline in (
        _build_greedy_tree(exp_tuples, idxs, mode="savings"),
        _build_factor_aware_greedy(exp_tuples, idxs, set()),
    ):
        baseline_ops = count_tree_ops(baseline)
        if baseline_ops < best_ops:
            best_tree = baseline
            best_ops = baseline_ops

    if max_iterations == 0 or max_time == 0.0:
        return best_tree

    rng = random.Random(seed)
    curr_tree = best_tree
    curr_ops = best_ops
    node_paths = _collect_node_paths(curr_tree)

    stagnation = 0
    deadline = (time.perf_counter() + max_time) if max_time is not None else None
    iteration = 0

    while True:
        if max_iterations is not None and iteration >= max_iterations:
            break
        if deadline is not None and time.perf_counter() >= deadline:
            break
        iteration += 1

        if stagnation >= DEFAULT_RESTART_LIMIT:
            mode = "savings" if rng.random() < 0.65 else "count"
            eps = rng.uniform(0.15, 0.45)
            cand_tree = _build_greedy_tree(
                exp_tuples, idxs, rng=rng, eps=eps, top_k=5, mode=mode
            )
            cand_ops = count_tree_ops(cand_tree)
            curr_tree = cand_tree
            curr_ops = cand_ops
            node_paths = _collect_node_paths(curr_tree)
            stagnation = 0
            if cand_ops < best_ops:
                best_tree = cand_tree
                best_ops = cand_ops
            continue

        if node_paths and rng.random() < 0.8:
            path, node = rng.choice(node_paths)
            sub_exp, sub_idx = _extract_subproblem(curr_tree, path, exp_tuples, idxs)
            candidates = _candidate_factors(sub_exp)
            if not candidates:
                stagnation += 1
                continue
            alt_candidates = [c for c in candidates if c[0] != node.factor]
            if not alt_candidates:
                if len(sub_exp) <= 3:
                    new_sub: Node = _make_leaf(sub_exp, sub_idx)
                else:
                    stagnation += 1
                    continue
            elif rng.random() < 0.15 and len(sub_exp) <= 3:
                new_sub = _make_leaf(sub_exp, sub_idx)
            else:
                alt_candidates.sort(key=lambda t: (t[2], t[1]), reverse=True)
                pool = alt_candidates[: min(6, len(alt_candidates))]
                weights = [t[2] for t in pool]
                chosen = rng.choices(pool, weights=weights, k=1)[0][0]
                f_exp, f_idx, r_exp, r_idx = _factor_out(chosen, sub_exp, sub_idx)
                eps = 0.0 if rng.random() < 0.6 else 0.2
                mode = "savings" if rng.random() < 0.7 else "count"
                new_sub = FactorisedNode(
                    factor=chosen,
                    factorised=_build_greedy_tree(f_exp, f_idx, rng, eps, 4, mode),
                    remainder=(
                        _build_greedy_tree(r_exp, r_idx, rng, eps, 4, mode)
                        if r_exp
                        else None
                    ),
                )
            cand_tree = _replace_at_path(curr_tree, path, new_sub)
        else:
            eps = rng.uniform(0.1, 0.35)
            mode = "savings" if rng.random() < 0.7 else "count"
            cand_tree = _build_greedy_tree(
                exp_tuples, idxs, rng=rng, eps=eps, top_k=4, mode=mode
            )

        if cand_tree == curr_tree:
            stagnation += 1
            continue

        cand_ops = count_tree_ops(cand_tree)
        if cand_ops < best_ops:
            best_tree = cand_tree
            best_ops = cand_ops
            stagnation = 0
        else:
            stagnation += 1

        if cand_ops <= curr_ops:
            curr_tree = cand_tree
            curr_ops = cand_ops
            node_paths = _collect_node_paths(curr_tree)

    return best_tree
