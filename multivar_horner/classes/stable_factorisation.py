"""running-error-guided factorisation taking coefficient magnitudes into account

Implements a factorisation heuristic based on the running error analysis of
Peña & Sauer (2000), "On the multivariate Horner scheme II: Running error analysis",
Computing 65(4), 313–322.
"""

import math
from collections.abc import Sequence
from numbers import Real

import numpy as np

from multivar_horner.classes.factorisation_data import (
    Factor,
    FactorisedNode,
    Node,
    PolynomialNode,
    ScalarFactor,
)
from multivar_horner.classes.factorisation_processing import create_polynomial_node
from multivar_horner.classes.heuristic_factorisation import find_heuristic_factorisation
from multivar_horner.constants import FLOAT_DTYPE


def _to_positive_finite_float(value: object, name: str = "input_scale") -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(
            f"{name} must be a positive finite real number, sequence, or None"
        )
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be positive and finite, got {value}") from exc
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {value}")
    return result


def validate_input_scale(
    input_scale: float | Sequence[float] | np.ndarray | None,
    dim: int,
) -> np.ndarray:
    """Validates ``input_scale`` and returns a positive ``float64`` array of shape ``(dim,)``.

    When ``input_scale`` is ``None``, returns ones (representing :math:`[-1, 1]^m`).
    A positive finite scalar is broadcast across all dimensions.
    """
    if input_scale is None:
        return np.ones(dim, dtype=FLOAT_DTYPE)

    if isinstance(input_scale, (bool, np.bool_, str, bytes, bytearray, memoryview)):
        raise TypeError(
            "input_scale must be a positive finite real number, sequence, or None"
        )
    if isinstance(input_scale, Real):
        return np.full(dim, _to_positive_finite_float(input_scale), dtype=FLOAT_DTYPE)

    if isinstance(input_scale, Sequence):
        if any(
            isinstance(item, np.ndarray)
            or (isinstance(item, Sequence) and not isinstance(item, (str, bytes)))
            for item in input_scale
        ):
            raise ValueError(
                f"input_scale must be a scalar or 1D sequence of length {dim}"
            )
        if len(input_scale) != dim:
            raise ValueError(
                f"input_scale must be a scalar or 1D sequence of length {dim}, got length {len(input_scale)}"
            )
        return np.array(
            [_to_positive_finite_float(item) for item in input_scale],
            dtype=FLOAT_DTYPE,
        )

    try:
        arr = np.asarray(input_scale)
    except Exception as exc:
        raise TypeError(
            "input_scale must be a positive finite real number, sequence, or None"
        ) from exc

    if arr.dtype == np.bool_ or np.iscomplexobj(arr):
        raise TypeError("input_scale must contain positive finite real numbers")
    if arr.ndim == 0:
        return np.full(dim, _to_positive_finite_float(arr.item()), dtype=FLOAT_DTYPE)
    if arr.ndim != 1 or len(arr) != dim:
        raise ValueError(
            f"input_scale must be a scalar or 1D sequence of length {dim}, got shape {arr.shape}"
        )

    if arr.dtype == object:
        return np.array(
            [_to_positive_finite_float(item) for item in arr.tolist()],
            dtype=FLOAT_DTYPE,
        )

    try:
        scale = np.asarray(arr, dtype=FLOAT_DTYPE)
    except OverflowError as exc:
        raise ValueError("input_scale entries must all be positive and finite") from exc
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "input_scale must contain positive finite real numbers"
        ) from exc

    if not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
        raise ValueError("input_scale entries must all be positive and finite")
    return scale.copy()


def compute_monomial_weights(
    exponents: np.ndarray,
    coefficients: np.ndarray,
    *,
    input_scale: float | Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Computes log-safe normalized expected monomial magnitudes on ``[-R, R]^m``.

    For each monomial :math:`i` with exponent vector :math:`e_i` and coefficient
    magnitude :math:`|c_i| = \\max_j |c_{i,j}|`, the expected absolute value when
    :math:`x_d \\sim U[-R_d, R_d]` is

    .. math::

        w_i = |c_i| \\prod_{d=1}^{D} \\frac{R_d^{e_{i,d}}}{e_{i,d} + 1}.

    Computations are performed in log-space and shifted by the maximum log-weight
    before exponentiating so extreme magnitudes (including ``float64`` subnormals
    and ``finfo.max``) never overflow or underflow the whole vector to zero.
    If all coefficients are zero, uniform magnitude 1 is substituted so
    ``input_scale`` and degree weighting still produce a well-defined ordering.
    Non-finite coefficients (``NaN`` or ``inf``) raise ``ValueError``.
    Note that for multiple polynomials (``k > 1`` columns), ``max_j |c_{i,j}|`` is
    dominated by the largest-magnitude column.
    """
    num_monomials, dim = exponents.shape
    scale = validate_input_scale(input_scale, dim)

    coeff_arr = np.asarray(coefficients, dtype=FLOAT_DTYPE)
    if coeff_arr.ndim == 1:
        mag = np.abs(coeff_arr)
    elif coeff_arr.ndim == 2:
        mag = np.max(np.abs(coeff_arr), axis=1)
    else:
        raise ValueError(
            f"coefficients must have shape (N,) or (N, k), got {coeff_arr.shape}"
        )

    if len(mag) != num_monomials:
        raise ValueError(f"expected {num_monomials} coefficients, got {len(mag)}")
    if not np.all(np.isfinite(mag)):
        raise ValueError("coefficients must be finite to compute monomial weights")

    nonzero = mag > 0.0
    if not np.any(nonzero):
        mag = np.ones(num_monomials, dtype=FLOAT_DTYPE)
        nonzero = np.ones(num_monomials, dtype=bool)

    exp_f = exponents[nonzero].astype(FLOAT_DTYPE)
    log_scale = np.log(scale)
    log_w = (
        np.log(mag[nonzero]) + exp_f @ log_scale - np.sum(np.log(exp_f + 1.0), axis=1)
    )
    max_log_w = float(np.max(log_w))

    weights = np.zeros(num_monomials, dtype=FLOAT_DTYPE)
    weights[nonzero] = np.exp(log_w - max_log_w)
    return weights


def _factor_eps(factor: Factor | None) -> float:
    """Rounding error multiplier (in units of unit roundoff ``u``) for evaluating a factor.

    Models ``pow(x, e)`` / ``x ** e`` as a single rounded operation for ``e > 1``,
    and each multiplication in a monomial factor as one rounded operation.
    """
    if factor is None:
        return 0.0
    if isinstance(factor, ScalarFactor):
        return 0.0 if factor.exponent <= 1 else 1.0
    return float(len(factor.scalar_factors) - 1) + sum(
        _factor_eps(scalar) for scalar in factor.scalar_factors
    )


def compute_running_error_bound(tree: Node, weights: np.ndarray) -> float:
    """Computes the Peña & Sauer (2000) running error bound (in units of ``u``).

    Propagates accumulated magnitude ``M`` and running error bound ``E`` bottom-up
    through the exact evaluation order of ``tree`` iteratively:

    * Multiplication ``a * f``: ``E' = E_a + (eps(f) + 1) * M_a``.
    * Addition ``a + b``: ``M' = M_a + M_b``, ``E' = E_a + E_b + M'``.
    """
    work: list[tuple[int, object]] = [(0, tree)]
    results: list[tuple[float, float]] = []

    while work:
        kind, payload = work.pop()
        if kind == 1:
            assert isinstance(payload, FactorisedNode)
            if payload.remainder is not None:
                m2, e2 = results.pop()
                m1, e1 = results.pop()
                e_prod = e1 + (_factor_eps(payload.factor) + 1.0) * m1
                m_total = m1 + m2
                results.append((m_total, e_prod + e2 + m_total))
            else:
                m1, e1 = results.pop()
                results.append((m1, e1 + (_factor_eps(payload.factor) + 1.0) * m1))
            continue

        assert isinstance(payload, (PolynomialNode, FactorisedNode))
        if isinstance(payload, PolynomialNode):
            first = payload.monomials[0]
            m_acc = float(weights[first.coefficient_idx])
            e_acc = (
                0.0
                if first.factor is None
                else (_factor_eps(first.factor) + 1.0) * m_acc
            )
            for monomial in payload.monomials[1:]:
                v = float(weights[monomial.coefficient_idx])
                e_term = (
                    0.0
                    if monomial.factor is None
                    else (_factor_eps(monomial.factor) + 1.0) * v
                )
                m_acc += v
                e_acc += e_term + m_acc
            results.append((m_acc, e_acc))
        else:
            work.append((1, payload))
            if payload.remainder is not None:
                work.append((0, payload.remainder))
            work.append((0, payload.factorised))

    return results[0][1]


def _sort_leaves_ascending(node: Node, weights: np.ndarray) -> Node:
    """Sorts leaf monomials in ascending order of magnitude weight (iterative)."""
    work: list[tuple[int, Node]] = [(0, node)]
    results: list[Node] = []

    while work:
        kind, cur = work.pop()
        if kind == 1:
            assert isinstance(cur, FactorisedNode)
            remainder = results.pop() if cur.remainder is not None else None
            factorised = results.pop()
            results.append(FactorisedNode(cur.factor, factorised, remainder))
            continue

        if isinstance(cur, PolynomialNode):
            ordered = tuple(
                sorted(
                    cur.monomials,
                    key=lambda m: (
                        float(weights[m.coefficient_idx]),
                        m.coefficient_idx,
                    ),
                )
            )
            results.append(PolynomialNode(ordered))
        else:
            work.append((1, cur))
            if cur.remainder is not None:
                work.append((0, cur.remainder))
            work.append((0, cur.factorised))

    return results[0]


def _candidate_factors(exponents: np.ndarray) -> list[ScalarFactor]:
    if len(exponents) <= 1:
        return []
    candidates: list[ScalarFactor] = []
    for dim in range(exponents.shape[1]):
        col = exponents[:, dim]
        pos = col[col > 0]
        if len(pos) < 2:
            continue
        sorted_pos = np.sort(pos)[::-1]
        max_shared = int(sorted_pos[1])
        for exp in np.unique(pos[pos <= max_shared]).tolist():
            candidates.append(ScalarFactor(dim, int(exp)))
    return candidates


def _make_sorted_leaf(
    exponents: np.ndarray, idxs: np.ndarray, weights: np.ndarray
) -> PolynomialNode:
    order = np.argsort(weights[idxs], kind="stable")
    return create_polynomial_node(exponents[order], idxs[order])


def _choose_entropy_factor(
    exponents: np.ndarray,
    sub_w: np.ndarray,
    candidates: list[ScalarFactor],
) -> ScalarFactor:
    w_total = float(np.sum(sub_w))
    if w_total == 0.0:
        usage = np.count_nonzero(exponents, axis=0)
        dim = int(np.argmax(usage))
        col = exponents[:, dim]
        return ScalarFactor(dim, int(col[col > 0].min()))

    best = candidates[0]
    best_key: tuple[int, float] | None = None
    for factor in candidates:
        mask = exponents[:, factor.dimension] >= factor.exponent
        w1 = float(np.sum(sub_w[mask]))
        w2 = float(np.sum(sub_w[~mask]))
        c_f = _factor_eps(factor) + 1.0
        if w2 == 0.0:
            # Common factor of all nonzero terms: pulling it out introduces no
            # addition error; prefer larger shared exponent reductions.
            key = (0, -float(np.count_nonzero(mask)) * factor.exponent)
        else:
            entropy = 0.0
            if w1 > 0.0:
                entropy += w1 * math.log2(w_total / w1)
            if w2 > 0.0:
                entropy += w2 * math.log2(w_total / w2)
            key = (1, c_f * w1 + w_total - entropy)
        if best_key is None or key < best_key:
            best_key = key
            best = factor
    return best


def _build_entropy_tree(
    exponents: np.ndarray, idxs: np.ndarray, weights: np.ndarray
) -> Node:
    """Builds the entropy-weighted Peña & Sauer top-down tree iteratively."""
    work: list[tuple[int, object, object]] = [(0, exponents, idxs)]
    results: list[Node] = []

    while work:
        kind, a, b = work.pop()
        if kind == 1:
            assert isinstance(a, ScalarFactor)
            has_rem = bool(b)
            remainder = results.pop() if has_rem else None
            factorised = results.pop()
            results.append(FactorisedNode(a, factorised, remainder))
            continue

        assert isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
        cur_exp, cur_idx = a, b
        candidates = _candidate_factors(cur_exp)
        if not candidates:
            results.append(_make_sorted_leaf(cur_exp, cur_idx, weights))
            continue

        sub_w = weights[cur_idx]
        best = _choose_entropy_factor(cur_exp, sub_w, candidates)
        mask = cur_exp[:, best.dimension] >= best.exponent
        f_exp = cur_exp[mask]
        f_exp[:, best.dimension] -= best.exponent
        rem = ~mask
        has_rem = bool(rem.any())
        work.append((1, best, has_rem))
        if has_rem:
            work.append((0, cur_exp[rem], cur_idx[rem]))
        work.append((0, f_exp, cur_idx[mask]))

    return results[0]


def _find_stable_factorisation_from_weights(
    exponents: np.ndarray, weights: np.ndarray
) -> Node:
    """Builds a running-error-minimising factorisation from precomputed weights.

    Compares the entropy-weighted Peña & Sauer top-down tree against the default
    greedy factorisation with ascending-weight leaf sorting and returns whichever
    has the smaller running error bound.
    """
    idxs = np.arange(len(exponents))
    if len(exponents) <= 1:
        return create_polynomial_node(exponents, idxs)

    greedy_sorted = _sort_leaves_ascending(
        find_heuristic_factorisation(exponents), weights
    )
    entropy_tree = _build_entropy_tree(exponents, idxs, weights)

    if compute_running_error_bound(
        entropy_tree, weights
    ) <= compute_running_error_bound(greedy_sorted, weights):
        return entropy_tree
    return greedy_sorted


def find_stable_factorisation(
    exponents: np.ndarray,
    coefficients: np.ndarray,
    *,
    input_scale: float | Sequence[float] | np.ndarray | None = None,
) -> Node:
    """Finds a Horner factorisation aimed at minimising the running error bound.

    Only factors shared by at least two monomials are factored out, so the resulting
    representation never requires more multiplications than the canonical form.

    Args:
        exponents: the exponents of all monomials with shape ``(num_monomials, dim)``
        coefficients: the coefficients with shape ``(num_monomials,)`` or ``(num_monomials, k)``
        input_scale: positive finite scalar or length-``dim`` sequence specifying the
            evaluation half-widths ``R_d`` of the box ``[-R_d, R_d]``. Defaults to 1.0
            in every dimension.

    Returns:
        the factorisation tree with the lower Peña & Sauer running error bound
    """
    weights = compute_monomial_weights(exponents, coefficients, input_scale=input_scale)
    return _find_stable_factorisation_from_weights(exponents, weights)
