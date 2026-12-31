import itertools
import random
from fractions import Fraction
from typing import NamedTuple

import numpy as np
import numpy.testing

from multivar_horner.classes.abstract_poly import AbstractPolynomial
from multivar_horner.constants import FLOAT_DTYPE, UINT_DTYPE


def proto_test_case(data, fct):
    for input, expected_output in data:
        print("\n")
        actual_output = fct(input)
        print(f"p({input[2]}) == {expected_output}")
        # Complex integer powers can introduce roundoff even for real inputs.
        np.testing.assert_allclose(
            actual_output, expected_output, rtol=1e-13, atol=1e-13
        )


def get_rnd_poly_properties(
    all_exponents, degree, max_abs_coeff=1.0, integer_coeffs=False, enforce_degree=False
):
    """
    for meaningful test results uniformly distributed random test polynomials are required
    -> every possible polynomial should appear with equal probability
    <=> every 'sparsity' AND every possible monomial have equal probability

    sparsity: the ratio of 'active' monomials out of all possible monomials

    there must be at least 1 entry ('active' monomial)

    :param all_exponents:
    :param degree: the total degree the monomial must (at least) have
    :param max_abs_coeff:
    :param integer_coeffs:
    :return: evenly distributed settings of a polynomial with the given possible exponents
    """

    max_degree_monomial_idxs = all_exponents.sum(axis=1) >= degree
    assert np.any(max_degree_monomial_idxs)

    # every exponent can take the values in the range [0; maximal_degree]
    max_nr_exponent_vects = all_exponents.shape[0]

    # pick a random sparsity: controlled by the uniformly distributed probability a monomial is present
    activation_thres = random.random()
    row_activation = np.random.rand(max_nr_exponent_vects)
    row_idxs = row_activation > activation_thres

    if enforce_degree:
        # the settings must correspond to a polynomial of at least the requested total degree
        # -> at least one monomial of this total degree (or higher) must be active
        while not np.any(row_idxs & max_degree_monomial_idxs):
            row_activation = np.random.rand(max_nr_exponent_vects)
            row_idxs = row_activation > activation_thres
    else:
        if np.sum(row_idxs) == 0:  # there must be at least 1 entry ('active' monomial)
            row_idxs[random.randint(0, max_nr_exponent_vects - 1)] = 1

    exponents = all_exponents[row_idxs, :]
    nr_monomials = exponents.shape[0]
    coefficients = (np.random.rand(nr_monomials, 1) - 0.5) * (
        2 * max_abs_coeff
    )  # [ -max_abs_coeff; max_abs_coeff]
    coefficients = coefficients.astype(FLOAT_DTYPE)
    if integer_coeffs:
        coefficients = np.round(coefficients)

    return coefficients, exponents


def all_possible_exponents(dim: int, deg: int) -> np.ndarray:
    """
    generate a fully occupied exponent matrix for a polynomial of lp_degree = infinity
    -> the given degree is the total degree of the polynomials
    :param dim:
    :param deg:
    :return:
    """

    # def cntr2exp_vect(cntr):
    #     exp_vect = np.empty(dim, dtype=UINT_DTYPE)
    #     for d in range(dim - 1, -1, -1):
    #         divisor = (deg + 1) ** d
    #         # cntr = quotient*divisor + remainder
    #         quotient, remainder = divmod(cntr, divisor)
    #         exp_vect[d] = quotient
    #         cntr = remainder
    #     return exp_vect

    max_nr_exponent_vects = (deg + 1) ** dim
    all_possible = np.empty((max_nr_exponent_vects, dim), dtype=UINT_DTYPE)

    # for i in range(max_nr_exponent_vects):
    #     all_possible[i] = cntr2exp_vect(i)

    for i, exponents in enumerate(itertools.product(range(deg + 1), repeat=dim)):
        all_possible[i] = np.asarray(exponents)

    # there must not be duplicate exponent vectors
    assert all_possible.shape == np.unique(all_possible, axis=0).shape
    return all_possible


def rnd_settings_list(length, dim, degree, *args, **kwargs):
    all_exponent_vect = all_possible_exponents(dim, degree)
    settings_list = [
        get_rnd_poly_properties(all_exponent_vect, degree, *args, **kwargs)
        for _ in range(length)
    ]

    # # random settings should have approx. half the amount of maximal entries on average
    # num_monomial_entries = 0
    # for settings in settings_list:
    #     num_monomial_entries += settings[0].shape[0]
    #
    # avg_monomial_entries = num_monomial_entries / length
    # max_monomial_entries = int((maximal_degree + 1) ** dim)
    # print(avg_monomial_entries, max_monomial_entries)
    return settings_list


def set_seed(seed: int) -> None:
    """makes the random settings and inputs reproducible"""
    random.seed(seed)
    np.random.seed(seed)


def rnd_input_list(length, dim, max_abs_val):
    return [(np.random.rand(dim) - 0.5) * (2 * max_abs_val) for i in range(length)]


def vectorize(obj):
    return lambda x: np.array([obj(np.atleast_1d(x_i)) for x_i in x])


# vectorised version of naive_eval() in multivar_horner.helpers_fcts_numba
def naive_eval_reference(X, exponents, coefficients):
    return np.dot(
        np.array([[(x**ex).prod() for ex in exponents] for x in X]), coefficients
    )


def to_common_denominator(values: list[float]) -> tuple[list[int], int]:
    """:return: the integer numerators and the common denominator exactly representing the given floats"""
    ratios = [value.as_integer_ratio() for value in values]
    # all denominators are powers of 2
    denominator = max(d for _, d in ratios)
    return [n * (denominator // d) for n, d in ratios], denominator


def eval_exact(x, coefficients, exponents) -> tuple[Fraction, Fraction]:
    """evaluates a polynomial without any numerical error

    Every (finite) float is a rational number. Hence, the exact value can be computed with integers.

    :return: the exact value of the polynomial and the sum of the absolute values of all its monomials.
        The larger this sum is relative to the value, the worse is the conditioning.
    """
    # NOTE: the denominator of every float is a power of 2. Computing with integers and a common denominator
    # is much faster than with fractions, which get reduced after every operation.
    coefficients, denominator = to_common_denominator(
        np.asarray(coefficients).flatten().tolist()
    )
    exponents = np.asarray(exponents)
    # sort the monomials lexicographically
    order = np.lexsort(exponents.T[::-1])
    exponents = exponents[order]
    # NOTE: arrays of python integers (unlimited precision)
    values = np.array(coefficients, dtype=object)[order]
    magnitudes = np.abs(values)
    # eliminate one dimension after another by summing up all terms only differing in the last exponent
    # -> much fewer multiplications than evaluating every monomial separately
    for x_d in reversed(np.asarray(x).tolist()):
        numerator_d, denominator_d = x_d.as_integer_ratio()
        exponents, exponents_d = exponents[:, :-1], exponents[:, -1]
        degree = int(exponents_d.max())
        # x^e = numerator^e * denominator^(degree - e) / denominator^degree
        powers = np.array(
            [numerator_d**e * denominator_d ** (degree - e) for e in range(degree + 1)],
            dtype=object,
        )
        denominator *= denominator_d**degree
        is_new_group = np.any(exponents[1:] != exponents[:-1], axis=1)
        group_starts = np.flatnonzero(np.append(True, is_new_group))
        values = np.add.reduceat(values * powers[exponents_d], group_starts)
        magnitudes = np.add.reduceat(
            magnitudes * np.abs(powers)[exponents_d], group_starts
        )
        exponents = exponents[group_starts]
    return Fraction(values[0], denominator), Fraction(magnitudes[0], denominator)


def numerical_error(value: float, expected: Fraction) -> Fraction:
    """:return: the exact absolute error. NOTE: ``value - expected`` would round the ground truth to a float"""
    return abs(Fraction(value) - expected)


def max_rounding_error(poly: AbstractPolynomial, magnitude: Fraction) -> Fraction:
    """the a priori error limit for evaluating a polynomial (in canonical form or factorised) with 64-bit floats

    Every operation has a relative error of at most u = 2^-53. With n consecutive operations affecting a monomial,
    the total error is at most n*u / (1 - n*u) * (sum of the absolute values of all monomials), cf.
    N. Higham, "Accuracy and Stability of Numerical Algorithms", 2002, section 3.1.

    A monomial is part of at most ``num_monomials`` - 1 additions.
    Computing x^e and multiplying with it counts as at most 2e operations, since the error of ``pow()`` is
    assumed to be at most 2u (= 1 ulp). Repeated multiplication requires at most e-1 operations instead.

    NOTE: not valid if intermediary results overflow, or underflow without being negligible

    :param magnitude: the sum of the absolute values of all monomials, cf. ``eval_exact()``
    """
    n = 2 * int(poly.total_degree) + poly.num_monomials
    unit_roundoff = Fraction(1, 2**53)
    return n * unit_roundoff / (1 - n * unit_roundoff) * magnitude


def check_numerical_errors(poly: AbstractPolynomial, x, values: dict) -> Fraction:
    """asserts that the errors of all values computed for the query point x are within the limit

    :param values: the computed values by the name of the evaluation method
    :return: the exact value of the polynomial
    """
    expected, magnitude = eval_exact(x, poly.coefficients, poly.exponents)
    limit = max_rounding_error(poly, magnitude)
    for name, value in values.items():
        error = numerical_error(value, expected)
        assert error <= limit, (
            f"{name}: p({x}) = {value}, expected {float(expected)}, "
            f"error {float(error):.2e} > {float(limit):.2e}"
        )
    return expected


class SpeedResult(NamedTuple):
    """a single entry of the speed comparison data: the durations of one method in seconds"""

    dim: int
    num_monomials: int
    method: str
    setup: float
    single_point: float
    many_points: float


class TotalTimeResult(NamedTuple):
    """the durations in seconds for computing the total time of one method, including the setup"""

    dim: int
    sparse: bool
    num_monomials: int
    method: str
    setup: float
    single_point: float
    # the duration of a single call by the number of points
    many_points: dict[int, float]


class DensityResult(NamedTuple):
    """the evaluation time of one method for a polynomial with a certain share of all possible monomials"""

    degree: int
    density: float
    method: str
    time_per_point: float  # in seconds


def interpolate_durations(durations: dict, num_points: np.ndarray) -> np.ndarray:
    """:return: the duration of a call with the given numbers of points, on a logarithmic scale

    more points than measured: extrapolate with the same time per point
    """
    measured, values = np.array(sorted(durations.items())).T
    result = np.exp(np.interp(np.log(num_points), np.log(measured), np.log(values)))
    return result * np.maximum(1, num_points / measured[-1])


class ErrorResult(NamedTuple):
    """a single entry of the numerical comparison data: the error of one method for a polynomial"""

    dim: int
    num_monomials: int
    method: str
    error: float  # median of the errors relative to the exact values


class NumericalResult(NamedTuple):
    """a single entry of the numerical benchmark data"""

    dim: int
    total_degree: int
    maximal_degree: int
    num_monomials: int
    num_ops_naive: int
    num_ops_horner: int
    # errors relative to the exact value
    error_naive: float
    error_horner: float
