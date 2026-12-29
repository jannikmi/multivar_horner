from typing import Any, Union

import numpy as np

from multivar_horner.classes.horner_poly import AbstractPolynomial
from multivar_horner.global_settings import (
    COMPLEX_DTYPE,
    DEFAULT_COEFF_FMT_STR,
    DEFAULT_FACTOR_FMT_STR,
    TYPE_2D_INT,
    TYPE_COEFFICIENTS,
    TYPE_COMPLEX_QUERY,
    TYPE_QUERY,
)
from multivar_horner.helper_fcts import (
    drop_single_axes,
    join_representations,
    rectify_query_point,
    to_numba_compatible,
    validate_query_point,
)
from multivar_horner.helpers_fcts_numba import (
    count_num_ops_naive,
    naive_eval,
    naive_eval_many,
)


class MultivarPolynomial(AbstractPolynomial):
    """a representation of a multivariate polynomial in 'canonical form' (without any factorisation)

    Examples:
        The polynomial :math:`p(x) = 5 + x_1^3 x_2 + 2 x_1^2 x_3 + 3 x_1 x_2 x_3`
        is given by one coefficient and one vector of exponents per monomial:

        >>> from multivar_horner import MultivarPolynomial
        >>> coefficients = [5.0, 1.0, 2.0, 3.0]
        >>> exponents = [[0, 0, 0], [3, 1, 0], [2, 0, 1], [1, 1, 1]]
        >>> polynomial = MultivarPolynomial(coefficients, exponents)
        >>> print(polynomial)
        [#ops=10] p(x)
        >>> print(polynomial([-2.0, 3.0, 1.0]))
        -29.0

        Evaluate multiple points at once, one per row:

        >>> print(polynomial([[-2.0, 3.0, 1.0], [1.0, 1.0, 1.0]]))
        [-29.  11.]

    Args:
        coefficients: list or ndarray of numbers with shape (N,) or (N,1)
            representing the coefficients of the monomials
            or with shape (N,k) representing k polynomials which share the same exponents (one column per polynomial)
            NOTE: coefficients with value 0 and 1 are allowed and will not affect the internal representation,
            because coefficients must be replaceable
        exponents: list or ndarray of non negative integers with shape (N,m)
            representing the exponents of the monomials
            where m is the number of dimensions (self.dim),
            the ordering corresponds to the ordering of the coefficients, every exponent row has to be unique!
        rectify_input: bool, default=True
            whether to convert coefficients and exponents into compatible numpy arrays.
            The N coefficients of a single polynomial can then have any shape, e.g. (N,).
            With ``False`` the coefficients must be an ndarray of dtype ``float64`` with shape (N,1) or (N,k)
            and the exponents an ndarray of dtype ``uint32``. Otherwise an error is raised
        compute_representation: bool, default=False
            whether to compute a string representation of the polynomial
        verbose: bool, default=False
            whether to print status statements
        coeff_fmt_str: the format of the coefficients in the string representation
        factor_fmt_str: the format of the factors in the string representation

    Attributes:
        num_monomials: the amount of coefficients/monomials N of the polynomial
        num_polynomials: the amount of polynomials k sharing the same exponents (= columns of the coefficients)
        dim: the dimensionality m of the polynomial
            NOTE: the polynomial needs not to actually depend on all m dimensions
        unused_variables: the indices of the dimensions the polynomial does not depend on
            ATTENTION: counting starts with 0 (= columns of the exponents),
            in contrast to ``get_partial_derivative()``, which starts with 1
        num_ops: the amount of multiplications required to evaluate the polynomial in this representation
            (:math:`x^e` counts as e-1 multiplications, additions are not counted)
        representation: a human readable string visualising the polynomial representation

    Raises:
        TypeError: if coefficients or exponents are not real numbers,
            or do not have the required type with ``rectify_input=False``
        ValueError: if coefficients or exponents do not have the required shape or
            do not fulfill the other requirements or ``rectify_input=True`` and there are negative or fractional exponents
    """

    # declared in the parent class, but assigned here as well
    num_ops: int
    representation: str

    def __init__(
        self,
        coefficients: TYPE_COEFFICIENTS,
        exponents: TYPE_2D_INT,
        *,
        rectify_input: bool = True,
        compute_representation: bool = False,
        verbose: bool = False,
        coeff_fmt_str: str = DEFAULT_COEFF_FMT_STR,
        factor_fmt_str: str = DEFAULT_FACTOR_FMT_STR,
    ) -> None:
        super().__init__(
            coefficients, exponents, rectify_input, compute_representation, verbose
        )

        # NOTE: count the number of multiplications of the representation
        # not the actual amount of operations required by the naive evaluation with numpy arrays
        self.num_ops = int(count_num_ops_naive(self.exponents))
        self.compute_string_representation(
            coeff_fmt_str=coeff_fmt_str, factor_fmt_str=factor_fmt_str
        )

    def compute_string_representation(
        self,
        *,
        coeff_fmt_str: str = DEFAULT_COEFF_FMT_STR,
        factor_fmt_str: str = DEFAULT_FACTOR_FMT_STR,
    ) -> str:
        representation = "[#ops={}] p(x)".format(self.num_ops)
        if self.compute_representation:
            parts = []
            for coefficients in self._get_coefficient_matrix().T:
                monomials = []
                for coefficient, exp_vect in zip(coefficients, self.exponents):
                    monomial = [coeff_fmt_str.format(coefficient)]
                    for dim, exp in enumerate(exp_vect):
                        # show all operations, even 1 * x_i^0
                        monomial.append(
                            factor_fmt_str.format(**{"dim": dim + 1, "exp": exp})
                        )
                    monomials.append(" ".join(monomial))
                parts.append(" + ".join(monomials))
            representation += " = " + join_representations(parts)

        self.representation = representation
        return self.representation

    def eval(
        self, x: TYPE_QUERY, *, rectify_input: bool = True
    ) -> Union[float, np.ndarray]:
        """computes the value of the polynomial at query point x

        makes use of fast ``Numba`` just in time compiled functions

        Args:
            x: list or ndarray with shape = [self.dim] representing the query point
                or with shape = [num_points, self.dim] representing multiple query points
            rectify_input: whether to convert x into a compatible numpy array.
                With ``False`` x must be an ndarray of dtype ``float64``

        Returns:
             the value of the polynomial at point x
             or an ndarray with shape [num_points] in the case of multiple query points.
             With k > 1 polynomials (= columns of the coefficients) an ndarray with shape [k]
             or [num_points, k] respectively

        Raises:
            TypeError: if x does not consist of real numbers
            ValueError: if x does not have the shape ``[self.dim]`` or ``[num_points, self.dim]``
        """
        if rectify_input:
            x = rectify_query_point(x)
        x = validate_query_point(x, self.dim)

        return self._eval_naive(x)

    def eval_complex(
        self, x: TYPE_COMPLEX_QUERY, *, rectify_input: bool = True
    ) -> Union[complex, np.ndarray]:
        """computes the value of the polynomial at a complex query point x

        Args:
            x: list or ndarray with shape = [self.dim] representing the complex query point
                or with shape = [num_points, self.dim] representing multiple query points
            rectify_input: whether to convert x into a compatible numpy array.
                With ``False`` x must be an ndarray of dtype ``complex128``

        Returns:
             the complex value of the polynomial at point x
             or an ndarray with shape [num_points] in the case of multiple query points.
             With k > 1 polynomials (= columns of the coefficients) an ndarray with shape [k]
             or [num_points, k] respectively

        Raises:
            TypeError: if x does not consist of numbers
            ValueError: if x does not have the shape ``[self.dim]`` or ``[num_points, self.dim]``
        """
        if rectify_input:
            x = rectify_query_point(x, dtype=COMPLEX_DTYPE)
        x = validate_query_point(x, self.dim, dtype=COMPLEX_DTYPE)
        return self._eval_naive(x)

    def _eval_naive(self, x: np.ndarray) -> Any:
        x = to_numba_compatible(x)
        coefficients = to_numba_compatible(self._get_coefficient_matrix())
        num_polynomials = coefficients.shape[1]
        if x.ndim == 1 and num_polynomials == 1:
            return naive_eval(x, coefficients[:, 0], self.exponents)

        points = x.reshape(-1, self.dim)
        values = np.empty((len(points), num_polynomials), dtype=x.dtype)
        naive_eval_many(points, coefficients, self.exponents, values)
        return drop_single_axes(values, x)
