from typing import Union

import numpy as np

from multivar_horner.classes.horner_poly import AbstractPolynomial
from multivar_horner.global_settings import (
    COMPLEX_DTYPE,
    TYPE_2D_INT,
    TYPE_COEFFICIENTS,
    TYPE_QUERY,
)
from multivar_horner.helper_fcts import (
    rectify_query_point,
    to_numba_compatible,
    validate_query_point,
)
from multivar_horner.helpers_fcts_numba import (
    count_num_ops_naive,
    naive_eval,
    naive_eval_many,
    naive_eval_multi,
    naive_eval_multi_many,
)


class MultivarPolynomial(AbstractPolynomial):
    """a representation of a multivariate polynomial in 'canonical form' (without any factorisation)

    Args:
        coefficients: ndarray of floats with shape (N,1)
            representing the coefficients of the monomials
            or with shape (N,k) representing k polynomials which share the same exponents (one column per polynomial)
            NOTE: coefficients with value 0 and 1 are allowed and will not affect the internal representation,
            because coefficients must be replaceable
        exponents: ndarray of unsigned integers with shape (N,m)
            representing the exponents of the monomials
            where m is the number of dimensions (self.dim),
            the ordering corresponds to the ordering of the coefficients, every exponent row has to be unique!
        rectify_input: bool, default=False
            whether to convert coefficients and exponents into compatible numpy arrays
            with this set to True, coefficients and exponents can be given in standard python arrays
            and the N coefficients of a single polynomial can have any shape, e.g. (N,)
        compute_representation: bool, default=False
            whether to compute a string representation of the polynomial
        verbose: bool, default=False
            whether to print status statements

    Attributes:
        num_monomials: the amount of coefficients/monomials N of the polynomial
        num_polynomials: the amount of polynomials k sharing the same exponents (= columns of the coefficients)
        dim: the dimensionality m of the polynomial
            NOTE: the polynomial needs not to actually depend on all m dimensions
        unused_variables: the dimensions the polynomial does not depend on
        num_ops: the amount of multiplications required to evaluate the polynomial in this representation
            (:math:`x^e` counts as e-1 multiplications, additions are not counted)
        representation: a human readable string visualising the polynomial representation

    Raises:
        TypeError: if coefficients or exponents are not given as ndarrays
            of the required dtype
        ValueError: if coefficients or exponents do not have the required shape or
            do not fulfill the other requirements or ``rectify_input=True`` and there are negative exponents
    """

    def __init__(
        self,
        coefficients: TYPE_COEFFICIENTS,
        exponents: TYPE_2D_INT,
        rectify_input: bool = False,
        compute_representation: bool = False,
        verbose: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__(
            coefficients, exponents, rectify_input, compute_representation, verbose
        )

        # NOTE: count the number of multiplications of the representation
        # not the actual amount of operations required by the naive evaluation with numpy arrays
        self.num_ops = count_num_ops_naive(self.exponents)
        self.compute_string_representation(*args, **kwargs)

    def compute_string_representation(
        self,
        coeff_fmt_str: str = "{:.2}",
        factor_fmt_str: str = "x_{dim}^{exp}",
        *args,
        **kwargs,
    ) -> str:
        representation = "[#ops={}] p(x)".format(self.num_ops)
        if self.compute_representation:
            if self.num_polynomials == 1:
                representation += " = "
                monomials = []
                for i, exp_vect in enumerate(self.exponents):
                    monomial = [coeff_fmt_str.format(self.coefficients[i, 0])]
                    for dim, exp in enumerate(exp_vect):
                        # show all operations, even 1 * x_i^0
                        monomial.append(
                            factor_fmt_str.format(**{"dim": dim + 1, "exp": exp})
                        )

                    monomials.append(" ".join(monomial))

                representation += " + ".join(monomials)
            else:
                parts = []
                for j in range(self.num_polynomials):
                    monomials = []
                    for i, exp_vect in enumerate(self.exponents):
                        monomial = [coeff_fmt_str.format(self.coefficients[i, j])]
                        for dim, exp in enumerate(exp_vect):
                            monomial.append(
                                factor_fmt_str.format(**{"dim": dim + 1, "exp": exp})
                            )
                        monomials.append(" ".join(monomial))
                    parts.append(" + ".join(monomials))
                representation += " = [" + ", ".join(parts) + "]"

        self.representation = representation
        return self.representation

    def eval(
        self, x: TYPE_QUERY, rectify_input: bool = False
    ) -> Union[float, np.ndarray]:
        """computes the value of the polynomial at query point x

        makes use of fast ``Numba`` just in time compiled functions

        Args:
            x: ndarray of floats with shape = [self.dim] representing the query point
                or with shape = [num_points, self.dim] representing multiple query points
            rectify_input: bool, default=False
                whether to convert coefficients and exponents into compatible numpy arrays
                with this set to True, the query point x can be given in standard python arrays

        Returns:
             the value of the polynomial at point x
             or an ndarray with shape [num_points] in the case of multiple query points.
             With k > 1 polynomials (= columns of the coefficients) an ndarray with shape [k]
             or [num_points, k] respectively

        Raises:
            TypeError: if x is not given as ndarray of dtype float
            ValueError: if x does not have the shape ``[self.dim]`` or ``[num_points, self.dim]``
        """
        if rectify_input:
            x = rectify_query_point(x)
        validate_query_point(x, self.dim)

        return self._eval_naive(x)

    def eval_complex(self, x: np.ndarray) -> Union[COMPLEX_DTYPE, np.ndarray]:
        """computes the value of the polynomial at a complex query point x

        Args:
            x: the query point given as numpy complex type with shape = [self.dim]
                or multiple query points with shape = [num_points, self.dim]

        Returns:
             the complex value of the polynomial at point x
             or an ndarray with shape [num_points] in the case of multiple query points.
             With k > 1 polynomials (= columns of the coefficients) an ndarray with shape [k]
             or [num_points, k] respectively

        Raises:
            TypeError: if x is not given as ndarray of dtype complex
            ValueError: if x does not have the shape ``[self.dim]`` or ``[num_points, self.dim]``
        """
        validate_query_point(x, self.dim, dtype=COMPLEX_DTYPE)
        return self._eval_naive(x)

    def _eval_naive(self, x: np.ndarray):
        x = to_numba_compatible(x)
        if self.num_polynomials == 1:
            coefficients = self.coefficients.flatten()
            if x.ndim == 1:
                return naive_eval(x, coefficients, self.exponents)

            values = np.empty(len(x), dtype=x.dtype)
            naive_eval_many(x, coefficients, self.exponents, values)
            return values

        coefficients = to_numba_compatible(np.ascontiguousarray(self.coefficients))
        if x.ndim == 1:
            values = np.empty(self.num_polynomials, dtype=x.dtype)
            naive_eval_multi(x, coefficients, self.exponents, values)
            return values

        values = np.empty((len(x), self.num_polynomials), dtype=x.dtype)
        naive_eval_multi_many(x, coefficients, self.exponents, values)
        return values
