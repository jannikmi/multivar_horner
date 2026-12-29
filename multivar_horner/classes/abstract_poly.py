import abc
import pickle
from abc import ABC, abstractmethod
from copy import copy
from typing import Any, List, Self, Union

import numpy as np

from multivar_horner.global_settings import (
    BOOL_DTYPE,
    DEBUG,
    DEFAULT_COEFF_FMT_STR,
    DEFAULT_FACTOR_FMT_STR,
    DEFAULT_PICKLE_FILE_NAME,
    TYPE_EXPONENTS,
    TYPE_COEFFICIENTS,
    TYPE_COMPLEX_QUERY,
    TYPE_QUERY,
)
from multivar_horner.helper_fcts import (
    rectify_coefficients,
    rectify_construction_parameters,
    validate_coefficients,
    validate_construction_parameters,
    validate_num_coefficients,
)


URL_CONVERSION_GUIDE = (
    "https://multivar-horner.readthedocs.io/en/latest/1_usage.html"
    "#converting-exported-polynomials-of-earlier-versions"
)


# TODO docstring attributes in parent class, automatic inheritance in sphinx autodoc api docu
#   -> prevent duplicate docstring in MultivarPolynomial
class AbstractPolynomial(ABC):
    """an abstract class for representing a multivariate polynomial"""

    # prevent dynamic attribute assignment (-> safe memory)
    # FIXME: creates duplicate entries in Sphinx autodoc
    __slots__ = [
        "compute_representation",
        "coefficients",
        "euclidean_degree",
        "exponents",
        "num_monomials",
        "num_ops",
        "dim",
        "maximal_degree",
        "total_degree",
        "unused_variables",
        "representation",
        "verbose",
        "_hash_val",
    ]

    compute_representation: bool
    coefficients: np.ndarray
    euclidean_degree: float
    exponents: np.ndarray
    num_monomials: int
    num_ops: int
    dim: int
    maximal_degree: int
    total_degree: int
    unused_variables: np.ndarray
    representation: str
    verbose: bool
    _hash_val: int

    def __init__(
        self,
        coefficients: TYPE_COEFFICIENTS,
        exponents: TYPE_EXPONENTS,
        rectify_input: bool = True,
        compute_representation: bool = False,
        verbose: bool = False,
    ) -> None:
        self.verbose = verbose
        self.compute_representation = compute_representation

        if rectify_input:
            coefficients, exponents = rectify_construction_parameters(
                coefficients, exponents
            )
        validated_coefficients, validated_exponents = validate_construction_parameters(
            coefficients, exponents
        )
        # NOTE: copy the input. Otherwise modifying the given arrays later on would change this polynomial,
        # and the exponents would not match the (cached) evaluation instructions any more
        self.coefficients = np.array(validated_coefficients)
        self.exponents = np.array(validated_exponents)

        self.num_monomials = self.exponents.shape[0]
        self.dim = self.exponents.shape[1]
        # NOTE: exponents have the shape (monomials, dimensions)
        self.unused_variables = np.where(
            ~np.any(self.exponents.astype(BOOL_DTYPE), axis=0)
        )[0]
        self.total_degree = int(np.max(np.sum(self.exponents, axis=1)))
        self.euclidean_degree = np.max(np.linalg.norm(self.exponents, ord=2, axis=1))
        self.maximal_degree = int(np.max(self.exponents))
        self.num_ops = 0

    @property
    def num_polynomials(self) -> int:
        """the amount of polynomials sharing the same exponents (= columns of the coefficients)"""
        # NOTE: not stored, because the coefficients can be replaced
        return self._get_coefficient_matrix().shape[1]

    def _get_coefficient_matrix(self) -> np.ndarray:
        """
        IMPORTANT: call this only once per evaluation and derive the amount of polynomials from the returned array.
        Another thread could replace the coefficients in the meantime
        and compiled functions would access memory out of bounds.

        Returns:
            the coefficients with shape [num_monomials, num_polynomials]

        Raises:
            ValueError: if coefficients with another shape have been assigned
        """
        coefficients = self.coefficients
        shape = coefficients.shape
        if len(shape) == 2 and shape[0] == self.num_monomials:
            # NOTE: skip any further operation in the usual case (speed)
            return coefficients
        validate_coefficients(coefficients)
        validate_num_coefficients(coefficients, self.num_monomials)
        return coefficients

    def __str__(self) -> str:
        return self.representation

    def __repr__(self) -> str:
        return self.representation

    def __call__(
        self,
        x: TYPE_QUERY,
        *,
        rectify_input: bool = True,
    ) -> Union[float, np.ndarray]:
        """evaluates the polynomial at query point(s) x (alias for :meth:`eval`)"""
        return self.eval(x, rectify_input=rectify_input)

    def __hash__(self) -> int:
        """
        encodes the exponents, which determine the factorisation. Identifies cached instructions
        NOTE: does not include the coefficients, because they can be changed without affecting the factorisation.
        Polynomials which only differ in their coefficients have the same hash, but are not equal
        NOTE: optimal factorisations might be different from the ones found with the default approach

        Returns: an integer encoding the fundamental properties of the polynomial including its factorisation
        """
        try:
            return self._hash_val
        except AttributeError:
            # lazy initialisation: compute the expensive hash value only once on demand
            props = (self.dim, self.num_monomials, *self.exponents.flatten())
            self._hash_val = hash(props)
        return self._hash_val

    def __eq__(self, other: object) -> bool:
        """
        Returns: true when ``other`` is of the same class and has equal exponents and coefficients
            NOTE: the order of the monomials matters
        """
        if not isinstance(other, self.__class__):
            return False
        return np.array_equal(self.exponents, other.exponents) and np.array_equal(
            self._get_coefficient_matrix(), other._get_coefficient_matrix()
        )

    def _print(self, *args: object) -> None:
        if self.verbose:
            print(*args)

    @abc.abstractmethod
    def compute_string_representation(
        self,
        *,
        coeff_fmt_str: str = DEFAULT_COEFF_FMT_STR,
        factor_fmt_str: str = DEFAULT_FACTOR_FMT_STR,
    ) -> str:
        """computes a string representation of the polynomial and sets self.representation

        Args:
            coeff_fmt_str: the format of the coefficients
            factor_fmt_str: the format of the factors

        Returns:
            a string representing this polynomial instance
        """
        ...

    def export_pickle(self, path: str = DEFAULT_PICKLE_FILE_NAME) -> None:
        self._print(f'storing polynomial in file "{path}"')
        # do not create a file if pickling fails
        content = pickle.dumps(self)
        with open(path, "wb") as f:
            f.write(content)

    def get_partial_derivative(self, i: int, **kwargs: Any) -> Self:
        """retrieves a partial derivative

        Note:
            all given additional keyword arguments will be passed to the constructor of the derivative polynomial

        Args:
            i: dimension to derive with respect to.
                ATTENTION: dimension counting starts with 1 (i >= 1)

        Returns:
            the partial derivative of this polynomial wrt. the i-th dimension
            (the zero polynomial if this polynomial does not depend on the i-th dimension)

        Raises:
            ValueError: if there is no i-th dimension
        """

        if not 0 < i <= self.dim:
            raise ValueError(
                f"invalid dimension {i}: must be between 1 and {self.dim} (counting starts with 1)"
            )
        coord_index = i - 1
        # IMPORTANT: do not modify the stored coefficient and exponent arrays of self!
        # set all the coefficients not depending on the i-th coordinate to 0
        # this simply means not adding them to the list of coefficients of the new polynomial class instance
        coefficients = self._get_coefficient_matrix()
        num_polynomials = coefficients.shape[1]
        active_rows = np.where(self.exponents[:, coord_index] >= 1)[0]

        if len(active_rows) == 0:
            # a polynomial needs at least one monomial -> represent 0 as a constant
            return self.__class__(
                np.zeros((1, num_polynomials), dtype=coefficients.dtype),
                np.zeros((1, self.dim), dtype=self.exponents.dtype),
                **kwargs,
            )

        new_coefficients = coefficients[active_rows]
        new_exponents = self.exponents[active_rows, :]

        if DEBUG:  # TODO move to tests
            assert new_coefficients.shape[0] == new_exponents.shape[0]
            assert (
                new_coefficients.shape[1] == num_polynomials
                and len(new_coefficients.shape) == 2
            )
            assert new_exponents.shape[1] == self.dim and len(new_exponents.shape) == 2

        # multiply the coefficients with the exponent of the i-th coordinate
        # f(x) = a x^b
        # f'(x) = ab x^(b-1)
        new_coefficients = np.multiply(
            new_coefficients, new_exponents[:, coord_index : coord_index + 1]
        )

        # reduce the the exponent of the i-th coordinate by 1
        new_exponents[:, coord_index] -= 1

        # must call the proper constructor method also for inherited classes
        return self.__class__(new_coefficients, new_exponents, **kwargs)

    def get_gradient(self, **kwargs: Any) -> List[Self]:
        """
        Note:
            all keyword arguments will be passed to the constructor of the derivative polynomials

        Returns:
             the list of all partial derivatives
        """
        return [
            self.get_partial_derivative(i, **kwargs) for i in range(1, self.dim + 1)
        ]

    def change_coefficients(
        self,
        coefficients: TYPE_COEFFICIENTS,
        *,
        rectify_input: bool = True,
        compute_representation: bool = False,
        in_place: bool = False,
        coeff_fmt_str: str = DEFAULT_COEFF_FMT_STR,
        factor_fmt_str: str = DEFAULT_FACTOR_FMT_STR,
    ) -> Self:
        """replaces the coefficients without computing the factorisation again

        Args:
            coefficients: list or ndarray with shape (N,), (N,1) or (N,k), cf. the constructor.
                The amount of polynomials k can differ from the current one
            rectify_input: whether to convert the coefficients into a compatible numpy array.
                With ``False`` they must be an ndarray of dtype ``float64`` with shape (N,1) or (N,k)
            compute_representation: whether to compute a string representation of the polynomial
            in_place: whether to change this polynomial instead of a copy
            coeff_fmt_str: the format of the coefficients in the string representation
            factor_fmt_str: the format of the factors in the string representation

        Returns:
            the polynomial with the new coefficients (this instance if ``in_place=True``)

        Raises:
            TypeError: if the coefficients are not real numbers
            ValueError: if the coefficients do not have the required shape
        """
        if rectify_input:
            coefficients = rectify_coefficients(coefficients, self.num_monomials)

        validated_coefficients = validate_coefficients(coefficients)

        validate_num_coefficients(validated_coefficients, self.num_monomials)

        if in_place:
            updated_poly = self
        else:
            # NOTE: the factorisation and the instructions never change -> share them.
            # Copying large factorisation trees would exceed the recursion limit
            updated_poly = copy(self)
            updated_poly.exponents = self.exponents.copy()

        updated_poly.compute_representation = compute_representation

        # NOTE: modifying the given array later on must not change the polynomial
        updated_poly.coefficients = np.array(validated_coefficients)
        updated_poly.compute_string_representation(
            coeff_fmt_str=coeff_fmt_str, factor_fmt_str=factor_fmt_str
        )
        return updated_poly

    @abstractmethod
    def eval(
        self,
        x: TYPE_QUERY,
        *,
        rectify_input: bool = True,
    ) -> Union[float, np.ndarray]:
        pass

    @abstractmethod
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
        pass


def load_pickle(path: str = DEFAULT_PICKLE_FILE_NAME) -> AbstractPolynomial:
    """loads a polynomial which has been exported with ``export_pickle()``

    ATTENTION: only load files you trust. Loading a pickle file can execute arbitrary code

    Raises:
        ValueError: if the polynomial has been exported by an incompatible version
    """
    print('importing polynomial from file "{}"'.format(path))
    with open(path, "rb") as f:
        try:
            return pickle.load(f)
        except (ImportError, AttributeError) as exc:
            # classes or attributes which do not exist in this version
            raise ValueError(
                f'the polynomial in "{path}" can not be loaded, probably because it has been exported '
                f"by an incompatible version. How to convert it: {URL_CONVERSION_GUIDE}"
            ) from exc
