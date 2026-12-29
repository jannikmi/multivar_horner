# TODO
# for Ahead-Of-Time Compilation:
# from numba.pycc import CC
# cc = CC('compiled_helpers', )
# # Uncomment the following line to print out the compilation steps
# cc.verbose = True


import numpy as np

using_numba = True
try:
    import numba
    from numba import b1, c16, f8, u4, void

    def njit(signatures):
        """compile just in time for the given signatures and cache the result if possible"""

        def decorator(function):
            try:
                return numba.njit(signatures, cache=True)(function)
            except RuntimeError as exc:
                # neither the directory of the package nor the cache directory of the user is writable
                if "cannot cache function" not in str(exc):
                    raise
                return numba.njit(signatures)(function)

        return decorator

except ImportError:
    using_numba = False
    # replace numba functionality with "transparent" implementations
    # NOTE: the replacements do not have the types of numba (only relevant when numba is installed)
    from multivar_horner._numba_replacements import (  # type: ignore[assignment,unused-ignore]
        b1,
        c16,
        f8,
        njit,
        u4,
        void,
    )

# DTYPES:
UINT = u4
F = f8
C = c16
F_1D = F[:]
BOOL_1D = b1[:]
C_1D = C[:]
UINT_2D = UINT[:, :]
F_2D = F[:, :]
C_2D = C[:, :]


# time critical helper functions. just in time compiled


@njit(
    [
        F(F_1D, F_1D, UINT_2D),
        C(C_1D, F_1D, UINT_2D),
    ],
)
def naive_eval(x, coefficients, exponents):
    nr_coeffs = len(coefficients)
    # nr_monomials,nr_dims = exponents.shape
    # assert nr_monomials == nr_coeffs
    # assert len(x) == nr_dims
    acc = 0.0
    for i in range(nr_coeffs):
        acc = acc + coefficients[i] * np.prod(np.power(x, exponents[i]))
    return acc

    # equivalent one liner:
    # TypingError: numba doesn't support kwarg for prod
    # return np.sum(coefficients.T * np.prod(np.power(x, exponents), axis=1), axis=1)[0]


@njit(
    [
        void(F_1D, F_2D, UINT_2D, F_1D),
        void(C_1D, F_2D, UINT_2D, C_1D),
    ],
)
def naive_eval_multi(x, coefficients, exponents, out):
    """evaluates multiple polynomials sharing the same exponents at one point x"""
    nr_monomials = coefficients.shape[0]
    nr_polys = coefficients.shape[1]
    for j in range(nr_polys):
        out[j] = 0.0
    for i in range(nr_monomials):
        monomial = np.prod(np.power(x, exponents[i]))
        for j in range(nr_polys):
            out[j] += coefficients[i, j] * monomial


@njit([void(F_2D, F_2D, UINT_2D, F_2D), void(C_2D, F_2D, UINT_2D, C_2D)])
def naive_eval_many(x, coefficients, exponents, out):
    """evaluates multiple polynomials (columns of coefficients) at all query points (rows of x)"""
    for i in range(len(x)):
        naive_eval_multi(x[i], coefficients, exponents, out[i])


@njit(
    [
        void(F_1D, F_1D, UINT_2D, UINT_2D, UINT_2D),
        void(C_1D, C_1D, UINT_2D, UINT_2D, UINT_2D),
    ],
)
def eval_recipe_factors(x, value_array, copy_recipe, scalar_recipe, monomial_recipe):
    """computes the values of all scalar and monomial factors at one point x

    the values do not depend on the coefficients
    """
    # IMPORTANT: the order of following the recipes is not arbitrary!
    #   scalar factors need to be evaluated before monomial factors depending on them...
    # in order to evaluate scalar factors with exponent 1, no exponentiation operation is required
    for target, source in copy_recipe:
        value_array[target] = x[source]
    for target, source, exponent in scalar_recipe:
        value_array[target] = x[source] ** exponent
    for target, source1, source2 in monomial_recipe:
        value_array[target] = value_array[source1] * value_array[source2]


@njit(
    [
        F(F_1D, UINT_2D, BOOL_1D, UINT),
        C(C_1D, UINT_2D, BOOL_1D, UINT),
    ],
)
def eval_recipe_tree(value_array, tree_recipe, tree_ops, root_value_address):
    """evaluates the Horner factorisation tree using precomputed factors"""
    for i, (target, source) in enumerate(tree_recipe):
        # operation encoding: 1 -> Addition, 0 = Multiplication
        if tree_ops[i]:
            value_array[target] += value_array[source]
        else:
            value_array[target] *= value_array[source]
    return value_array[root_value_address]


@njit(
    [
        F(F_1D, F_1D, UINT_2D, UINT_2D, UINT_2D, UINT_2D, BOOL_1D, UINT),
        C(C_1D, C_1D, UINT_2D, UINT_2D, UINT_2D, UINT_2D, BOOL_1D, UINT),
    ],
)
def eval_recipe(
    x,
    value_array,
    copy_recipe,
    scalar_recipe,
    monomial_recipe,
    tree_recipe,
    tree_ops,
    root_value_address,
):
    """evaluates a single polynomial at one point x

    the coefficients must be stored at the beginning of the value array and are being overwritten
    """
    # IMPORTANT: the factors must be evaluated before the tree depending on them
    eval_recipe_factors(x, value_array, copy_recipe, scalar_recipe, monomial_recipe)
    return eval_recipe_tree(value_array, tree_recipe, tree_ops, root_value_address)


@njit(
    [
        void(
            *(F_2D, F_2D, F_1D),
            *(UINT_2D, UINT_2D, UINT_2D, UINT_2D, BOOL_1D, UINT),
            F_2D,
        ),
        void(
            *(C_2D, C_2D, C_1D),
            *(UINT_2D, UINT_2D, UINT_2D, UINT_2D, BOOL_1D, UINT),
            C_2D,
        ),
    ],
)
def eval_recipe_many(
    x,
    coefficients_t,
    value_array,
    copy_recipe,
    scalar_recipe,
    monomial_recipe,
    tree_recipe,
    tree_ops,
    root_value_address,
    out,
):
    """evaluates multiple polynomials (rows of coefficients_t) at all query points (rows of x)"""
    num_polys, num_coeffs = coefficients_t.shape
    for i in range(len(x)):
        eval_recipe_factors(
            x[i], value_array, copy_recipe, scalar_recipe, monomial_recipe
        )
        for j in range(num_polys):
            # evaluating the tree overwrites the coefficients
            value_array[:num_coeffs] = coefficients_t[j]
            out[i, j] = eval_recipe_tree(
                value_array, tree_recipe, tree_ops, root_value_address
            )


@njit(UINT(UINT_2D))
def count_num_ops_naive(exponent_matrix):
    """counts the amount of multiplications required during evaluation

    under the assumption: this polynomial representation does not get factorised any further
    do not count additions and exponentiations

    1 multiplication required for every coefficient when there is a monomial (non zero exponent) present
    one multiplication for multiplying the scalar factors with each other
    (amount of non zero exponents in each monomial -1)
    exponent - 1 multiplications for every evaluation of an exponentiation of every scalar factor
    = the total sum of exponents
    """
    return np.sum(exponent_matrix)
