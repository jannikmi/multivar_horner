# TODO
# for Ahead-Of-Time Compilation:
# from numba.pycc import CC
# cc = CC('compiled_helpers', )
# # Uncomment the following line to print out the compilation steps
# cc.verbose = True


import numpy as np

using_numba = True
try:
    from numba import b1, c16, f8, i8, njit, u4, void
except ImportError:
    using_numba = False
    # replace numba functionality with "transparent" implementations
    from multivar_horner._numba_replacements import b1, c16, f8, i8, njit, u4, void

# DTYPES:
INT = i8
UINT = u4
F = f8
C = c16
F_1D = F[:]
UINT_1D = UINT[:]
BOOL_1D = b1[:]
C_1D = C[:]
UINT_2D = UINT[:, :]
F_2D = F[:, :]
C_2D = C[:, :]


# time critical helper functions. just in time compiled
# ATTENTION: due to `chace=True`


@njit(
    [
        F(F_1D, F_1D, UINT_2D),
        C(C_1D, F_1D, UINT_2D),
    ],
    cache=True,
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
        void(F_2D, F_1D, UINT_2D, F_1D),
        void(C_2D, F_1D, UINT_2D, C_1D),
    ],
    cache=True,
)
def naive_eval_many(x, coefficients, exponents, out):
    """evaluates all query points (rows of x) and stores the values in out"""
    for i in range(len(x)):
        out[i] = naive_eval(x[i], coefficients, exponents)


@njit(
    [
        void(F_1D, F_2D, UINT_2D, F_1D),
        void(C_1D, F_2D, UINT_2D, C_1D),
    ],
    cache=True,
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


@njit(
    [
        void(F_2D, F_2D, UINT_2D, F_2D),
        void(C_2D, F_2D, UINT_2D, C_2D),
    ],
    cache=True,
)
def naive_eval_multi_many(x, coefficients, exponents, out):
    """evaluates multiple polynomials sharing the same exponents at multiple points"""
    for i in range(len(x)):
        naive_eval_multi(x[i], coefficients, exponents, out[i])


# @cc.export('eval_compiled', 'f8(f8[:], f8[:], UINT_2, UINT_2, UINT_2, UINT_2, b1[:], u4)')
@njit(
    [
        F(F_1D, F_1D, UINT_2D, UINT_2D, UINT_2D, UINT_2D, BOOL_1D, UINT),
        C(C_1D, C_1D, UINT_2D, UINT_2D, UINT_2D, UINT_2D, BOOL_1D, UINT),
    ],
    cache=True,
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
    # IMPORTANT: the order of following the recipes is not arbitrary!
    #   scalar factors need to be evaluated before monomial factors depending on them...

    # in order to evaluate scalar factors with exponent 1, no exponentiation operation is required
    # simply copy the values of x to the value array
    # copy recipe instruction encoding:
    for target, source in copy_recipe:
        value_array[target] = x[source]

    # print('computing scalar factors: ...')
    for target, source, exponent in scalar_recipe:
        # print(f'value[{target}] = {source} ^ {exponent}')
        value_array[target] = x[source] ** exponent

    # # DEBUG:
    # accessed_idxs = set()
    # print('computing monomial factors: ...')
    for target, source1, source2 in monomial_recipe:
        # print(f'value[{target}] = {value_array[source1]} * {value_array[source2]} (idx: {source1}, {source2})')
        value_array[target] = value_array[source1] * value_array[source2]

        # # DEBUG:
        # accessed_idxs.add(monomial_recipe[i, 1])
        # accessed_idxs.add(monomial_recipe[i, 2])

    # print('evaluating factorisation tree: ...')
    for i, (target, source) in enumerate(tree_recipe):
        # operation encoding: 1 -> Addition, 0 = Multiplication
        operation_is_addition = tree_ops[i]
        if operation_is_addition:
            # print(f'value[{target}] = {value_array[target]} + {value_array[source]}')
            value_array[target] += value_array[source]
        else:
            # print(f'value[{target}] = {value_array[target]} * {value_array[source]}')
            value_array[target] *= value_array[source]

        # # DEBUG:
        # accessed_idxs.add(target)
        # accessed_idxs.add(source)

    # # DEBUG:
    # all_idxs = {x for x in range(len(value_array))}
    # non_accessed_idxs = all_idxs - accessed_idxs
    # # coefficients are stored in the indices until one before the root address
    # coefficient_idxs = {x for x in range(root_value_address)}
    # non_accessed_coefficients = non_accessed_idxs & coefficient_idxs
    # if len(non_accessed_coefficients) > 0:
    #     raise ValueError(f'BUG: these coefficients have been accessed: {non_accessed_coefficients}')
    #
    # # NOTE: no indices must be accessed when the polynomial is a constant
    # if len(non_accessed_idxs) > 0 and len(value_array) > 1:
    #     raise ValueError(f'BUG: these idxs have been accessed: {non_accessed_idxs}')

    return value_array[root_value_address]  # return value of the root node


@njit(
    [
        void(
            *(F_2D, F_1D, F_1D),
            *(UINT_2D, UINT_2D, UINT_2D, UINT_2D, BOOL_1D, UINT),
            F_1D,
        ),
        void(
            *(C_2D, C_1D, C_1D),
            *(UINT_2D, UINT_2D, UINT_2D, UINT_2D, BOOL_1D, UINT),
            C_1D,
        ),
    ],
    cache=True,
)
def eval_recipe_many(
    x,
    coefficients,
    value_array,
    copy_recipe,
    scalar_recipe,
    monomial_recipe,
    tree_recipe,
    tree_ops,
    root_value_address,
    out,
):
    """evaluates all query points (rows of x) and stores the values in out"""
    num_coefficients = len(coefficients)
    for i in range(len(x)):
        # evaluating a point overwrites the coefficients
        value_array[:num_coefficients] = coefficients
        out[i] = eval_recipe(
            x[i],
            value_array,
            copy_recipe,
            scalar_recipe,
            monomial_recipe,
            tree_recipe,
            tree_ops,
            root_value_address,
        )


@njit(
    [
        void(F_1D, F_1D, UINT_2D, UINT_2D, UINT_2D),
        void(C_1D, C_1D, UINT_2D, UINT_2D, UINT_2D),
    ],
    cache=True,
)
def eval_recipe_factors(x, value_array, copy_recipe, scalar_recipe, monomial_recipe):
    """computes all shared scalar and monomial factors once for query point x"""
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
    cache=True,
)
def eval_recipe_tree(value_array, tree_recipe, tree_ops, root_value_address):
    """evaluates the Horner factorisation tree using precomputed factors"""
    for i, (target, source) in enumerate(tree_recipe):
        if tree_ops[i]:
            value_array[target] += value_array[source]
        else:
            value_array[target] *= value_array[source]
    return value_array[root_value_address]


@njit(
    [
        void(
            *(F_1D, F_2D, F_1D),
            *(UINT_2D, UINT_2D, UINT_2D, UINT_2D, BOOL_1D, UINT),
            F_1D,
        ),
        void(
            *(C_1D, C_2D, C_1D),
            *(UINT_2D, UINT_2D, UINT_2D, UINT_2D, BOOL_1D, UINT),
            C_1D,
        ),
    ],
    cache=True,
)
def eval_recipe_multi(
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
    """evaluates multiple polynomials (rows of coefficients_t) at one point x"""
    eval_recipe_factors(x, value_array, copy_recipe, scalar_recipe, monomial_recipe)
    num_polys = coefficients_t.shape[0]
    num_coeffs = coefficients_t.shape[1]
    for j in range(num_polys):
        value_array[:num_coeffs] = coefficients_t[j]
        out[j] = eval_recipe_tree(
            value_array, tree_recipe, tree_ops, root_value_address
        )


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
    cache=True,
)
def eval_recipe_multi_many(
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
    """evaluates multiple polynomials (rows of coefficients_t) at all points in x"""
    for i in range(len(x)):
        eval_recipe_multi(
            x[i],
            coefficients_t,
            value_array,
            copy_recipe,
            scalar_recipe,
            monomial_recipe,
            tree_recipe,
            tree_ops,
            root_value_address,
            out[i],
        )


@njit(UINT(UINT_2D), cache=True)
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


@njit(UINT(UINT, UINT), cache=True)
def factor_num_ops(dim, exp):
    """
    NOTE: all factors are scalars: x^i
    count every exponentiation as exponent-1 multiplications

    :return: the amount of operations required to evaluate the scalar factor
    """
    return exp - 1


@njit(void(INT, UINT_1D, UINT_1D, UINT_2D), cache=True)
def compile_usage(dim, usage_vector, unique_exponents, exponent_matrix):
    """
    computes the vector with the usage count of every unique exponent
    """

    for i in range(exponent_matrix.shape[0]):
        exp = exponent_matrix[i, dim]
        for j in range(len(unique_exponents)):
            if exp < unique_exponents[j]:
                break
            usage_vector[j] += 1


@njit(void(INT, BOOL_1D, UINT_1D, UINT_1D, UINT_2D), cache=True)
def compile_valid_options(
    dim, valid_option_vector, usage_vector, unique_exponents, exponent_matrix
):
    """compute the vector of valid options

    :param dim:
    :param valid_option_vector:
    :param usage_vector:
    :param unique_exponents:
    :param exponent_matrix:
    """
    if len(valid_option_vector) == 0:
        # there are no unique exponents
        return

    compile_usage(dim, usage_vector, unique_exponents, exponent_matrix)

    for exp_idx in range(usage_vector.size):
        # stop at the highest exponent having a usage >=2
        if usage_vector[exp_idx] >= 2:
            valid_option_vector[exp_idx] = True
        else:
            # all higher exponents have a lower usage!
            break


@njit(UINT(UINT, UINT, UINT_2D), cache=True)
def count_usage(dim, exp, exponent_matrix):
    """
    :return: the amount of times a scalar factor appears in the monomials
    """

    usage_cnt = 0
    for i in range(exponent_matrix.shape[0]):
        if exponent_matrix[i, dim] >= exp:
            usage_cnt += 1

    return usage_cnt
