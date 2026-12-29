.. _usage:

=====
Usage
=====

.. note::

   Also check out the :ref:`API documentation <api>` or the `code <https://github.com/jannikmi/multivar_horner>`__.


Let's look at the example multivariate polynomial:

:math:`p(x) = 5 + 1 x_1^3 x_2^1 + 2 x_1^2 x_3^1 + 3 x_1^1 x_2^1 x_3^1`


Which can also be written as:

:math:`p(x) = 5 x_1^0 x_2^0 x_3^0 + 1 x_1^3 x_2^1 x_3^0 + 2 x_1^2 x_2^0 x_3^1 + 3 x_1^1 x_2^1 x_3^1`

A polynomial is a sum of monomials.
Our example polynomial has :math:`M = 4` monomials and dimensionality :math:`N = 3`.

The coefficients of our example polynomial are: 5.0, 1.0, 2.0, 3.0

The exponent vectors of the corresponding monomials are:

* [0, 0, 0]
* [3, 1, 0]
* [2, 0, 1]
* [1, 1, 1]

To represent polynomials this package requires the coefficients and the exponent vectors as input.


.. code-block:: python

    coefficients = [5.0, 1.0, 2.0, 3.0]  # M coefficients
    exponents = [[0, 0, 0], [3, 1, 0], [2, 0, 1], [1, 1, 1]]  # shape (M,N)


.. _data_types:

data types
----------

The input can be given as lists or as ``numpy`` arrays of any real data type.
It is converted to the types required by the compiled functions:

* coefficients: ``float64`` with shape ``(M,1)``, or ``(M,k)`` for multiple polynomials
* exponents: ``uint32`` with shape ``(M,N)``, e.g. ``[[0], [1], [2]]`` for a single variable
* query points: ``float64`` (``complex128`` for ``eval_complex()``)

As many coefficients as monomials always represent a single polynomial, independent of their shape.

Query points which already have the required type are not copied. Use such arrays for the fastest evaluation.
Coefficients and exponents are always copied. Modifying the given arrays later on does not affect the polynomial,
use :ref:`change_coefficients() <change_coefficients>` instead.

An error is raised for exponents which are negative, too large or not integers (``2.0`` is accepted, but not ``1.5``),
for strings and ``None``, and for complex numbers (except in ``eval_complex()``).
Numbers which ``float64`` can not represent exactly are rounded.

Pass ``rectify_input=False`` to disable the conversion. Input of any other type or shape then raises an error:

.. code-block:: python

    import numpy as np
    from multivar_horner import HornerMultivarPolynomial

    polynomial = HornerMultivarPolynomial(
        np.array([[5.0], [1.0]], dtype=np.float64),
        np.array([[0, 0], [3, 1]], dtype=np.uint32),
        rectify_input=False,
    )
    polynomial(np.array([2.0, 1.0]), rectify_input=False)  # 13.0



.. _conversions:

polynomials from other libraries
--------------------------------

Polynomials which already exist in another library can be converted by passing their coefficients and exponents.
``multivar_horner`` does not depend on any of the following libraries.


SymPy
^^^^^

If you evaluate a polynomial with ``sympy.lambdify()``, you can use a Horner factorisation instead:

.. code-block:: python

    import sympy

    from multivar_horner import HornerMultivarPolynomial

    x, y, z = sympy.symbols("x y z")
    expression = (x + 2 * y) ** 3 - z / 3 + 5

    # the order of the variables is the order of the coordinates of the query points
    exponents, coefficients = zip(*sympy.Poly(expression, x, y, z).terms())
    polynomial = HornerMultivarPolynomial([float(c) for c in coefficients], exponents)

    polynomial([1.0, -2.0, 3.0])  # -23.0

The coefficients are rounded to ``float64``.
Pass all variables of the expression to ``sympy.Poly()``, the other symbols would be part of the coefficients.


NumPy
^^^^^

The functions of ``numpy.polynomial.polynomial``, e.g. ``polyval2d()``, take an array ``c``
with the coefficient of :math:`x^i y^j` at ``c[i, j]``.
The indices of the non zero entries are hence the exponents:

.. code-block:: python

    import numpy as np

    from multivar_horner import HornerMultivarPolynomial

    c = np.array([[5.0, 0.0, 1.0], [0.0, 2.0, 0.0]])  # 5 + y^2 + 2 x y
    polynomial = HornerMultivarPolynomial(c[c != 0], np.argwhere(c != 0))

    polynomial([2.0, 3.0])  # 26.0

This works for any number of variables. An array without non zero entries raises an error,
since a polynomial requires at least one monomial.

``np.polyval()`` expects the coefficient of the highest degree first: reverse such arrays with ``c[::-1]``.
``numpy.polynomial.Polynomial`` objects may scale their input: use ``p.convert().coef``.


scikit-learn
^^^^^^^^^^^^

A linear regression on ``PolynomialFeatures`` is a polynomial:

.. code-block:: python

    import numpy as np
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import PolynomialFeatures

    from multivar_horner import HornerMultivarPolynomial

    X = np.random.default_rng(0).uniform(-1, 1, size=(50, 2))
    y = 1 + 2 * X[:, 0] ** 2 - 3 * X[:, 0] * X[:, 1]

    features = PolynomialFeatures(degree=2, include_bias=False)
    model = LinearRegression().fit(features.fit_transform(X), y)

    # the intercept is the coefficient of the constant monomial
    exponents = np.vstack([np.zeros(features.n_features_in_, int), features.powers_])
    coefficients = np.r_[model.intercept_, model.coef_]
    polynomial = HornerMultivarPolynomial(coefficients, exponents)

    polynomial(X)  # the same values as model.predict(features.transform(X))

``include_bias=False`` is required. Otherwise the constant monomial occurs twice, which raises an error.

For multiple targets with ``fit_intercept=True``, pass ``np.vstack([model.intercept_, model.coef_.T])`` as coefficients
in order to `evaluate all polynomials at once <#evaluating-multiple-polynomials-with-the-same-exponents>`__.
Other transformations of the input, e.g. ``StandardScaler``, are not part of this polynomial.


.. _horner_usage:

Horner factorisation
---------------------


to create a representation of the multivariate polynomial :math:`p` in Horner factorisation:

.. code-block:: python

    from multivar_horner import HornerMultivarPolynomial

    horner_polynomial = HornerMultivarPolynomial(coefficients, exponents)


the found factorisation is :math:`p(x) = x_1^1 (x_1^1 (x_1^1 (1.0 x_2^1) + 2.0 x_3^1) + 3.0 x_2^1 x_3^1) + 5.0`.


pass ``keep_tree=True`` during construction of a Horner factorised polynomial,
when its factorisation tree should be kept after the factorisation process
(e.g. to be able to compute string representations of the polynomials later on)


.. code-block:: python

    horner_polynomial = HornerMultivarPolynomial(coefficients, exponents, keep_tree=True)



.. note::

    for increased efficiency the default is ``False``

.. note::

    all options must be given as keyword arguments. Unknown options raise a ``TypeError``,
    also options which only exist for Horner polynomials (e.g. ``keep_tree`` for ``MultivarPolynomial``)

.. note::

    the instructions for evaluating a Horner factorised polynomial are being cached and reused.
    ``keep_tree=True`` and ``compute_representation=True`` however always require computing the factorisation,
    which can be expensive (especially for ``HornerMultivarPolynomialOpt``).

.. note::

    factorisations are being processed recursively. Polynomials which require close to 1000 nested factorisations
    exceed the default recursion limit of Python and raise a ``RecursionError``, e.g. univariate polynomials with
    monomials of all degrees up to 1000. Neither a high amount of monomials nor high exponents alone cause this.
    If required, increase the limit with ``sys.setrecursionlimit()`` before constructing the polynomial.


.. _canonical_usage:

canonical form
--------------

it is possible to represent the polynomial without any factorisation (refered to as 'canonical form' or 'normal form'):

.. code-block:: python

    from multivar_horner import MultivarPolynomial

    polynomial = MultivarPolynomial(coefficients, exponents)


use this if ...

* the Horner factorisation takes too long
* the polynomial is going to be evaluated only a few times
* fast polynomial evaluation is not required or
* the numerical stability of the evaluation is not important


.. note::

    in the case of unfactorised polynomials many unnecessary operations are being done
    (internally uses naive numpy matrix operations)




string representation
---------------------


in order to compile a string representation of a polynomial pass ``compute_representation=True`` during construction

.. note::

    the number in square brackets indicates the number of multiplications required
    to evaluate the polynomial.

.. note::

    exponentiations are counted as exponent - 1 operations, e.g. x^3 <-> 2 operations

.. code-block:: python

    polynomial = MultivarPolynomial(coefficients, exponents)
    print(polynomial)  # [#ops=10] p(x)


    polynomial = MultivarPolynomial(coefficients, exponents, compute_representation=True)
    print(polynomial)
    # [#ops=10] p(x) = 5.0 x_1^0 x_2^0 x_3^0 + 1.0 x_1^3 x_2^1 x_3^0 + 2.0 x_1^2 x_2^0 x_3^1 + 3.0 x_1^1 x_2^1 x_3^1

    horner_polynomial = HornerMultivarPolynomial(
        coefficients, exponents, compute_representation=True
    )
    print(horner_polynomial.representation)
    # [#ops=7] p(x) = x_1 (x_1 (x_1 (1.0 x_2) + 2.0 x_3) + 3.0 x_2 x_3) + 5.0


the formatting of the string representation can be changed with the parameters ``coeff_fmt_str`` and ``factor_fmt_str``:

.. code-block:: python

    polynomial = MultivarPolynomial(
        coefficients,
        exponents,
        compute_representation=True,
        coeff_fmt_str="{:1.1e}",
        factor_fmt_str="(x{dim} ** {exp})",
    )


the string representation can be computed after construction as well.


.. note::

    for ``HornerMultivarPolynomial``: ``keep_tree=True`` is required at construction time


.. code-block:: python

    polynomial.compute_string_representation(
        coeff_fmt_str="{:1.1e}", factor_fmt_str="(x{dim} ** {exp})"
    )
    print(polynomial)
    # [#ops=10] p(x) = 5.0e+00 (x1 ** 0) (x2 ** 0) (x3 ** 0) + 1.0e+00 (x1 ** 3) (x2 ** 1) (x3 ** 0)
    #                   + 2.0e+00 (x1 ** 2) (x2 ** 0) (x3 ** 1) + 3.0e+00 (x1 ** 1) (x2 ** 1) (x3 ** 1)



.. _change_coefficients:

change the coefficients of a polynomial
---------------------------------------

in order to access the polynomial string representation with the updated coefficients pass ``compute_representation=True``
with ``in_place=False`` a new polygon object is being generated


.. note::

    the string representation of a polynomial in Horner factorisation depends on the factorisation tree.
    the polynomial object must hence have keep_tree=True


.. code-block:: python

    new_coefficients = [7.0, 2.0, 0.5, 0.75]  # the length must fit
    new_polynomial = horner_polynomial.change_coefficients(
        new_coefficients,
        compute_representation=True,
        in_place=False,
    )



.. _optimal_usage:

optimal Horner factorisations
-----------------------------


use the class ``HornerMultivarPolynomialOpt`` for the construction of the polynomial
to trigger a search for the optimal factorisation.

See :ref:`this chapter <optimal>` for further information.


.. note::

    time and memory consumption is MUCH higher!

.. code-block:: python

    from multivar_horner import HornerMultivarPolynomialOpt

    horner_polynomial_optimal = HornerMultivarPolynomialOpt(
        coefficients,
        exponents,
        compute_representation=True,
    )


.. _stable_usage:

numerically stable Horner factorisations
----------------------------------------


use the class ``HornerMultivarPolynomialStable`` when coefficients or variable scales
span wide orders of magnitude and you want a factorisation chosen to lower the running
error bound :cite:`pena2000multivariate2` instead of only minimising ``num_ops``.

.. code-block:: python

    from multivar_horner import HornerMultivarPolynomialStable

    horner_polynomial_stable = HornerMultivarPolynomialStable(
        coefficients,
        exponents,
        input_scale=1.0,
        compute_representation=True,
    )

Pass a length-``dim`` sequence for ``input_scale`` when variables have different
magnitudes (e.g. ``input_scale=[100.0, 1.0, 0.01]``).

.. note::

    The factorisation depends on the relative magnitudes of the initial coefficients
    and on ``input_scale``, and cached instructions are keyed by a hash of those
    normalized weights. ``change_coefficients()`` still reuses the existing
    factorisation for speed; construct a new instance if magnitudes change substantially.




Caching
-------------------

by default the instructions required for evaluating a Horner factorised polynomial will be cached either as ``.c`` file or ``.pickle`` file in the case of ``numpy+numba`` evaluation.

One can explicitly force the compilation of the instructions in the required format:

.. code-block:: python

    horner_polynomial = HornerMultivarPolynomial(
        coefficients, exponents, store_c_instr=True, store_numpy_recipe=True
    )


If you construct a Horner polynomial with the same properties (= exponents) these cached instructions will be used for evaluation and a factorisation won't be computed again.
Pass ``keep_tree=True`` or ``compute_representation=True`` if you need the factorisation tree or the string representation in these cases.

the cached files are being stored in the cache directory of the current user:

* Linux: ``$XDG_CACHE_HOME/multivar_horner`` or ``~/.cache/multivar_horner``
* macOS: ``~/Library/Caches/multivar_horner``
* Windows: ``%LOCALAPPDATA%\multivar_horner\Cache``

If this directory is not writable, a temporary directory is being used, which is deleted when the process ends.
The instructions then have to be compiled again by every process.

Set the environment variable ``MULTIVAR_HORNER_CACHE_DIR`` to use another directory.
Use an absolute path, since relative ones depend on the current working directory.
Only use directories which no other user can modify, because the cached files are being executed.

The compiled C instructions can not be used if the file system does not allow executing files (mount option ``noexec``),
or if they have been compiled for another C standard library
(e.g. a home directory shared by systems using ``glibc`` and ``musl``).
The slower ``numpy+numba`` evaluation is being used in these cases. Set a different directory to avoid this.

The cached files are not being deleted automatically, also not when uninstalling the package.
It is always safe to delete them, they will be created again when required.
Versions before 4.0 stored them in ``site-packages/__pycache__``. These files (``eval_poly_*`` and ``numpy_recipe_*``)
are not used any more and can be deleted as well.
Paths of the files belonging to a polynomial:

.. code-block:: python

   horner_polynomial.c_file
   horner_polynomial.c_file_compiled
   horner_polynomial.recipe_file


you can read the content of the cached C instructions:

.. code-block:: python

   instr = horner_polynomial.get_c_instructions()
   print(instr)


you can also export the whole polynomial class (including the string representation etc.):

.. code-block:: python

    path = "file_name.pickle"
    polynomial.export_pickle(path=path)


to load again:

.. code-block:: python

    from multivar_horner import load_pickle

    polynomial = load_pickle(path)


the cached instructions are not part of the exported file.
If they are missing (e.g. on another machine), they will be compiled again for the first evaluation.
Without a C compiler ``numpy+numba`` evaluation will be used.



converting exported polynomials of earlier versions
---------------------------------------------------

Horner polynomials which have been exported by version 3.3.0 or earlier can not be loaded: ``load_pickle()`` raises a ``ValueError``.
In order to convert them, store the coefficients and exponents with the earlier version:

.. code-block:: python

    import numpy as np
    from multivar_horner import load_pickle

    polynomial = load_pickle("polynomial.pickle")
    np.savez(
        "polynomial.npz",
        coefficients=polynomial.coefficients,
        exponents=polynomial.exponents,
    )


and construct the polynomial again with the current version:

.. code-block:: python

    import numpy as np
    from multivar_horner import HornerMultivarPolynomial

    data = np.load("polynomial.npz")
    polynomial = HornerMultivarPolynomial(data["coefficients"], data["exponents"])
    polynomial.export_pickle("polynomial.pickle")


use the class ``HornerMultivarPolynomialOpt`` instead, if the exported polynomial has been an instance of this class.



evaluating a polynomial
-----------------------

in order to evaluate a polynomial at a point ``x``:


.. code-block:: python

    # define a query point and evaluate the polynomial
    x = [-2.0, 3.0, 1.0]  # N coordinates
    p_x = polynomial(x)  # -29.0


or


.. code-block:: python

    p_x = polynomial.eval(x)  # -29.0


evaluating a polynomial at multiple query points
------------------------------------------------

pass an array with one query point per row to evaluate all points at once:

.. code-block:: python

    x = np.array([[-2.0, 3.0, 1.0], [1.0, 1.0, 1.0]])  # shape [num_points, N]
    p_x = polynomial(x)  # array([-29.,  11.]), shape [num_points]


For Horner factorised polynomials this is much faster than calling ``eval()`` for every point, because the loop over the points is compiled as well.
This requires a C compiler or ``Numba`` (``Numba`` in the case of complex query points).


evaluating multiple polynomials with the same exponents
-------------------------------------------------------

polynomials which only differ in their coefficients can be represented by a single object.
Pass the coefficients as an array with one row per monomial and one column per polynomial:

.. code-block:: python

    exponents = np.array([[0, 0, 0], [3, 1, 0], [2, 0, 1], [1, 1, 1]], dtype=np.uint32)
    coefficients = np.array(
        [[5.0, 1.0], [1.0, 0.0], [2.0, 0.5], [3.0, -1.0]], dtype=np.float64
    )  # shape [num_monomials, num_polynomials]
    polynomials = HornerMultivarPolynomial(coefficients, exponents)

    x = np.array([-2.0, 3.0, 1.0])
    p_x = polynomials(x)  # array([-29.,   9.]), shape [num_polynomials]

    x = np.array([[-2.0, 3.0, 1.0], [1.0, 1.0, 1.0]])  # shape [num_points, N]
    p_x = polynomials(x)  # shape [num_points, num_polynomials]
    # array([[-29. ,   9. ],
    #        [ 11. ,   0.5]])


The factors of a Horner factorisation are computed only once per query point and shared by all polynomials.
This also works with ``MultivarPolynomial`` and for complex query points.


comparing polynomials
---------------------

polynomials are equal if they are instances of the same class and have the same exponents and coefficients.
The order of the monomials matters.
The hash value only depends on the exponents, so it does not change with the coefficients:

.. code-block:: python

    polynomial == polynomial.change_coefficients(new_coefficients)  # False


evaluating a polynomial at complex query points
-----------------------------------------------

.. code-block:: python

    x = np.array([-2.0 + 1.0j, 3.0 - 1.0j, 1.0 + 0.5j], dtype=np.complex128)
    p_x = polynomial.eval_complex(x)


Multiple complex query points can also be given as an array with shape ``[num_points, N]``.


computing the partial derivative of a polynomial
------------------------------------------------


.. note::

    partial derivatives will be instances of the same parent class



.. note::

    all given additional keyword arguments will be passed to the constructor of the derivative polynomial


.. note::

    dimension counting starts with 1 -> the first dimension is #1!
    The attribute ``unused_variables`` however contains indices starting with 0 (= columns of the exponents).


.. note::

    the derivative with respect to a variable the polynomial does not depend on is the zero polynomial


.. code-block:: python

    deriv_2 = polynomial.get_partial_derivative(2, compute_representation=True)
    # p(x) = x_1 (x_1^2 (1.0) + 3.0 x_3)




computing the gradient of a polynomial
------------------------------------------------

.. note::

    all given additional keyword arguments will be passed to the constructor of the derivative polynomials



.. code-block:: python

    grad = polynomial.get_gradient(compute_representation=True)
    # grad = [
    #     p(x) = x_1 (x_1 (3.0 x_2) + 4.0 x_3) + 3.0 x_2 x_3,
    #     p(x) = x_1 (x_1^2 (1.0) + 3.0 x_3),
    #     p(x) = x_1 (x_1 (2.0) + 3.0 x_2)
    # ]
