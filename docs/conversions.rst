.. _conversions:

====================================================
Converting SymPy, NumPy and scikit-learn polynomials
====================================================

.. meta::
    :description: How to evaluate SymPy expressions, NumPy coefficient arrays and scikit-learn PolynomialFeatures models faster by converting them to a Horner factorisation.

Polynomials which already exist in another library can be converted by passing their coefficients and exponents.
``multivar_horner`` does not depend on any of the following libraries.


SymPy
-----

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
-----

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
------------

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
in order to :ref:`evaluate all polynomials at once <multiple_polynomials>`.
Other transformations of the input, e.g. ``StandardScaler``, are not part of this polynomial.

Whether the conversion is worth it depends on the size of the polynomial and the number of points,
see :ref:`which method to use <which_method>`.
