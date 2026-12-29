===============
multivar_horner
===============

.. image:: https://github.com/jannikmi/multivar_horner/actions/workflows/build.yml/badge.svg?branch=master
    :target: https://github.com/jannikmi/multivar_horner/actions?query=branch%3Amaster
    :alt: Build status

.. image:: https://readthedocs.org/projects/multivar_horner/badge/?version=latest
    :alt: documentation status
    :target: https://multivar_horner.readthedocs.io/en/latest/?badge=latest

.. image:: https://img.shields.io/pypi/wheel/multivar-horner.svg
    :target: https://pypi.python.org/pypi/multivar-horner

.. image:: https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white
   :target: https://github.com/pre-commit/pre-commit
   :alt: pre-commit

.. image:: https://pepy.tech/badge/multivar-horner
    :alt: Total PyPI downloads
    :target: https://pepy.tech/project/multivar-horner

.. image:: https://img.shields.io/pypi/v/multivar_horner.svg
    :alt: latest version on PyPI
    :target: https://pypi.python.org/pypi/multivar-horner

.. image:: https://joss.theoj.org/papers/0b514c6894780f3cc81ed88c141631d4/status.svg
    :alt: JOSS status
    :target: https://joss.theoj.org/papers/0b514c6894780f3cc81ed88c141631d4

.. image:: https://zenodo.org/badge/155578190.svg
   :target: https://zenodo.org/badge/latestdoi/155578190

.. image:: https://img.shields.io/badge/code%20style-black-000000.svg
    :target: https://github.com/psf/black


Fast and numerically stable evaluation of multivariate polynomials in Python.

``multivar_horner`` takes the coefficients and exponents of a polynomial in any number of variables and
rewrites it with a multivariate `Horner scheme ("Horner's method", "Horner's rule") <https://en.wikipedia.org/wiki/Horner%27s_method>`__.
The result requires fewer operations, which makes the evaluation faster and reduces rounding errors.
The evaluation is compiled to C, or just in time with Numba.


Quick start
-----------

.. code-block:: console

    pip install multivar_horner


.. code-block:: python

    from multivar_horner import HornerMultivarPolynomial

    # p(x) = 5.0 + 1.0 x_1^3 x_2 + 2.0 x_1^2 x_3 + 3.0 x_1 x_2 x_3
    # one row per monomial, one exponent column per variable
    coefficients = [5.0, 1.0, 2.0, 3.0]
    exponents = [[0, 0, 0], [3, 1, 0], [2, 0, 1], [1, 1, 1]]

    # finds p(x) = x_1 (x_1 (x_1 (1.0 x_2) + 2.0 x_3) + 3.0 x_2 x_3) + 5.0
    # 7 instead of 10 multiplications
    p = HornerMultivarPolynomial(coefficients, exponents)

    p([-2.0, 3.0, 1.0])  # -29.0

    # evaluate many points at once: one row per point
    p([[-2.0, 3.0, 1.0], [1.0, 1.0, 1.0]])  # array([-29.,  11.])


NumPy arrays are accepted as well, and faster for many points.

By default the evaluation is compiled with a C compiler (``gcc`` or ``cc``).
If none is installed, install Numba as well:

.. code-block:: console

    pip install "multivar_horner[numba]"


Speed
-----

Evaluation time compared to functions created with SymPy and to vectorised NumPy operations:

.. list-table::
   :header-rows: 1

   * - polynomial
     - query points
     - multivar_horner
     - SymPy ``lambdify``
     - SymPy ``horner`` + ``lambdify``
     - NumPy
   * - 3 variables, 56 monomials
     - 1
     - 1.5 µs
     - 1.1 µs
     - **0.53 µs**
     - 14 µs
   * - 3 variables, 56 monomials
     - 10,000
     - **0.33 ms**
     - 5.8 ms
     - 0.46 ms
     - 13 ms
   * - 6 variables, 924 monomials
     - 1
     - **1.8 µs**
     - 16 µs
     - 11 µs
     - 230 µs
   * - 6 variables, 924 monomials
     - 10,000
     - **2.3 ms**
     - 30 ms
     - 7.5 ms
     - 270 ms

SymPy is faster for evaluating polynomials with less than about 200 coefficients one point at a time.
See the `documentation <https://multivar-horner.readthedocs.io/en/latest/2_about.html#speed-compared-to-sympy-and-numpy>`__
for all results, the setup times and how to reproduce them.


When to use it
--------------

Finding the factorisation takes time once, every evaluation is faster afterwards.
This package is a good fit if

- the same polynomial is evaluated many times, e.g. for interpolation, surrogate models or simulations,
- the polynomial has many monomials, variables or high degrees, or
- the numerical error of the evaluation matters.

It also supports `partial derivatives and gradients <https://multivar-horner.readthedocs.io/en/latest/1_usage.html#computing-the-partial-derivative-of-a-polynomial>`__,
`complex query points <https://multivar-horner.readthedocs.io/en/latest/1_usage.html#evaluating-a-polynomial-at-complex-query-points>`__
and `multiple polynomials with the same exponents <https://multivar-horner.readthedocs.io/en/latest/1_usage.html#evaluating-multiple-polynomials-with-the-same-exponents>`__.

It is not a good fit for

- only a few evaluations: the setup is not worth it. ``MultivarPolynomial`` evaluates
  polynomials without factorising them,
- evaluating small polynomials one point at a time: ``sympy.horner()`` with ``lambdify()`` is faster,
- polynomials in a single variable: ``numpy.polynomial`` is usually sufficient, or
- symbolic computations, e.g. expanding or solving polynomials: use a computer algebra system like SymPy.

The documentation contains `recommendations for each use case <https://multivar-horner.readthedocs.io/en/latest/2_about.html#which-method-to-use>`__.


Supported environments
----------------------

The latest version requires Python >=3.12,<4 without restricting future Python 3 minor releases,
and NumPy >=2.2,<2.7, subject to its own Python requirements.
Numba can require an older NumPy version: the ``numba`` extra then installs the latest one it supports.
The Python and NumPy minimums follow the three-year and two-year support
windows, respectively, recommended by
`SPEC 0 <https://scientific-python.org/specs/spec-0000/>`__.
CI covers Python 3.12–3.14 with the latest and Python 3.12 with the oldest supported
NumPy version, both with and without the optional Numba extra (Numba >=0.64,<1). Python 3.8–3.11 users should retain the 3.1 series.

Real evaluation uses a C compiler (``gcc`` or ``cc``) by default. Install
``multivar_horner[numba]`` for accelerated recipe evaluation when a compiler
is unavailable. Complex evaluation always uses the recipe backend.
Compiled evaluator caches are platform-specific, so the same installation can
be used safely on ARM64 and x86_64 systems without reusing incompatible binaries.


Also see:

- `Documentation <https://multivar-horner.readthedocs.io/en/latest/>`__
- `GitHub <https://github.com/jannikmi/multivar_horner>`__
- `PyPI <https://pypi.python.org/pypi/multivar_horner/>`__
- `paper (JOSS) <https://joss.theoj.org/papers/10.21105/joss.02392>`__
- `paper (arXiv) <https://arxiv.org/abs/2007.13152>`__


Citing
------

If you use ``multivar_horner`` in your research, please cite the accompanying paper in the Journal of Open Source Software:

    Michelfeit, J., (2020). multivar_horner: A Python package for computing Horner factorisations of multivariate polynomials.
    Journal of Open Source Software, 5(54), 2392, https://doi.org/10.21105/joss.02392

.. code-block:: bibtex

    @article{Michelfeit2020,
        doi = {10.21105/joss.02392},
        url = {https://doi.org/10.21105/joss.02392},
        year = {2020},
        publisher = {The Open Journal},
        volume = {5},
        number = {54},
        pages = {2392},
        author = {Jannik Michelfeit},
        title = {multivar_horner: A Python package for computing Horner factorisations of multivariate polynomials},
        journal = {Journal of Open Source Software}
    }

The citation metadata is also available in the machine readable
`CITATION.cff <https://github.com/jannikmi/multivar_horner/blob/master/CITATION.cff>`__ file
(on GitHub: "Cite this repository" in the sidebar).
Please mention the version of ``multivar_horner`` you used.
