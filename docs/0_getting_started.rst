===============
Getting started
===============


.. _installation:

Installation
------------

Installation with pip:

.. code-block:: console

    pip install multivar_horner



For efficiency this package is compiling the instructions required for polynomial evaluation to C by default.
If you don't have a C compiler (``gcc`` or ``cc``) installed you also need to install numba for using an alternative method:

.. code-block:: console

    pip install multivar_horner[numba]


Installation with conda, from `conda-forge <https://anaconda.org/conda-forge/multivar_horner>`__:

.. code-block:: console

    conda install -c conda-forge multivar_horner

This always includes Numba. A C compiler is still being used if there is one.


.. note::

    With ``Numba`` installed, the first import of this package takes several seconds, because the just in time compiled functions are being compiled.
    Later imports are fast, since the compiled functions are cached.
    If ``Numba`` cannot write its cache (e.g. for a read-only installation without a writable home directory), every import will take this long.
    Set the environment variable ``NUMBA_CACHE_DIR`` to a writable directory in this case.


.. _supported_environments:

Supported environments
----------------------

The latest version requires Python >=3.12,<4 without restricting future Python 3 minor releases,
and NumPy >=2.2,<2.7, subject to its own Python requirements.
Numba can require an older NumPy version: the ``numba`` extra then installs the latest one it supports.
The Python and NumPy minimums follow the three-year and two-year support windows, respectively,
recommended by `SPEC 0 <https://scientific-python.org/specs/spec-0000/>`__.
CI covers Python 3.12–3.15 with the latest and Python 3.12 with the oldest supported NumPy version,
both with and without the optional Numba extra (Numba >=0.64,<1).
Python 3.8–3.11 users should retain the 3.1 series.

Real evaluation uses a C compiler (``gcc`` or ``cc``) by default.
Install ``multivar_horner[numba]`` for accelerated recipe evaluation when a compiler is unavailable.
Complex evaluation always uses the recipe backend.
Compiled evaluator caches are platform-specific, so the same installation can be used safely on ARM64 and x86_64 systems
without reusing incompatible binaries.


Basics
------

Let's consider this example multivariate polynomial:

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

This code shows how to compute the Horner factorisation of our example polynomial :math:`p`
and evaluating :math:`p` at a point :math:`x`:

.. code-block:: python

    from multivar_horner import HornerMultivarPolynomial

    coefficients = [5.0, 1.0, 2.0, 3.0]  # M coefficients
    exponents = [[0, 0, 0], [3, 1, 0], [2, 0, 1], [1, 1, 1]]  # shape: (M,N)
    p = HornerMultivarPolynomial(coefficients, exponents)

    x = [-2.0, 3.0, 1.0]  # N coordinates
    p_x = p(x)  # -29.0



.. note::

    lists and ``numpy`` arrays are both supported, see :ref:`data types <data_types>`


With the class ``HornerMultivarPolynomial`` a polynomial can be represented in :ref:`Horner factorisation <horner_usage>`.

With the class ``HornerMultivarPolynomialOpt`` a polynomial can be represented in an :ref:`optimal Horner factorisation <optimal_usage>`.

With the class ``MultivarPolynomial`` a polynomial can be represented in :ref:`canonical form <canonical_usage>`.


If you already have a polynomial in SymPy, NumPy or scikit-learn, see :ref:`how to convert it <conversions>`.
Whether a Horner factorisation is worth it for your polynomial is described in :ref:`which method to use <which_method>`.

All available features of this package are explained :ref:`HERE <usage>`.

The API documentation can be found :ref:`HERE <api>`.
