=====
About
=====


.. include:: ./badges.rst

``multivar_horner`` is a python package implementing a multivariate `Horner scheme ("Horner's method", "Horner's rule") <https://en.wikipedia.org/wiki/Horner%27s_method>`__:cite:`horner1819xxi`  for efficiently evaluating multivariate polynomials.

For an explanation of multivariate Horner factorisations and the terminology used here refer to e.g. `Greedy algorithms for optimizing multivariate Horner schemes <https://dl.acm.org/doi/pdf/10.1145/980175.980179>`__ :cite:`ceberio2004greedy`

A given input polynomial in canonical form (or normal form) is being factorised by trying three deterministic greedy strategies—most-common factor :cite:`ceberio2004greedy`, highest immediate multiplication savings, and a factor-reuse-aware variant—and keeping the factorisation tree with the fewest multiplications (counting each unique factor once).
The resulting Horner factorisation requires less operations for evaluation and is being computed by growing a "Horner Factorisation Tree".
When the polynomial is fully factorized (= all leaves cannot be factorised any more), the instructions for evaluating the polynomial are being compiled to C.
Without a C compiler, and for complex query points, a computational "recipe" (stored internally as ``numpy`` arrays) is being used instead.
``Numba`` just in time compiled functions operating on these arrays make this fast.
All factors appearing in the factorisation are being evaluated only once (reusing computed values).

**Pros:**

 * computationally efficient representation of a multivariate polynomial in the sense of space and time complexity of the evaluation
 * less roundoff errors :cite:`pena2000multivariate,pena2000multivariate2`
 * lower error propagation, because of fewer operations :cite:`ceberio2004greedy`


**Cons:**

 * increased initial computational requirements and memory to find and then store the factorisation


The impact of computing Horner factorisations has been evaluated in the :ref:`benchmarks below <benchmarks>`.

With this package it is also possible to represent polynomials in :ref:`canonical form <canonical_usage>` and to search for an :ref:`optimal Horner factorisation <optimal_usage>`.


Also see:
`GitHub <https://github.com/jannikmi/multivar_horner>`__,
`PyPI <https://pypi.python.org/pypi/multivar_horner/>`__,
`arXiv paper <https://arxiv.org/abs/2007.13152>`__



Dependencies
------------

``python>=3.12``,
``numpy>=2.2``
and optionally ``numba>=0.64`` (extra ``numba``).
The evaluation uses a C compiler (``gcc`` or ``cc``) by default, see :ref:`installation <installation>`.



License
-------

``multivar_horner`` is distributed under the terms of the MIT license
(see `LICENSE <https://github.com/jannikmi/multivar_horner/blob/master/LICENSE>`__).



.. _benchmarks:

Benchmarks
----------

To obtain meaningful results the benchmarks presented here use polynomials sampled randomly with the following procedure:
In order to draw polynomials with uniformly random occupancy, the probability of monomials being present is picked randomly.
For a fixed maximal degree n in m dimensions there are (n+1)^m possible exponent vectors corresponding to monomials.
Each of these monomials is being activated with the chosen probability.


Refer to :cite:`trefethen2017multivariate` for an exact definition of the maximal degree.

For each maximal degree up to 6 and until dimensionality 6, 5 polynomials were drawn randomly.
The script ``scripts/numerical_stability.py`` describes how to reproduce the figures of the amount of operations and the numerical error.
Note that even though the original monomials are not actually present in a Horner factorisation, the amount of coefficients however is identical to the amount of coefficients of its canonical form.


The amount of operations required for evaluating the polynomials grows with the amount of coefficients irrespective of the representation.
For the Horner factorisation it grows roughly proportionally.
For the canonical form it grows faster, since larger polynomials also have monomials of higher degrees.


.. figure:: _static/num_ops_growth.png

    amount of operations (multiplications) required to evaluate randomly generated polynomials.



Due to this, the bigger the polynomial the more compact the Horner factorisation representation is relative to the canonical form.
As a result the Horner factorisations are computationally easier to evaluate.


Numerical error
^^^^^^^^^^^^^^^

In order to compute the numerical error, each polynomial has been evaluated at a point chosen uniformly random from :math:`[-1; 1]^m` with the different methods.
The polynomial evaluation algorithms use 64-bit floating point numbers, whereas the ground truth has been computed with exact rational arithmetic.
To receive more representative results, each polynomial has been evaluated 100 times with different points and uniformly random coefficients in the range :math:`[-1; 1]`.
The figures show the median of the absolute errors relative to the ground truth.
In contrast to the average, the median is not dominated by the few cases with a ground truth close to 0, where the relative errors are very large.


With increasing size in terms of the amount of included coefficients the numerical error of the canonical form grows considerably,
whereas the numerical error of the Horner factorisation found by ``multivar_horner`` increases only slightly.


.. figure:: _static/num_err_growth.png

    median numerical error of evaluating randomly generated polynomials of varying sizes.


In comparison to the canonical form however the Horner factorisation is much more numerically stable.
This has also been visualised in the following figure:


.. figure:: _static/num_err_heatmap.png

    median numerical error of evaluating randomly generated polynomials in canonical form relative to the Horner factorisation.


Numerical error compared to SymPy and NumPy
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Other libraries evaluate polynomials with a Horner scheme as well. The following ones have been compared with ``HornerMultivarPolynomial`` (C evaluation):

* SymPy horner + lambdify: ``sympy.lambdify(cse=True)`` of the factorisation found by ``sympy.horner()``
* SymPy horner + lambdify (17 digits): the same, but with the coefficients converted by ``sympy.Float(coefficient, 17)``
* numpy.polynomial: ``polyval()``, ``polyval2d()`` or ``polyval3d()``, which only support up to three variables

The polynomials, coefficients and points have been drawn randomly as described above, but with the same coefficients for all 100 points of a polynomial.
Polynomials with a single or more than 5000 coefficients have been left out, and SymPy for more than 1000 coefficients.


.. figure:: _static/num_err_comparison.png

    median numerical error of evaluating randomly generated polynomials with different Horner schemes.
    Every plot only contains the polynomials which both methods have evaluated.


* The errors of ``HornerMultivarPolynomial``, ``numpy.polynomial`` and SymPy with 17 digits are similar:
  the higher accuracy compared to the canonical form is a property of the Horner scheme in general.
* With its default settings the error of SymPy is typically about 5 times larger.
  By default, SymPy only uses 15 decimal digits, which rounds the coefficients.
  17 digits are required for representing every 64-bit floating point number.

The script ``scripts/numerical_comparison.py`` describes how to reproduce the results.


.. _which_method:

Which method to use
^^^^^^^^^^^^^^^^^^^

These recommendations follow from the :ref:`speed comparison <speed_comparison>` and the
:ref:`time to the first result <time_to_first_result>` below.
The limits are approximate and depend on the machine and the polynomial. They assume that a C compiler is available.

**Many points at once:**

* more than about 20 coefficients: ``HornerMultivarPolynomial``. It is usually the fastest once the setup has paid off,
  see :ref:`below <time_to_first_result>`. The larger the polynomial, the more time it saves
* fewer coefficients: no clear winner between ``HornerMultivarPolynomial``, ``sympy.horner()`` with ``lambdify()``
  and ``numpy.polynomial``

**One point at a time:**

* more than about 200 coefficients: ``HornerMultivarPolynomial``
* fewer coefficients: ``sympy.horner()`` with ``lambdify()``. It is up to 10 times faster for small polynomials,
  and similar for 100 to 200 coefficients

**Special cases:**

* only a few evaluations: the setup of ``HornerMultivarPolynomial`` is not worth it,
  unless the same polynomial is used again and its instructions have been :ref:`cached <caching>`.

  * less than about 20,000 points at once: plain NumPy.
    ``numpy.polynomial`` is faster for dense polynomials with up to three variables, and up to at least about 50,000 points
  * less than about 5000 points one at a time: ``MultivarPolynomial`` with Numba installed.
    Without Numba it is about 20 to 40 times slower: use plain NumPy instead.
    ``numpy.polynomial`` is faster for polynomials with up to three variables and more than about 500 to 1500 coefficients

* polynomials in a single variable: ``numpy.polynomial`` is usually sufficient

If possible, pass all points at once instead of evaluating them one by one: this is usually much faster.

Would you use a script which measures the methods for your polynomial on your machine and recommends one?
Please let us know in `this issue <https://github.com/jannikmi/multivar_horner/issues/239>`__.


.. _speed_comparison:

Speed compared to SymPy and NumPy
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following alternatives have been compared with ``HornerMultivarPolynomial`` (C evaluation):

* SymPy lambdify: ``sympy.lambdify(cse=True)`` of the expanded polynomial
* SymPy horner + lambdify: ``sympy.lambdify(cse=True)`` of the factorisation found by ``sympy.horner()``
* NumPy: sum of all monomials with vectorised operations. For many points every power of a variable is computed only once
* numpy.polynomial: ``polyval()``, ``polyval2d()`` or ``polyval3d()``, which only support up to three variables

The polynomials have been drawn randomly as described above, but only two for each dimension and maximal degree,
and without the ones with a single or more than 5000 coefficients.
Polynomials with a single coefficient are not shown: there is nothing to factorise, and SymPy is usually faster.
SymPy has been left out for more than 1000 coefficients, because the setup with ``sympy.horner()`` takes too long.
All methods have been measured alternately, so that they are affected equally by variations of the speed of the machine.
The figures show the fastest of several measurements for every polynomial.


.. figure:: _static/speed_evaluation.png

    time for evaluating randomly generated polynomials at a single point and at 10,000 points at once.


* **Many points:** ``HornerMultivarPolynomial`` is the fastest for all polynomials with more than 111 coefficients.
  For smaller ones ``sympy.horner()`` or ``numpy.polynomial`` are faster in some cases.
* **Single points:** calling the compiled function takes at least about 1 microsecond,
  and less than 3 microseconds for all polynomials with up to 1000 coefficients.
  The functions created by SymPy are hence faster for small polynomials.
  ``HornerMultivarPolynomial`` is faster than ``sympy.lambdify()`` for more than about 100 coefficients,
  and faster than the combination with ``sympy.horner()`` for more than about 200.


.. figure:: _static/speed_setup.png

    time for the setup: finding the factorisation and compiling the function.
    The NumPy functions require almost no setup.


The setup includes compiling C code and takes at least about 40 milliseconds, which is slower than with SymPy for small polynomials.
It is faster than ``sympy.horner()`` for more than about 40 coefficients,
and similar to or faster than ``sympy.lambdify()`` alone for more than about 100.

The next figure compares dense and sparse polynomials. All of them have 500 coefficients and three variables:
the fewer of the possible monomials have a coefficient, the higher is the degree.
It also includes ``MultivarPolynomial``, the canonical form without a factorisation, measured with Numba installed.
The coefficients in SymPy have 17 digits, because the evaluation is less accurate by default.


.. figure:: _static/density_comparison.png

    evaluation time for 10,000 points at once without the setup, from dense to sparse polynomials.


* ``HornerMultivarPolynomial`` is the fastest for every density: 2 times faster than ``sympy.horner()`` with ``lambdify()``
  for the densest polynomials and 6 times for the sparsest.
* ``numpy.polynomial`` also evaluates the monomials with a coefficient of 0. It takes about 5 times as long as
  ``HornerMultivarPolynomial`` for the densest polynomials and about 600 times as long for the sparsest.
  Plain NumPy is faster below a density of about 10%.
* Most methods get slower for sparse polynomials, because there is less to factor out and the degrees are higher.

The script ``scripts/density_comparison.py`` describes how to reproduce this figure.

The following tables show two polynomials which consist of all monomials up to a total degree of 5 and 6 respectively.
The script ``scripts/speed_comparison.py`` describes how to reproduce all other results.
They have been measured on a virtual machine and vary between runs.

.. include:: ./speed_comparison.inc


.. _time_to_first_result:

Time to the first result
^^^^^^^^^^^^^^^^^^^^^^^^

A fast evaluation only pays off if there are enough points to make up for the setup.
The time to the first result includes both: the setup and the first evaluation.
It matters how many points there are, but also how large the polynomial is.

The methods are the same as above, with these differences:

* The coefficients in SymPy have 17 digits, because the evaluation is less accurate by default.
  The time for creating the SymPy expression is not included.
* SymPy has been left out for more than 500 coefficients to limit the runtime.
  In a separate test ``sympy.lambdify()`` was never the fastest method for dense polynomials with 1000 to 5000 coefficients.
* ``MultivarPolynomial``, the canonical form without a factorisation, has been added. It has been measured with Numba installed.
* The times of this package include the conversion and validation of the input. The other methods do not validate their input.

The dense polynomials have the lowest maximal degree for which they contain at most half of all possible monomials,
and the sparse ones at most 5%.


.. figure:: _static/time_to_first_result.png

    setup and evaluation of dense random polynomials with three variables.


* **First use:** the first result of ``HornerMultivarPolynomial`` takes about 50 milliseconds for small polynomials,
  0.25 to 0.35 seconds for 500 coefficients and 9 to 14 seconds for 15,000, mostly for compiling the C code.
* **Later uses:** with :ref:`cached instructions <caching>` it takes about 1 millisecond for up to 500 coefficients,
  and 14 to 19 milliseconds for 15,000. Loading the compiled code in a new process adds about 0.5 milliseconds, measured for up to 500 coefficients.


.. figure:: _static/fastest_method.png

    the fastest method for dense polynomials including the setup, depending on their size and the number of points.
    The first row includes compiling the C code. The second row uses the cached instructions of the same process.
    Only this package caches the setup, the times of the other methods are the same in both rows.


``HornerMultivarPolynomial`` is the fastest after about this number of points:

.. list-table::
    :header-rows: 1

    * - polynomials
      - points
      - first use
      - later uses
    * - 3 variables, dense, at least 15 coefficients
      - all at once
      - 60,000 to 250,000
      - 250 to 12,000
    * - 3 variables, sparse, at least 15 coefficients
      - all at once
      - 18,000 to 60,000
      - 70 to 1600
    * - 5 variables, dense, at least 150 coefficients
      - all at once
      - 19,000 to 27,000
      - 70 to 500
    * - 3 variables, dense, at least 500 coefficients
      - one at a time
      - 10,000 to 120,000
      - 40 to 180
    * - 5 variables, dense, at least 500 coefficients
      - one at a time
      - 6000 to 8000
      - 4 to 13

* **Large polynomials:** cached instructions pay off after fewer points the larger the polynomial is,
  except for single points and three variables. The first use does not pay off earlier, because compiling takes longer as well.
* **Time saved:** for a million points at once ``HornerMultivarPolynomial`` is about 3 to 5 times faster than the best alternative
  for 150 to 500 coefficients, and 4 to 30 times faster than NumPy and ``numpy.polynomial`` for 1500 to 15,000,
  including the compilation.
* **Fewer points:** if all points are evaluated at once, NumPy or ``numpy.polynomial`` are usually the fastest.
  ``numpy.polynomial`` also evaluates the monomials with a coefficient of 0 and hence is slower for larger sparse polynomials.
  For single points ``MultivarPolynomial`` is faster in between,
  except for large polynomials with three variables.
* **Small polynomials:** SymPy is the fastest in some cases, especially for single points with less than about 200 coefficients.

Every value is the geometric mean of three random polynomials. The limits hence are approximate.
For more points than measured, the same time per point has been assumed.
Sparse polynomials, and five variables with one point at a time, are only listed in the table.
The script ``scripts/time_to_first_result.py`` describes how to reproduce the results.


Speed compared to the canonical form
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following speed benchmarks have been performed on a 2017 MacBook Pro: 4x2,8 GHz Intel Core i7 CPU, 16 GB 2133 MHz LPDDR3 RAM, macOS 10.13 High Sierra.
The software versions in use were: ``multivar_horner 2.0.0``, ``python 3.8.2``, ``numpy 1.18.1`` and ``numba 0.48.0``
Both evaluation algorithms (with and without Horner factorisation) make use of ``Numba`` just in time compiled functions.

.. note::

    the column "# operations" uses the counting method of version 2.0.0, which also included additions
    and counted exponentiations as a single operation.
    The values are hence not comparable to the current ``num_ops``, which only counts multiplications.



::

    Speed test:
    testing 100 evenly distributed random polynomials
    average timings per polynomial:

     parameters   |  setup time (s)                         |  eval time (s)                       |  # operations                        | lucrative after
    dim | max_deg | canonical  | horner     | delta         | canonical  | horner     | delta      | canonical  | horner     | delta      |    # evals
    ================================================================================================================================================================
    1   | 1       | 4.90e-05   | 2.33e-04   | 3.8 x more    | 8.96e-06   | 1.28e-05   | 0.4 x more | 3          | 1          | 2.0 x less | -
    1   | 2       | 5.24e-05   | 1.95e-04   | 2.7 x more    | 3.42e-06   | 6.01e-06   | 0.8 x more | 4          | 2          | 1.0 x less | -
    1   | 3       | 5.07e-05   | 2.31e-04   | 3.6 x more    | 3.48e-06   | 5.86e-06   | 0.7 x more | 6          | 3          | 1.0 x less | -
    1   | 4       | 5.04e-05   | 2.65e-04   | 4.3 x more    | 3.59e-06   | 5.62e-06   | 0.6 x more | 7          | 4          | 0.8 x less | -
    1   | 5       | 5.08e-05   | 3.04e-04   | 5.0 x more    | 3.49e-06   | 8.47e-06   | 1.4 x more | 8          | 6          | 0.3 x less | -
    1   | 6       | 4.81e-05   | 4.65e-04   | 8.7 x more    | 3.54e-06   | 6.72e-06   | 0.9 x more | 10         | 7          | 0.4 x less | -
    1   | 7       | 5.39e-05   | 4.00e-04   | 6.4 x more    | 3.95e-06   | 6.49e-06   | 0.6 x more | 12         | 8          | 0.5 x less | -
    1   | 8       | 5.19e-05   | 3.83e-04   | 6.4 x more    | 5.63e-06   | 6.16e-06   | 0.1 x more | 12         | 8          | 0.5 x less | -
    1   | 9       | 4.88e-05   | 4.42e-04   | 8.0 x more    | 3.73e-06   | 6.05e-06   | 0.6 x more | 14         | 10         | 0.4 x less | -
    1   | 10      | 4.89e-05   | 5.41e-04   | 10 x more     | 3.80e-06   | 7.11e-06   | 0.9 x more | 15         | 10         | 0.5 x less | -

    2   | 1       | 8.34e-05   | 3.11e-04   | 2.7 x more    | 3.85e-06   | 6.09e-06   | 0.6 x more | 11         | 3          | 2.7 x less | -
    2   | 2       | 4.96e-05   | 7.05e-04   | 13 x more     | 3.80e-06   | 5.82e-06   | 0.5 x more | 26         | 10         | 1.6 x less | -
    2   | 3       | 5.20e-05   | 9.75e-04   | 18 x more     | 4.50e-06   | 6.70e-06   | 0.5 x more | 38         | 16         | 1.4 x less | -
    2   | 4       | 5.93e-05   | 1.44e-03   | 23 x more     | 5.53e-06   | 7.12e-06   | 0.3 x more | 63         | 27         | 1.3 x less | -
    2   | 5       | 5.26e-05   | 2.25e-03   | 42 x more     | 6.49e-06   | 6.46e-06   | -0.0 x more | 91         | 39         | 1.3 x less | 59828
    2   | 6       | 5.31e-05   | 2.90e-03   | 54 x more     | 7.65e-06   | 6.55e-06   | 0.2 x less | 127        | 54         | 1.4 x less | 2595
    2   | 7       | 5.72e-05   | 3.76e-03   | 65 x more     | 9.02e-06   | 6.03e-06   | 0.5 x less | 164        | 70         | 1.3 x less | 1238
    2   | 8       | 5.32e-05   | 4.39e-03   | 81 x more     | 9.71e-06   | 6.06e-06   | 0.6 x less | 198        | 84         | 1.4 x less | 1186
    2   | 9       | 5.27e-05   | 5.04e-03   | 95 x more     | 1.08e-05   | 7.25e-06   | 0.5 x less | 230        | 99         | 1.3 x less | 1418
    2   | 10      | 5.47e-05   | 6.74e-03   | 122 x more    | 1.36e-05   | 6.46e-06   | 1.1 x less | 310        | 132        | 1.3 x less | 935

    3   | 1       | 4.96e-05   | 5.69e-04   | 10 x more     | 3.70e-06   | 6.18e-06   | 0.7 x more | 26         | 7          | 2.7 x less | -
    3   | 2       | 5.34e-05   | 2.02e-03   | 37 x more     | 5.43e-06   | 6.70e-06   | 0.2 x more | 97         | 28         | 2.5 x less | -
    3   | 3       | 5.42e-05   | 4.47e-03   | 82 x more     | 8.88e-06   | 6.13e-06   | 0.4 x less | 222        | 68         | 2.3 x less | 1605
    3   | 4       | 5.59e-05   | 8.40e-03   | 149 x more    | 1.44e-05   | 6.92e-06   | 1.1 x less | 434        | 133        | 2.3 x less | 1115
    3   | 5       | 5.73e-05   | 1.35e-02   | 236 x more    | 2.10e-05   | 1.36e-05   | 0.5 x less | 685        | 211        | 2.2 x less | 1809
    3   | 6       | 7.70e-05   | 2.32e-02   | 300 x more    | 3.72e-05   | 8.75e-06   | 3.3 x less | 1159       | 355        | 2.3 x less | 811
    3   | 7       | 6.86e-05   | 3.46e-02   | 504 x more    | 5.71e-05   | 8.90e-06   | 5.4 x less | 1787       | 543        | 2.3 x less | 717
    3   | 8       | 7.07e-05   | 4.64e-02   | 655 x more    | 6.97e-05   | 9.97e-06   | 6.0 x less | 2402       | 730        | 2.3 x less | 775
    3   | 9       | 8.34e-05   | 6.90e-02   | 826 x more    | 1.05e-04   | 1.15e-05   | 8.2 x less | 3613       | 1084       | 2.3 x less | 736
    3   | 10      | 9.21e-05   | 9.54e-02   | 1034 x more   | 1.42e-04   | 1.35e-05   | 9.5 x less | 4988       | 1485       | 2.4 x less | 742

    4   | 1       | 5.45e-05   | 1.25e-03   | 22 x more     | 4.94e-06   | 6.49e-06   | 0.3 x more | 67         | 14         | 3.8 x less | -
    4   | 2       | 5.83e-05   | 7.20e-03   | 122 x more    | 1.19e-05   | 7.65e-06   | 0.6 x less | 390        | 91         | 3.3 x less | 1673
    4   | 3       | 6.57e-05   | 2.35e-02   | 357 x more    | 3.39e-05   | 7.93e-06   | 3.3 x less | 1295       | 303        | 3.3 x less | 903
    4   | 4       | 7.22e-05   | 4.96e-02   | 686 x more    | 6.68e-05   | 1.02e-05   | 5.6 x less | 2753       | 653        | 3.2 x less | 874
    4   | 5       | 9.85e-05   | 1.17e-01   | 1186 x more   | 1.56e-04   | 1.74e-05   | 8.0 x less | 6588       | 1535       | 3.3 x less | 843
    4   | 6       | 1.40e-04   | 1.98e-01   | 1416 x more   | 2.66e-04   | 1.96e-05   | 13 x less  | 11036      | 2582       | 3.3 x less | 802
    4   | 7       | 1.77e-04   | 3.27e-01   | 1846 x more   | 4.29e-04   | 2.93e-05   | 14 x less  | 18271      | 4276       | 3.3 x less | 820
    4   | 8       | 2.77e-04   | 5.97e-01   | 2153 x more   | 8.33e-04   | 4.72e-05   | 17 x less  | 33518      | 7736       | 3.3 x less | 760
    4   | 9       | 3.82e-04   | 8.90e-01   | 2330 x more   | 1.16e-03   | 6.35e-05   | 17 x less  | 47086      | 10944      | 3.3 x less | 812
    4   | 10      | 5.44e-04   | 1.30e+00   | 2388 x more   | 1.80e-03   | 8.80e-05   | 20 x less  | 73109      | 16873      | 3.3 x less | 758




Related work
------------

This package has been created due to the recent advances in multivariate polynomial interpolation :cite:`Hecht1,Hecht2`.
High dimensional interpolants of large degrees create the demand for evaluating multivariate polynomials computationally efficient and numerically stable.

:cite:`carnicer1990evaluation` shows how factorisation trees can be used to evaluate multivariate polynomials and their derivatives.

In :cite:`kuipers2013improving` Monte Carlo tree search has been used to find more performant factorisations than with greedy heuristics.

Other representations of polynomials are being presented, among others, in :cite:`LeeFactorization2013,leiserson2010efficient`.




Future work
-----------

Ideas for possible improvements which are not (yet) tracked as
`GitHub issues <https://github.com/jannikmi/multivar_horner/issues>`__.
Concrete open tasks and known bugs are listed there.
Contributions are welcome, please refer to the :ref:`contribution guidelines <contributing>`.


Tests
^^^^^

* improve test coverage in general


``HornerMultivarPolynomial``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* optimise the space requirement: use the structure of the factorisation tree to reuse storage space
  (cf. register allocation by graph colouring in compiler construction).
* the evaluation of subtrees is independent and could theoretically be done in parallel.
  This is probably not worth the effort; evaluating multiple polynomials in parallel is more reasonable.
* avoid copy operations for accessing the values of ``x`` in the ``numpy+numba`` fallback evaluation ("copy recipe").
  Inserting ``x`` into the value array causes operations as well and complicates the address assignment.
* reuse the values of evaluated monomial factors for evaluating other factors containing them ("factor factorisation").
  With prime number based "Goedel IDs" as factor IDs, the ID of a monomial is the product of the IDs of its scalar factors,
  and the largest contained factor corresponds to the largest divisor among all factor IDs.
  An option to skip this optimisation would save build time.
  Note: this has been implemented in earlier versions, but caused errors in rare cases and was removed in version 2.0.0.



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


Contact
--------


Tell me if and how your are using this package. This encourages me to develop and test it further.

Most certainly there is stuff I missed, things I could have optimized even further or explained more clearly, etc.
I would be really glad to get some feedback.

If you encounter any bugs, have suggestions etc. do not hesitate to **open an Issue** or **add a Pull Requests** on Git.
Please refer to the :ref:`contribution guidelines <contributing>`


Acknowledgements
----------------

Thanks to:

`Steve <https://github.com/elcorto>`__ for valuable feedback and writing tests.
