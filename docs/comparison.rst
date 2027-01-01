.. _benchmarks:

======================================================================
Fast polynomial evaluation in Python: comparison with SymPy and NumPy
======================================================================

.. meta::
    :description: Benchmarks of multivar_horner, SymPy (lambdify, horner) and NumPy (polyval) for evaluating multivariate polynomials in Python: speed, setup time and numerical error.

Which method is the fastest for evaluating a multivariate polynomial in Python depends on the size of the polynomial
and the number of points. This page compares ``multivar_horner`` with SymPy and NumPy and explains when to use which.
How to :ref:`convert existing polynomials <conversions>` is described on a separate page.

.. _which_method:

Which method to use
-------------------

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
    ``numpy.polynomial`` is faster for polynomials with up to three variables and more than about 400 to 1500 coefficients

* polynomials in a single variable: ``numpy.polynomial`` is usually sufficient

If possible, pass all points at once instead of evaluating them one by one: this is usually much faster.

Would you use a script which measures the methods for your polynomial on your machine and recommends one?
Please let us know in `this issue <https://github.com/jannikmi/multivar_horner/issues/239>`__.


How the polynomials were chosen
-------------------------------

To obtain meaningful results the benchmarks presented here use polynomials sampled randomly with the following procedure:
In order to draw polynomials with uniformly random occupancy, the probability of monomials being present is picked randomly.
For a fixed maximal degree n in m dimensions there are (n+1)^m possible exponent vectors corresponding to monomials.
Each of these monomials is being activated with the chosen probability.


Refer to :cite:`trefethen2017multivariate` for an exact definition of the maximal degree.

For each maximal degree up to 6 and until dimensionality 6, 5 polynomials were drawn randomly.
The script ``scripts/numerical_stability.py`` describes how to reproduce the figures of the amount of operations and the numerical error.
Note that even though the original monomials are not actually present in a Horner factorisation, the amount of coefficients however is identical to the amount of coefficients of its canonical form.


.. _speed_comparison:

Speed compared to SymPy and NumPy
---------------------------------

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


* **Many points:** ``HornerMultivarPolynomial`` is the fastest for all polynomials with more than 39 coefficients.
  For smaller ones ``sympy.horner()`` or ``numpy.polynomial`` are faster in some cases.
* **Single points:** calling the compiled function takes at least about 1 microsecond,
  and less than 2 microseconds for all polynomials with up to 1000 coefficients.
  The functions created by SymPy are hence faster for small polynomials.
  ``HornerMultivarPolynomial`` is faster than ``sympy.lambdify()`` for more than about 100 coefficients,
  and faster than the combination with ``sympy.horner()`` for more than about 200.


.. figure:: _static/speed_setup.png

    time for the setup: finding the factorisation and compiling the function.
    The NumPy functions require almost no setup.


The setup includes compiling C code and takes at least about 30 milliseconds, which is slower than with SymPy for small polynomials.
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
------------------------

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


* **First use:** the first result of ``HornerMultivarPolynomial`` takes about 30 to 50 milliseconds for small polynomials,
  0.2 to 0.26 seconds for 500 coefficients and 7 to 10 seconds for 15,000, mostly for compiling the C code.
* **Later uses:** with :ref:`cached instructions <caching>` it takes less than 1 millisecond for up to 500 coefficients,
  and 2.5 to 3.5 milliseconds for 15,000. Loading the compiled code in a new process adds about 0.5 milliseconds, measured for up to 500 coefficients.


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
      - 55,000 to 220,000
      - 50 to 7000
    * - 3 variables, sparse, at least 15 coefficients
      - all at once
      - 19,000 to 59,000
      - 30 to 1300
    * - 5 variables, dense, at least 150 coefficients
      - all at once
      - 20,000 to 31,000
      - 30 to 410
    * - 3 variables, dense, at least 500 coefficients
      - one at a time
      - 10,000 to 110,000
      - 13 to 34
    * - 5 variables, dense, at least 500 coefficients
      - one at a time
      - 5000 to 7000
      - 2 to 12

* **Large polynomials:** cached instructions pay off after fewer points the larger the polynomial is,
  except for single points and three variables. The first use does not pay off earlier, because compiling takes longer as well.
* **Time saved:** for a million points at once ``HornerMultivarPolynomial`` is about 4 to 5 times faster than the best alternative
  for 150 to 500 coefficients, and 4 to 35 times faster than NumPy and ``numpy.polynomial`` for 1500 to 15,000,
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


Amount of operations
--------------------

The amount of operations required for evaluating the polynomials grows with the amount of coefficients irrespective of the representation.
For the Horner factorisation it grows roughly proportionally.
For the canonical form it grows faster, since larger polynomials also have monomials of higher degrees.


.. figure:: _static/num_ops_growth.png

    amount of operations (multiplications) required to evaluate randomly generated polynomials.



Due to this, the bigger the polynomial the more compact the Horner factorisation representation is relative to the canonical form.
As a result the Horner factorisations are computationally easier to evaluate.


Numerical error
---------------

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
-------------------------------------------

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


Speed compared to the canonical form
------------------------------------

The same ``HornerMultivarPolynomial`` can be evaluated with compiled C code or with a recipe and Numba.
How do they compare with ``MultivarPolynomial``, which evaluates the canonical form with Numba?

The **time to the first result** includes constructing the polynomial and evaluating one point.
For the C backend this includes generating, compiling and loading the code. For the recipe it includes
generating and saving the instructions. Each polynomial starts with an empty cache.
Imports and the initial compilation of the Numba functions are not timed.

The two operation counts are the current ``num_ops``: multiplications per point, counting a power
:math:`x^k` with :math:`k>0` as :math:`k-1` multiplications. Both Horner backends have the same count.
The last three columns give times in milliseconds, not operation counts.

.. include:: ./backend_comparison.inc

The figure shows the time **per point after setup**. On the left, each point is passed to a separate call.
On the right, one call evaluates 1,000 points and the duration is divided by 1,000.

.. figure:: _static/backend_comparison.png
    :alt: Evaluation time per point for the canonical form and Horner with either C or Numba, for three and five variables.

    Median time per point for repeated evaluations. Both axes are logarithmic.

In this run, the canonical form gave the first result fastest for every size.
For the largest polynomials with five variables, the time to the first result including compilation was 2.9 seconds
with C, compared with 0.28 seconds for the recipe.
After setup, evaluating a batch of 1,000 points took about 2.4 ms with C, 14 ms with the recipe
and 510 ms with the canonical form. The recipe was therefore a useful alternative to compiling
for just a few batches. The C backend paid off for repeated batches.

Reproducing the comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~

Run these commands from the root of the repository with ``gcc`` or ``cc`` available:

.. code-block:: console

    $ python -m pip install ".[numba]" matplotlib pandas scipy seaborn sympy
    $ python -m scripts.backend_comparison

The script uses a fixed seed and the same sampling method as the dense polynomials in the
:ref:`time to the first result <time_to_first_result>` comparison. For each size, five polynomials
use distinct monomials sampled without replacement from a grid with at least twice as many entries
as monomials. Coefficients and coordinates are uniform on :math:`[-1, 1]`.
Each method gets the same polynomial and points. The script checks the results before timing repeated calls.

For each polynomial, the script times the first result once. For repeated evaluations it keeps the
fastest of up to three interleaved measurements, using ten points for the individual calls.
The table and figure show the median over the five polynomials. Timings vary between machines and runs.
