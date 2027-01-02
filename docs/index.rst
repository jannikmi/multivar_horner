======================================================================
multivar_horner: fast evaluation of multivariate polynomials in Python
======================================================================

.. meta::
    :description: Python package for fast and numerically stable evaluation of multivariate polynomials in any number of variables, using Horner factorisations compiled to C or with Numba.

.. include:: ./badges.rst


Fast and numerically stable evaluation of polynomials in any number of variables:
``multivar_horner`` rewrites them with a multivariate `Horner scheme ("Horner's method", "Horner's rule") <https://en.wikipedia.org/wiki/Horner%27s_method>`__ :cite:`horner1819xxi`,
which requires fewer operations, and compiles the evaluation to C or with Numba.

.. image:: _static/horner_factorisation.svg
    :alt: Example: evaluating a polynomial with four monomials takes 10 multiplications in canonical form, and 7 after factoring out x_1 repeatedly with a Horner factorisation.
    :width: 100%

.. code-block:: console

    pip install multivar_horner

or, including Numba:

.. code-block:: console

    conda install -c conda-forge multivar_horner

.. code-block:: python

    from multivar_horner import HornerMultivarPolynomial

    # p(x) = 5.0 + 1.0 x_1^3 x_2 + 2.0 x_1^2 x_3 + 3.0 x_1 x_2 x_3
    # one row per monomial, one exponent column per variable
    coefficients = [5.0, 1.0, 2.0, 3.0]
    exponents = [[0, 0, 0], [3, 1, 0], [2, 0, 1], [1, 1, 1]]
    p = HornerMultivarPolynomial(coefficients, exponents)

    p([-2.0, 3.0, 1.0])  # -29.0

    # evaluate many points at once: one row per point
    p([[-2.0, 3.0, 1.0], [1.0, 1.0, 1.0]])  # array([-29.,  11.])


Where to continue:

* **New to this package?** :ref:`Installation and basics <installation>`
* **Is it worth it for your polynomial?** :ref:`Which method to use <which_method>`,
  based on a :ref:`comparison with SymPy and NumPy <benchmarks>`
* **You already have a polynomial in SymPy, NumPy or scikit-learn?** :ref:`How to convert it <conversions>`
* **Looking for derivatives, complex numbers or multiple polynomials at once?** :ref:`Usage <usage>`


.. toctree::
   :maxdepth: 2
   :caption: Contents:

    Getting Started <0_getting_started>
    Usage <1_usage>
    Converting SymPy, NumPy and scikit-learn polynomials <conversions>
    Comparison with SymPy and NumPy <comparison>
    Optimal Horner Factorisations <3_optimal_factorisation>
    API  <4_api>
    About <2_about>
    Contributing <5_contributing>
    Changelog <6_changelog>
    References <7_references>

.. reference file must be loaded last for the bibtex citations to work (-> alphanumeric "last" name)!



Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
